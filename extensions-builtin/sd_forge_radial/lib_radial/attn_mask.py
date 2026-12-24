# https://github.com/woct0rdho/ComfyUI-RadialAttn/blob/main/attn_mask.py
# reference: https://github.com/mit-han-lab/radial-attention

from dataclasses import dataclass
from functools import lru_cache

import torch
from einops import rearrange, repeat

from backend.nn._triton_sparse_attn import block_sparse_attention, triton_sparse_available

RADIAL_ENABLE = True
# why the panel is hidden (None: shown): the import error of the kernel package
UNAVAILABLE_REASON = None

try:
    from spas_sage_attn import block_sparse_sage2_attn_cuda
except ImportError as e:
    RADIAL_ENABLE = triton_sparse_available()  # the built-in kernel runs the same mask; plain PyTorch would be 7x slower than dense
    UNAVAILABLE_REASON = f"{type(e).__name__}: {e}"
    block_sparse_sage2_attn_cuda = None

# the masks are plain torch (built and tested without the kernel); only the attention needs it


@dataclass
class MaskMap:
    video_token_num: int
    num_frame: int


def get_cuda_arch_versions():
    cuda_archs = []
    for i in range(torch.cuda.device_count()):
        major, minor = torch.cuda.get_device_capability(i)
        cuda_archs.append(f"sm{major}{minor}")
    return cuda_archs


_cuda_archs: list[str] = get_cuda_arch_versions() if RADIAL_ENABLE else []


def sparge_mask_convert(mask: torch.Tensor, block_size: int = 128, arch: str = "sm80") -> torch.Tensor:
    assert block_size in [128, 64]
    assert mask.shape[0] == mask.shape[1]

    if block_size == 128:
        if arch == "sm90":
            new_mask = torch.repeat_interleave(mask, 2, dim=0)
        else:
            new_mask = torch.repeat_interleave(mask, 2, dim=1)

    elif block_size == 64:
        if arch == "sm90":
            num_row, num_col = mask.shape
            reshaped_mask = mask.view(num_row, num_col // 2, 2)
            new_mask = torch.max(reshaped_mask, dim=2).values
        else:
            num_row, num_col = mask.shape
            reshaped_mask = mask.view(num_row // 2, 2, num_col)
            new_mask = torch.max(reshaped_mask, dim=1).values

    return new_mask


def shrink_mask_strict(mask, block_size=128):
    seqlen = mask.shape[0]
    block_num = seqlen // block_size
    mask = mask[: block_num * block_size, : block_num * block_size].view(block_num, block_size, block_num, block_size)
    col_densities = mask.sum(dim=1) / block_size

    non_zero_densities = col_densities > 0
    high_density_cols = col_densities > 1 / 3
    frac_high_density_cols = high_density_cols.sum(dim=-1) / (non_zero_densities.sum(dim=-1) + 1e-9)
    # mit-han-lab/radial-attention (72788d4) writes ``block_mask[0:0] = True`` / ``[-1:-1]``: empty
    # slices, so its corners are never forced on; the port's ``[0, 0]`` / ``[-1, -1]`` added two
    # blocks to every frame pair the radial pattern leaves out
    return frac_high_density_cols > 0.6


def get_diagonal_split_mask(i, j, token_per_frame, sparse_type, device):
    assert sparse_type in ["radial"]

    dist = abs(i - j)
    group = dist.bit_length()
    threshold = 128
    decay_length = 2 ** token_per_frame.bit_length() / 2**group
    if decay_length >= threshold:
        return torch.ones((token_per_frame, token_per_frame), device=device, dtype=torch.bool)

    split_factor = int(threshold / decay_length)
    modular = dist % split_factor
    if modular == 0:
        return torch.ones((token_per_frame, token_per_frame), device=device, dtype=torch.bool)
    else:
        return torch.zeros((token_per_frame, token_per_frame), device=device, dtype=torch.bool)


def get_window_width(i, j, token_per_frame, sparse_type, decay_factor=1, block_size=128, model_type=None):
    assert sparse_type in ["radial"]

    dist = abs(i - j)
    if model_type == "wan":
        if dist < 1:
            return token_per_frame
        if dist == 1:  # a neighbouring frame whole, as mit-han-lab/radial-attention 72788d4 (was // 2)
            return token_per_frame
    elif model_type == "hunyuan":
        if dist <= 1:
            return token_per_frame
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    group = dist.bit_length()
    decay_length = 2 ** token_per_frame.bit_length() / 2**group * decay_factor
    threshold = block_size

    if decay_length >= threshold:
        return decay_length
    else:
        return threshold


def gen_log_mask_shrinked(shape, device, video_token_num, num_frame, block_size=128, sparse_type="log", decay_factor=0.5, model_type=None):
    s = shape[0]
    final_log_mask = torch.zeros((s // block_size, s // block_size), device=device, dtype=torch.bool)
    token_per_frame = video_token_num // num_frame
    video_text_border = video_token_num // block_size

    col_indices = torch.arange(0, token_per_frame, device=device).view(1, -1)
    row_indices = torch.arange(0, token_per_frame, device=device).view(-1, 1)
    final_log_mask[video_text_border:] = True
    final_log_mask[:, video_text_border:] = True

    for i in range(num_frame):
        for j in range(num_frame):
            local_mask = torch.zeros((token_per_frame, token_per_frame), device=device, dtype=torch.bool)
            if j == 0 and model_type == "wan":
                local_mask = torch.ones((token_per_frame, token_per_frame), device=device, dtype=torch.bool)
            else:
                window_width = get_window_width(
                    i,
                    j,
                    token_per_frame,
                    sparse_type,
                    decay_factor=decay_factor,
                    block_size=block_size,
                    model_type=model_type,
                )
                local_mask = torch.abs(col_indices - row_indices) <= window_width
                split_mask = get_diagonal_split_mask(i, j, token_per_frame, sparse_type, device)
                local_mask = torch.logical_and(local_mask, split_mask)

            remainder_row = (i * token_per_frame) % block_size
            remainder_col = (j * token_per_frame) % block_size

            all_length_row = remainder_row + ((token_per_frame - 1) // block_size + 1) * block_size
            all_length_col = remainder_col + ((token_per_frame - 1) // block_size + 1) * block_size
            padded_local_mask = torch.zeros((all_length_row, all_length_col), device=device, dtype=torch.bool)
            padded_local_mask[remainder_row : remainder_row + token_per_frame, remainder_col : remainder_col + token_per_frame] = local_mask

            block_mask = shrink_mask_strict(padded_local_mask, block_size=block_size)

            block_row_start = (i * token_per_frame) // block_size
            block_col_start = (j * token_per_frame) // block_size
            block_row_end = block_row_start + block_mask.shape[0]
            block_col_end = block_col_start + block_mask.shape[1]
            final_log_mask[block_row_start:block_row_end, block_col_start:block_col_end] = torch.logical_or(final_log_mask[block_row_start:block_row_end, block_col_start:block_col_end], block_mask)

    return final_log_mask


@lru_cache(maxsize=2, typed=False)
def query_log_mask(video_token_num, num_frame, shape, device, sparse_type, block_size=128, decay_factor=0.5, model_type=None):
    return gen_log_mask_shrinked(
        shape,
        device,
        video_token_num,
        num_frame,
        sparse_type=sparse_type,
        decay_factor=decay_factor,
        model_type=model_type,
        block_size=block_size,
    )


def mask_grid(tokens: int) -> int:
    """The token count the block mask is built for: ``tokens`` rounded up to 128, which both block
    sizes and every kernel tile (128 x 64 or 64 x 128) divide."""
    return -(-tokens // 128) * 128


def kernel_tiles(arch: str) -> tuple[int, int]:
    """The (query, key) tile of the block-sparse kernel: its mask has one entry per tile pair."""
    return (64, 128) if arch == "sm90" else (128, 64)


def kernel_mask(video_mask: torch.Tensor, tokens: int, block_size: int, arch: str) -> torch.Tensor:
    """The block mask (built on ``mask_grid(tokens)``) as the kernel reads it for ``tokens`` tokens:
    one entry per tile pair, the tiles past the sequence cut off."""
    tile_q, tile_k = kernel_tiles(arch)
    converted = sparge_mask_convert(mask=video_mask, block_size=block_size, arch=arch)
    return converted[: -(-tokens // tile_q), : -(-tokens // tile_k)]


def SpargeSageAttnBackend(query, key, value, mask_map=None, video_mask=None, pre_defined_mask=None, block_size=128):
    # the sequence is NOT padded to the block size: the kernel masks the keys past its length, while
    # padding (zero) tokens are real keys to it, of logit 0, that every query attends to
    query_hnd = rearrange(query.unsqueeze(0), "b s h d -> b h s d")
    key_hnd = rearrange(key.unsqueeze(0), "b s h d -> b h s d")
    value_hnd = rearrange(value.unsqueeze(0), "b s h d -> b h s d")
    arch = _cuda_archs[query.device.index or 0]
    converted_mask = repeat(
        kernel_mask(video_mask, mask_map.video_token_num, block_size, arch),
        "s t -> b h s t",
        b=query_hnd.shape[0],
        h=query_hnd.shape[1],
    )

    converted_mask = converted_mask.to(torch.int8)
    output = block_sparse_sage2_attn_cuda(
        query_hnd[:, :, : mask_map.video_token_num, :],
        key_hnd[:, :, : mask_map.video_token_num, :],
        value_hnd[:, :, : mask_map.video_token_num, :],
        mask_id=converted_mask,
        tensor_layout="HND",
    )

    output = rearrange(output, "b h s d -> s (b h) d", b=1)
    return output


def BuiltinRadialBackend(query, key, value, video_mask, block_size=128):
    """The same mask on the built-in Triton kernel."""
    q, k, v = (rearrange(t.unsqueeze(0), "b s h d -> b h s d") for t in (query, key, value))
    blocks = -(-q.shape[2] // 64)
    mask = video_mask.repeat_interleave(block_size // 64, dim=0).repeat_interleave(block_size // 64, dim=1)[:blocks, :blocks]
    return rearrange(block_sparse_attention(q, k, v, mask), "b h s d -> s (b h) d", b=1)


def RadialAttention(
    query,
    key,
    value,
    mask_map=None,
    block_size=128,
    decay_factor=1,
    model_type=None,
):
    assert mask_map is not None
    assert query.shape[0] == mask_map.video_token_num, "one video: (tokens, heads, head_dim)"
    video_mask = query_log_mask(mask_map.video_token_num, mask_map.num_frame, (mask_grid(mask_map.video_token_num),), query.device, "radial", block_size=block_size, decay_factor=decay_factor, model_type=model_type)
    if block_sparse_sage2_attn_cuda is None:
        return BuiltinRadialBackend(query, key, value, video_mask, block_size=block_size)
    return SpargeSageAttnBackend(query, key, value, mask_map, video_mask, None, block_size=block_size)


def mask_density(video_token_num, num_frame, block_size, decay_factor, device, model_type="wan") -> float:
    """The share of the attention the radial mask keeps (1 = dense), over the real tokens."""
    mask = query_log_mask(video_token_num, num_frame, (mask_grid(video_token_num),), device, "radial", block_size=block_size, decay_factor=decay_factor, model_type=model_type)
    blocks = -(-video_token_num // block_size)
    return float(mask[:blocks, :blocks].float().mean())
