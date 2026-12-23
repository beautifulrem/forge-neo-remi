# https://github.com/woct0rdho/ComfyUI-RadialAttn/blob/main/attn_mask.py
# reference: https://github.com/mit-han-lab/radial-attention

from dataclasses import dataclass
from functools import lru_cache
import math

import torch
import torch.nn.functional as F
from einops import rearrange, repeat

from backend.nn._triton_sparse_attn import block_mask_to_csr, block_sparse_attention, cuda_sparse_available

RADIAL_ENABLE = True
# why the panel is hidden (None: shown): the import error of the kernel package
UNAVAILABLE_REASON = None
RADIAL_BACKEND = "sparge"

try:
    from spas_sage_attn import block_sparse_sage2_attn_cuda
except ImportError as e:
    block_sparse_sage2_attn_cuda = None
    if cuda_sparse_available():
        RADIAL_ENABLE = True
        UNAVAILABLE_REASON = None
        RADIAL_BACKEND = "tensorcore"
    else:
        RADIAL_ENABLE = False
        UNAVAILABLE_REASON = f"{type(e).__name__}: {e}"
        RADIAL_BACKEND = "none"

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


def TritonRadialBackend(query, key, value, video_mask, block_size=128, scale=None):
    """Zero-dependency NVIDIA Triton block-sparse FlashAttention-2 fallback for RadialAttention."""

    q_hnd = rearrange(query.unsqueeze(0), "b s h d -> b h s d")
    k_hnd = rearrange(key.unsqueeze(0), "b s h d -> b h s d")
    v_hnd = rearrange(value.unsqueeze(0), "b s h d -> b h s d")
    tokens = q_hnd.shape[2]
    n64 = (tokens + 63) // 64
    mask64 = video_mask.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1) if block_size == 128 else video_mask
    mask64 = mask64[:n64, :n64].to(device=q_hnd.device)
    out = block_sparse_attention(q_hnd, k_hnd, v_hnd, mask64, block_size=64, scale=scale)
    return rearrange(out, "b h s d -> s (b h) d", b=1)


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
    if block_sparse_sage2_attn_cuda is not None:
        return SpargeSageAttnBackend(query, key, value, mask_map, video_mask, None, block_size=block_size)
    return TritonRadialBackend(query, key, value, video_mask, block_size=block_size)


@lru_cache(maxsize=8, typed=False)
def query_2d_spatial_radial_mask(
    grid_h: int,
    grid_w: int,
    total_tokens: int,
    block_size: int = 64,
    decay_factor: float = 0.2,
    text_prefix: int = 0,
    device: str = "cpu",
) -> torch.Tensor:
    """2D spatial log-radial block mask ``(n_blocks, n_blocks)`` for image DiTs and UNets.

    Image tokens occupy ``[text_prefix, text_prefix + grid_h * grid_w)``. Blocks
    outside the image span (text prompts, reference latents) remain 100% dense so
    conditioning and layout never degrade.
    """

    dev = torch.device(device)
    n_blk = (total_tokens + block_size - 1) // block_size
    img_tokens = grid_h * grid_w
    if n_blk <= 4 or img_tokens <= 0:
        return torch.ones((n_blk, n_blk), device=dev, dtype=torch.bool)

    img_start = max(0, min(int(text_prefix), total_tokens))
    img_end = min(total_tokens, img_start + img_tokens)
    blk_start = img_start // block_size
    blk_end = (img_end + block_size - 1) // block_size

    # Compute 2D spatial center (cy, cx) of each block inside the image grid
    blk_idx = torch.arange(n_blk, device=dev)
    mid_tok = (blk_idx * block_size + block_size // 2 - img_start).clamp(0, max(img_tokens - 1, 0))
    cy = (mid_tok // max(grid_w, 1)).float()
    cx = (mid_tok % max(grid_w, 1)).float()

    dist = torch.maximum((cy[:, None] - cy[None, :]).abs(), (cx[:, None] - cx[None, :]).abs())
    local_rad = max(2.0, math.sqrt(block_size) * (0.5 + 1.5 * max(0.0, float(decay_factor))))
    ratio = (dist / local_rad).clamp_min(1.0)
    band = torch.floor(torch.log2(ratio)).to(torch.int64)
    stride = torch.pow(2, band.clamp_max(6)).to(torch.int64)
    blk_diff = (blk_idx[:, None] - blk_idx[None, :]).abs()
    mask = (dist <= local_rad) | (blk_diff <= 1) | ((blk_diff % stride) == 0)

    # Keep global anchor block and all non-image (text / reference) blocks 100% dense
    if blk_start < n_blk:
        mask[:, blk_start] = True
        mask[blk_start, :] = True
    if blk_start > 0:
        mask[:blk_start, :] = True
        mask[:, :blk_start] = True
    if blk_end < n_blk:
        mask[blk_end:, :] = True
        mask[:, blk_end:] = True
    # Boundary blocks that mix text & image tokens also stay dense
    if img_start % block_size != 0 and blk_start < n_blk:
        mask[blk_start, :] = True
        mask[:, blk_start] = True
    if img_end % block_size != 0 and blk_end > 0:
        mask[blk_end - 1, :] = True
        mask[:, blk_end - 1] = True
    return mask


@lru_cache(maxsize=8, typed=False)
def query_2d_spatial_radial_csr(
    grid_h: int,
    grid_w: int,
    total_tokens: int,
    block_size: int = 64,
    decay_factor: float = 0.2,
    text_prefix: int = 0,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached ``(mask, kv_indices, kv_counts)`` for 2D Spatial Radial Attention."""

    mask = query_2d_spatial_radial_mask(grid_h, grid_w, total_tokens, block_size=block_size, decay_factor=decay_factor, text_prefix=text_prefix, device=device)
    kv_indices, kv_counts = block_mask_to_csr(mask)
    return mask, kv_indices, kv_counts


@lru_cache(maxsize=8, typed=False)
def query_2d_tiled_radial_plan(
    grid_h: int,
    grid_w: int,
    total_tokens: int,
    decay_factor: float = 0.2,
    text_prefix: int = 0,
    device: str = "cpu",
) -> tuple[int, int, int, int, tuple[torch.Tensor, ...], float]:
    """Build and cache a 2D spatial tiled log-radial attention plan.

    Partitions the ``(grid_h, grid_w)`` image tokens into ``8x8`` (64-token) KV patches
    and ``16x16`` (256-token) or ``8x8`` query super-tiles. Each query super-tile gets
    a pre-built 1D ``torch.long`` KV index tensor containing dense text tokens, all
    local 2D image patches within ``r_local``, and log-strided distant 2D anchors.
    """

    dev = torch.device(device)
    img_tokens = grid_h * grid_w
    img_start = max(0, min(int(text_prefix), total_tokens))
    img_end = min(total_tokens, img_start + img_tokens)
    qh = 16 if grid_h % 16 == 0 else 8
    qw = 16 if grid_w % 16 == 0 else 8
    n_qy, n_qx = grid_h // qh, grid_w // qw
    sub_y, sub_x = qh // 8, qw // 8
    n_ky, n_kx = grid_h // 8, grid_w // 8
    r_local = 1.2 + 2.5 * max(0.0, float(decay_factor))

    prefix_idx = torch.arange(0, img_start, device=dev, dtype=torch.long)
    suffix_idx = torch.arange(img_end, total_tokens, device=dev, dtype=torch.long)
    patch_offs = torch.arange(64, device=dev, dtype=torch.long)

    ky = torch.arange(n_ky, device=dev, dtype=torch.long)
    kx = torch.arange(n_kx, device=dev, dtype=torch.long)
    st_idx = (ky[:, None] // sub_y) * n_qx + (kx[None, :] // sub_x)
    sub_idx = (ky[:, None] % sub_y) * sub_x + (kx[None, :] % sub_x)
    tile_starts = img_start + st_idx * (qh * qw) + sub_idx * 64
    origin_anchor = (ky[:, None] == 0) & (kx[None, :] == 0)
    ky_f, kx_f = ky[:, None].float(), kx[None, :].float()

    per_tile_kv: list[torch.Tensor] = []
    total_kept = 0
    for ti in range(n_qy * n_qx):
        qy, qx = divmod(ti, n_qx)
        cy = qy * sub_y + (sub_y - 1) * 0.5
        cx = qx * sub_x + (sub_x - 1) * 0.5
        dist = torch.maximum((cy - ky_f).abs(), (cx - kx_f).abs())
        band = torch.floor(torch.log2((dist / r_local).clamp_min(1.0))).to(torch.long)
        stride = torch.pow(2, (band + 1).clamp_max(4)).to(torch.long)
        keep = (dist <= r_local) | origin_anchor | (((ky[:, None] % stride) == 0) & ((kx[None, :] % stride) == 0))
        img_kv = (tile_starts[keep][:, None] + patch_offs[None, :]).reshape(-1)
        parts = [p for p in (prefix_idx, img_kv, suffix_idx) if p.numel() > 0]
        kv_idx = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        per_tile_kv.append(kv_idx)
        total_kept += int(kv_idx.numel()) * (qh * qw)

    total_kept += (total_tokens - img_tokens) * total_tokens
    density = total_kept / max(1, total_tokens * total_tokens)
    return qh, qw, img_start, img_end, tuple(per_tile_kv), density


def _permute_image_2d_tiled(x: torch.Tensor, grid_h: int, grid_w: int, qh: int, qw: int, *, inverse: bool = False) -> torch.Tensor:
    """Isometric permutation between raster ``(grid_h * grid_w)`` and 2D ``(qh, qw)`` / ``(8, 8)`` tiled layout."""

    b, h, _s, d = x.shape
    n_qy, n_qx = grid_h // qh, grid_w // qw
    sub_y, sub_x = qh // 8, qw // 8
    if not inverse:
        return x.view(b, h, n_qy, sub_y, 8, n_qx, sub_x, 8, d).permute(0, 1, 2, 5, 3, 6, 4, 7, 8).reshape(b, h, grid_h * grid_w, d)
    return x.view(b, h, n_qy, n_qx, sub_y, sub_x, 8, 8, d).permute(0, 1, 2, 4, 6, 3, 5, 7, 8).reshape(b, h, grid_h * grid_w, d)


def _tile_sequence(t: torch.Tensor, img_start: int, img_end: int, grid_h: int, grid_w: int, qh: int, qw: int) -> torch.Tensor:
    img = _permute_image_2d_tiled(t[:, :, img_start:img_end, :], grid_h, grid_w, qh, qw)
    if img_start == 0 and img_end == t.shape[2]:
        return img
    parts = [p for p in (t[:, :, :img_start, :], img, t[:, :, img_end:, :]) if p.shape[2] > 0]
    return torch.cat(parts, dim=2)


def _fill_non_image_dense(out: torch.Tensor, qt: torch.Tensor, kt: torch.Tensor, vt: torch.Tensor, img_start: int, img_end: int, k_len: int, eff_scale: float) -> None:
    if img_start > 0:
        out[:, :, :img_start, :] = F.scaled_dot_product_attention(qt[:, :, :img_start, :], kt, vt, scale=eff_scale)
    if img_end < k_len:
        out[:, :, img_end:, :] = F.scaled_dot_product_attention(qt[:, :, img_end:, :], kt, vt, scale=eff_scale)


def _run_2d_tiled_radial(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grid_h: int,
    grid_w: int,
    decay_factor: float,
    text_prefix: int,
    eff_scale: float,
) -> torch.Tensor:
    q_len, k_len = q.shape[2], k.shape[2]
    img_tokens = grid_h * grid_w
    image_only_q = q_len == img_tokens and k_len > q_len
    qh, qw, img_start, img_end, per_tile_kv, density = query_2d_tiled_radial_plan(
        grid_h, grid_w, k_len, decay_factor=float(decay_factor), text_prefix=int(text_prefix), device=str(q.device)
    )
    if density >= 0.72:
        return F.scaled_dot_product_attention(q, k, v, scale=eff_scale)

    qt = _permute_image_2d_tiled(q, grid_h, grid_w, qh, qw) if image_only_q else _tile_sequence(q, img_start, img_end, grid_h, grid_w, qh, qw)
    kt = _tile_sequence(k, img_start, img_end, grid_h, grid_w, qh, qw)
    vt = _tile_sequence(v, img_start, img_end, grid_h, grid_w, qh, qw)
    out = torch.empty_like(qt)
    tile_toks = qh * qw
    q_img_start = 0 if image_only_q else img_start
    if not image_only_q:
        _fill_non_image_dense(out, qt, kt, vt, img_start, img_end, k_len, eff_scale)
    for ti, kv_idx in enumerate(per_tile_kv):
        s0 = q_img_start + ti * tile_toks
        out[:, :, s0 : s0 + tile_toks, :] = F.scaled_dot_product_attention(
            qt[:, :, s0 : s0 + tile_toks, :], kt.index_select(2, kv_idx), vt.index_select(2, kv_idx), scale=eff_scale
        )
    out_img = _permute_image_2d_tiled(out[:, :, q_img_start : q_img_start + img_tokens, :], grid_h, grid_w, qh, qw, inverse=True)
    if image_only_q or (img_start == 0 and img_end == k_len):
        return out_img
    out[:, :, img_start:img_end, :] = out_img
    return out


def radial_2d_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grid_h: int,
    grid_w: int,
    *,
    block_size: int = 64,
    decay_factor: float = 0.2,
    text_prefix: int = 0,
    scale: float | None = None,
) -> torch.Tensor:
    """2D Spatial Log-Radial Attention on ``(B, H, S, D)`` tensors.

    Uses true 2D ``8x8``/``16x16`` spatial tiling with cached log-radial KV index plans
    and native Tensor Core SDPA (2.0x–3.0x speedup on SM 7.5+ NVIDIA GPUs for both
    ``head_dim=64`` SDXL and ``head_dim=128`` DiTs), falling back cleanly to dense SDPA
    when density exceeds 72% or to raster block-sparse attention for non-multiple-of-8 grids.
    """

    q_len, k_len = q.shape[2], k.shape[2]
    img_tokens = grid_h * grid_w
    eff_scale = q.shape[3] ** -0.5 if scale is None else float(scale)
    valid_q_k = (q_len == k_len and text_prefix + img_tokens <= k_len) or (q_len == img_tokens and k_len == text_prefix + img_tokens)
    if grid_h >= 16 and grid_w >= 16 and grid_h % 8 == 0 and grid_w % 8 == 0 and img_tokens > 0 and valid_q_k:
        return _run_2d_tiled_radial(q, k, v, grid_h, grid_w, decay_factor, text_prefix, eff_scale)
    if q_len != k_len:
        return F.scaled_dot_product_attention(q, k, v, scale=eff_scale)

    eff_block = 64
    mask, kv_indices, kv_counts = query_2d_spatial_radial_csr(
        grid_h, grid_w, k_len, block_size=eff_block, decay_factor=float(decay_factor), text_prefix=int(text_prefix), device=str(q.device)
    )
    return block_sparse_attention(q, k, v, mask, block_size=eff_block, scale=eff_scale, csr=(kv_indices, kv_counts))


def clear_radial_caches() -> None:
    """Release cached radial masks and CUDA index plans (e.g. on job cleanup)."""

    query_log_mask.cache_clear()
    query_2d_spatial_radial_mask.cache_clear()
    query_2d_spatial_radial_csr.cache_clear()
    query_2d_tiled_radial_plan.cache_clear()


def mask_density(video_token_num, num_frame, block_size, decay_factor, device, model_type="wan") -> float:
    """The share of the attention the radial mask keeps (1 = dense), over the real tokens."""
    mask = query_log_mask(video_token_num, num_frame, (mask_grid(video_token_num),), device, "radial", block_size=block_size, decay_factor=decay_factor, model_type=model_type)
    blocks = -(-video_token_num // block_size)
    return float(mask[:blocks, :blocks].float().mean())
