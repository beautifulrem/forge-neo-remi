# https://github.com/Comfy-Org/ComfyUI/blob/v0.35.0/comfy_extras/nodes_sparse_attention.py

import logging
import re
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from backend.patcher.base import ModelPatcher

import torch

from backend.logging import setup_logger
from backend.nn._cache import _data_ptr, tensor_version
from backend.nn._triton_sparse_attn import cuda_sparse_available, triton_dynamic_sparse_attention
from backend.quant_ops import ck
from modules import scripts
from remi import ui

logger = logging.getLogger("SolAttn")
setup_logger(logger)

HEAD_DIMS = (64, 96, 128, 256)
"""The head widths Comfy Kitchen builds its Sol-Attn kernels for (``SOL_ATTN_EXTRA_HEAD_DIMS`` and 128)."""

SOL_ATTN, SPARK_ATTN = METHODS = ("Sol-Attn", "Spark-Attn")


class SparseAttnPatch:

    def __init__(self, tau, sigma_start, sigma_end, min_tokens, extra_tokens, dense_blocks, verbose, fused=True, topk_ratio=0.0):
        self.fused = fused  # the Sol-Attn kernels run the sparse calls (else reference_sol_attn)
        self.tau = tau
        self.topk_ratio = topk_ratio  # above 0: Spark-Attn's share of exact key blocks (else Sol-Attn's tau)
        self.sigma_start = sigma_start
        self.sigma_end = sigma_end
        self.min_tokens = min_tokens
        self.extra_tokens = 0 if topk_ratio else extra_tokens
        self.dense_blocks = dense_blocks
        self.verbose = verbose

        self._logged: set[str] = set()
        self._sigma_ref: torch.Tensor | None = None
        self._sigma_key: tuple[int, int] | None = None
        self._sigma_val: float | None = None
        self._in_call: bool = False
        self._call_sigma_val: float | None = None

    def begin_call(self) -> None:
        self._in_call = True
        self._call_sigma_val = None

    def end_call(self) -> None:
        self._in_call = False
        self._call_sigma_val = None

    def _read_sigma(self, sigmas: torch.Tensor) -> float:
        ver = tensor_version(sigmas)
        if ver >= 0:
            key = (_data_ptr(sigmas), ver)
            if sigmas is self._sigma_ref and key == self._sigma_key and self._sigma_val is not None:
                return self._sigma_val
            val = float(sigmas[0])
            self._sigma_ref = sigmas
            self._sigma_key = key
            self._sigma_val = val
            return val
        if self._in_call:
            if self._call_sigma_val is None:
                self._call_sigma_val = float(sigmas[0])
            return self._call_sigma_val
        return float(sigmas[0])

    def log_once(self, key: str, message: str, *, always: bool = False):
        """Log ``message`` once per ``key``: with "Verbose", or ``always`` (a warning)."""
        if (self.verbose or always) and key not in self._logged:
            self._logged.add(key)
            (logger.warning if always else logger.info)(message)

    def dense_reason(self, transformer_options: dict, tokens: int, block_index: int) -> str | None:
        if (sigmas := transformer_options.get("sigmas")) is not None:
            sigma = self._read_sigma(sigmas)
            if sigma > self.sigma_start or sigma < self.sigma_end:
                return 'sigma outside the "Timestep Range"'
        if tokens < self.min_tokens:
            return f"tokens ({tokens}) < min_tokens ({self.min_tokens})"
        if self.dense_blocks:
            if block_index is None:
                self.log_once("no_block_index", 'this model does not include block indices; "Dense Blocks" is ignored')
            elif block_index in self.dense_blocks:
                return f"block {block_index} is in dense_blocks"
        return None

    @staticmethod
    def ineligible(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dim_head: int, fused: bool = True) -> str | None:
        """Why this call stays dense (None: it runs sparse). ``fused``: the
        Sol-Attn kernels must take it; otherwise the reference does, under
        the same rules for the tensors, so both run on the same calls."""
        if fused:
            if q.device.type != "cuda":
                return "CUDA device is required"
            if not ck.sol_attn_is_available(q.device, dim_head):
                return f"sol_attn is not available for this GPU at head_dim {dim_head}"
        if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return f'dtype "{q.dtype}" is not supported'
        if dim_head not in HEAD_DIMS:
            return f"head_dim ({dim_head}) is not one of {HEAD_DIMS}"
        if q.shape != k.shape or q.shape != v.shape:
            return "cross-attention"
        if k.dtype != q.dtype or v.dtype != q.dtype:
            return f"mixed dtypes: {q.dtype}/{k.dtype}/{v.dtype}"
        return None


def _has_ck_sol_attn(device) -> bool:
    dev = torch.device(device)
    if dev.type != "cuda":
        return False
    try:
        return bool(ck.sol_attn_is_available(dev))
    except Exception:
        return False


def unavailable_reason(device) -> str | None:
    """Why the fused Sol-Attn kernels cannot run on ``device`` (None: they
    can). Checked once per sampling pass: elsewhere the run uses
    :func:`reference_sol_attn` and says so."""

    device = torch.device(device)
    if device.type != "cuda":
        return "CUDA device is required"
    if not _has_ck_sol_attn(device) and not cuda_sparse_available(device):
        return "sol_attn is not available for this GPU"
    return None


REFERENCE_SCORE_BYTES = 512 * 2**20
"""The reference materialises its attention scores (fp32, tokens x tokens per
head): it runs as many heads at a time as fit in this (at least one)."""


def reference_sol_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, tau: float, scale: float | None = None) -> torch.Tensor:
    """Sol-Attn without the fused kernels: Comfy Kitchen's reference
    implementation (eager PyTorch, any device) of the same algorithm - the
    same block routing, in full precision instead of the kernels' INT8, so
    the result matches theirs up to rounding (and Extra Tokens, a detail of
    the kernels' routing, has no effect). ``(B, T, H, D)`` tensors.

    Every (batch, head) is independent, so it runs a few heads at a time to
    bound the memory of its dense score tensors; slower than regular
    attention. Each part runs :func:`_deterministic_sol_attn`, so the same
    job gives the same image again (a pasted infotext regenerates it)."""

    batch, tokens, heads, _ = q.shape
    step = max(1, min(heads, REFERENCE_SCORE_BYTES // (tokens * tokens * 4)))
    out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    for b in range(batch):
        for h in range(0, heads, step):
            part = (slice(b, b + 1), slice(None), slice(h, h + step))
            out[part] = _deterministic_sol_attn(q[part], k[part], v[part], tau=tau, scale=scale)
    return out


SOL_BLOCK = 64
_LOG2E = 1.4426950408889634
_MAX_SCORE_BYTES = 4 * 2**30  # Comfy Kitchen's limit for its dense score tensor


def _block_sums(x: torch.Tensor, blocks: int, dim: int) -> torch.Tensor:
    """Sums of consecutive ``SOL_BLOCK`` slices of ``x`` along ``dim`` (the last one zero-padded)."""

    pad = blocks * SOL_BLOCK - x.shape[dim]
    if pad:
        shape = list(x.shape)
        shape[dim] = pad
        x = torch.cat([x, x.new_zeros(shape)], dim=dim)
    return x.unflatten(dim, (blocks, SOL_BLOCK)).sum(dim + 1)


def _deterministic_sol_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, tau: float, scale: float | None = None) -> torch.Tensor:
    """Comfy Kitchen's eager ``sol_attn`` (``comfy_kitchen/backends/eager/sol_attn.py``,
    tau routing, no sinks, key bias, block lengths or coarse branch: what this
    panel uses), step for step, except for the per-query-block mean of the
    block scores: Comfy Kitchen sums it with ``scatter_add_``, which on MPS
    (and CUDA) adds in a varying order, and a last-bit change at the routing
    threshold flips a key block between exact and pooled - the same job then
    made a visibly different image. A fixed-order block sum makes the run
    reproducible; the routing is otherwise the same (tests compare both)."""

    b, t, h, d = q.shape
    n = (t + SOL_BLOCK - 1) // SOL_BLOCK
    if b * h * t * t * 4 > _MAX_SCORE_BYTES:
        raise RuntimeError(f"sol_attn reference: the dense score tensor would need {b * h * t * t * 4 / 2**30:.1f} GiB (B={b}, H={h}, T={t})")
    if scale is None:
        scale = d**-0.5
    log2s = scale * _LOG2E

    fq, fk, fv = q.float(), k.float(), v.float()
    lengths = torch.full((n,), float(SOL_BLOCK), device=q.device)
    if (last := t - (n - 1) * SOL_BLOCK) < SOL_BLOCK:
        lengths[-1] = float(last)
    kc = _block_sums(fk, n, 1) / lengths.view(1, -1, 1, 1)  # (B, N, H, D) summary keys
    vc = _block_sums(fv, n, 1)  # (B, N, H, D) summed values

    # centring K shifts every score in a row by a constant: softmax-invariant
    k_mean = kc.mean(dim=1, keepdim=True)
    kcc = kc - k_mean
    kc_var = kcc.pow(2).mean(dim=1)  # (B, H, D)
    centroid = _block_sums(fq, n, 1) / lengths.view(1, -1, 1, 1)

    qh = fq.permute(0, 2, 1, 3)  # (B, H, T, D)
    kh = (fk - k_mean).permute(0, 2, 1, 3)
    vh = fv.permute(0, 2, 1, 3)
    kch = kcc.permute(0, 2, 1, 3)  # (B, H, N, D)
    vch = vc.permute(0, 2, 1, 3)

    s_tok = (qh @ kh.transpose(-1, -2)) * log2s  # (B, H, T, T)
    s_blk = (qh @ kch.transpose(-1, -2)) * log2s  # (B, H, T, N)

    # routed: the block score's mean over the query block clears the threshold; the diagonal +-1 is always exact
    qblk = torch.arange(t, device=q.device) // SOL_BLOCK
    colmean = _block_sums(s_blk, n, 2) / lengths.view(1, 1, n, 1)  # (B, H, NQ, N)
    idx = torch.arange(n, device=q.device)
    var = (centroid.pow(2) * kc_var.unsqueeze(1)).sum(-1)  # (B, N, H)
    thr = tau * torch.sqrt(var * log2s * log2s + 1e-6)
    exact = colmean > thr.permute(0, 2, 1).unsqueeze(-1)
    exact |= ((idx.view(1, -1) - idx.view(-1, 1)).abs() <= 1).view(1, 1, n, n)

    ex_tok = exact.gather(2, qblk.view(1, 1, t, 1).expand(b, h, t, n))  # (B, H, T, N)
    keep_tok = ex_tok.repeat_interleave(SOL_BLOCK, dim=-1)[..., :t]
    neg = torch.finfo(s_tok.dtype).min
    s_tok = s_tok.masked_fill(~keep_tok, neg)
    # every row shares its query block's pooled term (colmean is the centroid score)
    s_blk = colmean.gather(2, qblk.view(1, 1, t, 1).expand(b, h, t, n)).masked_fill(ex_tok, neg)

    # one softmax over both branches; a pooled term weighs its block length (vc is a sum)
    logits = torch.cat([s_tok, s_blk], dim=-1)
    p = torch.exp2(logits - logits.amax(dim=-1, keepdim=True)).masked_fill(logits <= neg, 0.0)
    num = p[..., :t] @ vh + p[..., t:] @ vch
    den = p[..., :t].sum(-1) + (p[..., t:] * lengths.view(1, 1, 1, n)).sum(-1)
    return (num / den.clamp_min(1e-30).unsqueeze(-1)).permute(0, 2, 1, 3).to(v.dtype).contiguous()


INFOTEXT_PREFIX = "Sparse attention"

# What unavailable_reason() decides, said before a run instead of after it
REQUIREMENT_NOTE = (
    "**Faster on supported GPUs only:** the fused Comfy Kitchen Sol-Attn kernels need an NVIDIA GPU of compute capability "
    "8.0 or newer (RTX 30 series and later) or an AMD GPU with matrix cores (ROCm). RTX 20 series cards and SDXL run a "
    "built-in block-sparse attention instead: it skips the key blocks Sol-Attn would average, so the image moves further from "
    "the dense one (1536\u00b2 on a T4: SDXL 70 to 65 s, Z-Image 77 to 67 s; almost no gain at 1024\u00b2). Elsewhere (Apple Silicon (MPS), the "
    "CPU, older GPUs) the run uses Comfy Kitchen's reference implementation of the same algorithm: the same sparse-attention "
    "image (up to the kernels' rounding), but slower than regular attention, and the job says so."
)
DEFAULTS_NOTE = (
    "**Defaults:** sparse from 30% of the steps to the last one, Tau 1.3, 256 extra tokens (ComfyUI's Sparse Attention "
    "node, with a later start and a lower Tokens Threshold). The first steps set the composition: sparse attention there duplicated subjects (a second "
    "head or fox at the old 15% start). The speed-up grows with the token count (pixels / 256 on most models): about 1.1x "
    "at 1536\u00b2 (9,216 tokens) and 1.15-1.25x at 2048\u00b2 (16,384 tokens) on an A100; below the Tokens Threshold "
    "(4,096 tokens, smaller than 1024\u00b2) attention stays dense."
)


def _can_use_triton_sparse(qs: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor, dim_head: int) -> bool:
    return (
        dim_head in (64, 128)
        and qs.device.type == "cuda"
        and qs.shape == ks.shape == vs.shape
        and qs.dtype == ks.dtype == vs.dtype
        and qs.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and cuda_sparse_available(qs.device)
    )


def _run_sparse_backend(patch: "SparseAttnPatch", qs: torch.Tensor, ks: torch.Tensor, vs: torch.Tensor, dim_head: int, q_dtype: torch.dtype, scale) -> torch.Tensor | None:
    reason = patch.ineligible(qs, ks, vs, dim_head, patch.fused)
    if reason is not None:
        if patch.fused and not patch.topk_ratio and _can_use_triton_sparse(qs, ks, vs, dim_head):
            out = triton_dynamic_sparse_attention(qs.transpose(1, 2), ks.transpose(1, 2), vs.transpose(1, 2), tau=patch.tau, scale=scale, extra_tokens=patch.extra_tokens).transpose(1, 2)
            patch.log_once(("sparse", tuple(qs.shape)), "sparse: built-in block-sparse")
            return out
        patch.log_once(("ineligible", tuple(qs.shape), reason), f"dense: {reason}")
        return None
    if patch.fused:
        if q_dtype == torch.float32:
            qs, ks, vs = (t.to(dtype=torch.bfloat16) for t in (qs, ks, vs))
        out = ck.sol_attn(qs, ks, vs, tau=patch.tau, scale=scale, token_aug=patch.extra_tokens, topk_ratio=patch.topk_ratio, key_order_from=0 if patch.topk_ratio else None).to(q_dtype)
        patch.log_once(("sparse", tuple(qs.shape)), f"sparse: {SPARK_ATTN if patch.topk_ratio else SOL_ATTN}")
        return out
    try:
        out = reference_sol_attn(qs, ks, vs, tau=patch.tau, scale=scale)
    except RuntimeError as error:
        patch.log_once(("reference failed", tuple(qs.shape)), f"dense: the reference sparse attention failed for {tuple(qs.shape)}: {error}", always=True)
        return None
    patch.log_once(("sparse", tuple(qs.shape)), f"sparse: {SOL_ATTN} (reference)")
    return out


def make_attention_override(patch: "SparseAttnPatch", prev_attn: Callable) -> Callable:

    def override(func: Callable, q, k, v, heads, mask=None, *rest, **kwargs):
        def dense():
            if rest:
                args, extra = (q, k, v, heads, mask, *rest), kwargs
            else:
                args, extra = (q, k, v, heads), ({**kwargs, "mask": mask} if mask is not None else kwargs)
            return func(*args, **extra) if prev_attn is None else prev_attn(func, *args, **extra)

        if mask is not None or rest:
            return dense()

        transformer_options: dict = kwargs.get("transformer_options") or {}
        tokens: int = q.shape[2 if kwargs.get("skip_reshape", False) else 1]

        reason = patch.dense_reason(transformer_options, tokens, transformer_options.get("block_index", None))
        if reason is not None:
            patch.log_once(("dense", tokens, reason), f"dense: {reason}")
            return dense()

        if kwargs.get("skip_reshape", False):
            b, _, _, dim_head = q.shape
            qs, ks, vs = (t.transpose(1, 2) for t in (q, k, v))
        else:
            b, _, dim_head = q.shape
            dim_head //= heads
            qs, ks, vs = (t.view(b, -1, heads, dim_head) for t in (q, k, v))

        out = _run_sparse_backend(patch, qs, ks, vs, dim_head, q.dtype, kwargs.get("scale"))
        if out is None:
            return dense()
        return out.transpose(1, 2) if kwargs.get("skip_output_reshape", False) else out.reshape(b, -1, heads * dim_head)

    return override


class SparseAttentionForForge(scripts.Script):

    def title(self):
        return "Sparse Attention Integrated"

    def show(self, *args, **kwargs):
        return scripts.AlwaysVisible

    def params(self, is_img2img):
        return ui.Section(
            self.title(),
            # Like Refiner: an image without the record ran without sparse attention
            enable=ui.Toggle("enable", False, label=self.title(), paste=lambda d: f"{INFOTEXT_PREFIX} tau" in d),
            children=[
                ui.Markdown(REQUIREMENT_NOTE + "\n\n" + DEFAULTS_NOTE),
                ui.Row(
                    ui.Slider("tau", 0.0, 4.0, 1.3, 0.05, label="Tau", info="higher = faster & worse quality", infotext=f"{INFOTEXT_PREFIX} tau", visible_if=ui.param("method", eq=SOL_ATTN)),
                    ui.RangeSlider("percent", 0.0, 1.0, (0.3, 1.0), 0.05, label="Timestep Range", infotext=f"{INFOTEXT_PREFIX} range"),
                ),
                ui.Row(
                    ui.Slider("min_tokens", 0, 32768, 4096, 512, label="Tokens Threshold", info="model & resolution dependent ; higher = slower & better quality", infotext=f"{INFOTEXT_PREFIX} min tokens"),
                    ui.Slider("extra_tokens", 0, 256, 256, 64, label="Extra Tokens", info="higher = slower & better quality", infotext=f"{INFOTEXT_PREFIX} extra tokens", visible_if=ui.param("method", eq=SOL_ATTN)),
                ),
                ui.Text("dense_blocks", "", max_lines=1, placeholder="0, 1, 25-27", label="Dense Blocks", info="blocks to keep dense (i.e. slower / better quality)", paste=lambda d: d.get(f"{INFOTEXT_PREFIX} dense blocks", "" if f"{INFOTEXT_PREFIX} tau" in d else None)),
                ui.Toggle("verbose", False, label="Verbose (Debug)"),
                ui.Row(
                    ui.Choice("method", METHODS, SOL_ATTN, style="radio", label="Method", info="Spark-Attn keeps a fixed share of key blocks and needs the fused kernels (supported GPUs only)", paste=lambda d: d.get(f"{INFOTEXT_PREFIX} method", SOL_ATTN if f"{INFOTEXT_PREFIX} tau" in d else None)),
                    ui.Slider("keep_percent", 0.5, 95.0, 20.0, 0.5, label="Keep Percent", info="percentage of key blocks kept for exact attention", infotext=f"{INFOTEXT_PREFIX} keep percent", visible_if=ui.param("method", eq=SPARK_ATTN)),
                ),
            ],
        )

    def process_before_every_sampling(self, p, enable: bool, tau: float = 1.3, percent: tuple[float, float] = (0.3, 1.0), min_tokens: int = 4096, extra_tokens: int = 256, dense_blocks: str = "", verbose: bool = False, method: str = SOL_ATTN, keep_percent: float = 20.0, **kwargs):
        if not enable:
            return

        from modules import devices

        spark = method == SPARK_ATTN
        reason = unavailable_reason(devices.device)
        using_cuda_fallback = reason is None and not _has_ck_sol_attn(devices.device) and cuda_sparse_available(devices.device)
        if spark and using_cuda_fallback:  # the supertile route selects blocks by tau only
            reason, using_cuda_fallback = "sol_attn is not available for this GPU", False
        if reason is not None:
            # The reference runs instead: said in the job's warnings (p.comment),
            # as it is slower than regular attention
            if spark:  # its key regrouping has no reference implementation
                message = f"{self.title()} did not run: {SPARK_ATTN} needs the fused kernels ({reason})"
            else:
                message = f"{self.title()} used the reference implementation ({reason}): slower than regular attention"
            if callable(comment := getattr(p, "comment", None)):
                comment(message)
            logger.warning(message)
            if spark:
                return
        elif using_cuda_fallback:
            message = f"{self.title()} ran the built-in block-sparse attention: Comfy Kitchen's Sol-Attn kernels are not available for this GPU (REMI_TRITON_SPARSE_ATTN=0 runs its slower reference)"
            if callable(comment := getattr(p, "comment", None)):
                comment(message)
            logger.info(message)

        unet = p.sd_model.forge_objects.unet

        patched_unet = self._apply_block_sparse_attention(
            model=unet,
            tau=tau,
            start_percent=percent[0],
            end_percent=percent[1],
            min_tokens=min_tokens,
            extra_tokens=extra_tokens,
            dense_blocks=self._parse_block_list(dense_blocks),
            verbose=verbose,
            fused=reason is None,
            topk_ratio=keep_percent / 100.0 if spark else 0.0,
        )

        p.sd_model.forge_objects.unet = patched_unet

        extra = getattr(p, "extra_generation_params", None)
        if extra is not None:
            extra[f"{INFOTEXT_PREFIX} tau"] = tau
            if spark:
                extra[f"{INFOTEXT_PREFIX} method"] = method
                extra[f"{INFOTEXT_PREFIX} keep percent"] = keep_percent
            extra[f"{INFOTEXT_PREFIX} range"] = f"{percent[0]}, {percent[1]}"
            extra[f"{INFOTEXT_PREFIX} min tokens"] = min_tokens
            extra[f"{INFOTEXT_PREFIX} extra tokens"] = extra_tokens
            if dense_blocks.strip():
                extra[f"{INFOTEXT_PREFIX} dense blocks"] = dense_blocks.strip()
            if using_cuda_fallback:
                extra[f"{INFOTEXT_PREFIX} backend"] = "built-in"

    @staticmethod
    def _apply_block_sparse_attention(model: "ModelPatcher", tau: float, start_percent: float, end_percent: float, min_tokens: int, extra_tokens: int, dense_blocks: set[int], verbose: bool, fused: bool = True, topk_ratio: float = 0.0) -> "ModelPatcher":
        model_sampling = model.model.predictor

        patch = SparseAttnPatch(
            tau=tau,
            sigma_start=float(model_sampling.percent_to_sigma(start_percent)),
            sigma_end=float(model_sampling.percent_to_sigma(end_percent)),
            min_tokens=min_tokens,
            extra_tokens=extra_tokens,
            dense_blocks=dense_blocks,
            verbose=verbose,
            fused=fused,
            topk_ratio=topk_ratio,
        )

        m = model.clone()

        prev = m.model_options["transformer_options"].get("optimized_attention_override", None)
        override = make_attention_override(patch, prev)
        m.model_options["transformer_options"]["optimized_attention_override"] = override

        if hasattr(m, "set_model_unet_function_wrapper"):
            prev_wrapper = m.model_options.get("model_function_wrapper")

            def _sigma_scope_wrapper(model_function, kwargs):
                patch.begin_call()
                try:
                    if prev_wrapper is not None:
                        return prev_wrapper(model_function, kwargs)
                    return model_function(kwargs["input"], kwargs["timestep"], **kwargs["c"])
                finally:
                    patch.end_call()

            from modules.anima_support import inherit_wrapper_flags

            inherit_wrapper_flags(_sigma_scope_wrapper, prev_wrapper)
            m.set_model_unet_function_wrapper(_sigma_scope_wrapper)

        return m

    @staticmethod
    def _parse_block_list(text: str) -> set[int]:
        blocks = set()

        for part in re.findall(r"\d+\s*-\s*\d+|\d+", text or ""):
            if "-" in part:
                a, b = (int(x) for x in part.split("-"))
                blocks.update(range(min(a, b), max(a, b) + 1))
            else:
                blocks.add(int(part))

        return blocks
