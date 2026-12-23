"""Remi-native Apple Silicon MPS Metal kernels (bitwise-exact fast paths with reference fallback)."""

from __future__ import annotations

import math
import os
import threading

import torch
import torch.nn.functional as F

_SHADER_LOCK = threading.Lock()
_LIB_CACHE: dict[str, object | None] = {}

_METAL_BF16_COMMON = r"""
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

inline bfloat f32_to_bf16_rne(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return as_type<bfloat>(ushort((u >> 16) | 0x0040u));
    }
    uint lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return as_type<bfloat>(ushort(u >> 16));
}

inline bfloat4 f4_bf16(float4 v) {
    return bfloat4(
        f32_to_bf16_rne(v.x),
        f32_to_bf16_rne(v.y),
        f32_to_bf16_rne(v.z),
        f32_to_bf16_rne(v.w)
    );
}
"""

_ROPE_METAL_SRC = (
    _METAL_BF16_COMMON
    + r"""
kernel void rope_split_half_bf16(
    device bfloat* q [[buffer(0)]],
    device bfloat* k [[buffer(1)]],
    device const float* freqs [[buffer(2)]],
    constant ulong& B [[buffer(3)]],
    constant ulong& S [[buffer(4)]],
    constant ulong& H [[buffer(5)]],
    constant ulong& D [[buffer(6)]],
    constant ulong& fb_stride [[buffer(7)]],
    constant ulong& fs_stride [[buffer(8)]],
    constant ulong& fh_stride [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    ulong pair = ulong(gid.x);
    ulong bsh = ulong(gid.y);
    uint is_k = gid.z;
    ulong half_D = D >> 1;
    if (pair >= half_D || bsh >= B * S * H) return;
    ulong bs = bsh / H;
    ulong h = bsh - bs * H;
    ulong b = bs / S;
    ulong s = bs - b * S;
    device bfloat* buf = is_k ? k : q;
    ulong base = bsh * D;
    float x0 = float(buf[base + pair]);
    float x1 = float(buf[base + pair + half_D]);
    device const float* f = freqs + b * fb_stride + s * fs_stride + h * fh_stride + (pair << 2);
    float r0 = (x0 * f[0]) + (x1 * f[1]);
    float r1 = (x0 * f[2]) + (x1 * f[3]);
    buf[base + pair] = f32_to_bf16_rne(r0);
    buf[base + pair + half_D] = f32_to_bf16_rne(r1);
}

kernel void fused_rms_rope_b1_kt_d128_bf16(
    device const bfloat4* q_in [[buffer(0)]],
    device const bfloat4* k_in [[buffer(1)]],
    device const bfloat4* q_scale [[buffer(2)]],
    device const bfloat4* k_scale [[buffer(3)]],
    device const float* freqs [[buffer(4)]],
    device bfloat4* q_out [[buffer(5)]],
    device bfloat* k_hds [[buffer(6)]],
    constant ulong& S [[buffer(7)]],
    constant ulong& H [[buffer(8)]],
    constant ulong& fs_stride [[buffer(9)]],
    constant ulong& fh_stride [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    ulong sh = ulong(tg_id.x) * ulong(simds_per_tg) + ulong(sid);
    uint is_k = tg_id.y;
    if (sh >= S * H) return;
    ulong s = sh / H;
    ulong h = sh - s * H;

    device const bfloat4* src = (is_k ? k_in : q_in) + sh * 32;
    device const bfloat4* wt_buf = is_k ? k_scale : q_scale;

    float4 v = float4(src[lane]);
    float4 sq = v * v;
    float sum_sq = simd_sum(((sq.x + sq.y) + sq.z) + sq.w);
    float rstd = rsqrt(sum_sq * (1.0f / 128.0f) + eps);
    float4 wt = float4(wt_buf[lane]);
    float4 vn = float4(f4_bf16((v * rstd) * wt));

    float4 partner = float4(
        simd_shuffle_xor(vn.x, 16),
        simd_shuffle_xor(vn.y, 16),
        simd_shuffle_xor(vn.z, 16),
        simd_shuffle_xor(vn.w, 16)
    );
    bool is_hi = (lane >= 16);
    float4 x0 = is_hi ? partner : vn;
    float4 x1 = is_hi ? vn : partner;
    ulong pair0 = ulong(lane & 15u) << 2;
    device const float* f = freqs + s * fs_stride + h * fh_stride + (pair0 << 2);

    float4 r;
    if (!is_hi) {
        r.x = (x0.x * f[0]) + (x1.x * f[1]);
        r.y = (x0.y * f[4]) + (x1.y * f[5]);
        r.z = (x0.z * f[8]) + (x1.z * f[9]);
        r.w = (x0.w * f[12]) + (x1.w * f[13]);
    } else {
        r.x = (x0.x * f[2]) + (x1.x * f[3]);
        r.y = (x0.y * f[6]) + (x1.y * f[7]);
        r.z = (x0.z * f[10]) + (x1.z * f[11]);
        r.w = (x0.w * f[14]) + (x1.w * f[15]);
    }
    bfloat4 rb = f4_bf16(r);
    if (is_k == 0u) {
        q_out[sh * 32 + lane] = rb;
    } else {
        ulong d0 = ulong(lane) << 2;
        ulong base = h * 128ul * S + d0 * S + s;
        k_hds[base] = rb.x;
        k_hds[base + S] = rb.y;
        k_hds[base + 2ul * S] = rb.z;
        k_hds[base + 3ul * S] = rb.w;
    }
}
"""
)


def _compile_lib(name: str, src: str):
    if name in _LIB_CACHE:
        return _LIB_CACHE[name]
    with _SHADER_LOCK:
        if name in _LIB_CACHE:
            return _LIB_CACHE[name]
        try:
            compile_shader = getattr(torch.mps, "compile_shader", None)
            lib = None if compile_shader is None else compile_shader(src)
        except Exception:
            lib = None
        _LIB_CACHE[name] = lib
        return lib


def _scales_eligible(scales: tuple[torch.Tensor | None, ...], device: torch.device, dtype: torch.dtype, grad_on: bool) -> bool:
    for sc in scales:
        if sc is not None and (sc.device != device or sc.dtype != dtype or (grad_on and sc.requires_grad)):
            return False
    return True


def _rope_shapes_eligible(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, rot_dim: int) -> bool:
    if q.ndim != 4 or k.ndim != 4 or q.shape != k.shape:
        return False
    B, S, H, D = q.shape
    if D <= 0 or (D & 1) != 0 or (rot_dim != 0 and rot_dim != D):
        return False
    if freqs_cis.ndim != 6 or freqs_cis.shape[-3:] != (D >> 1, 2, 2):
        return False
    return freqs_cis.shape[0] in (1, B) and freqs_cis.shape[1] == S and freqs_cis.shape[2] in (1, H)


def _rope_inputs_eligible(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor | None,
    k_scale: torch.Tensor | None,
    rot_dim: int,
) -> bool:
    if os.environ.get("REMI_MPS_METAL_ROPE", "1") == "0" or torch.compiler.is_compiling():
        return False
    dev = q.device
    if dev.type != "mps" or k.device != dev or freqs_cis.device != dev:
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or freqs_cis.dtype != torch.float32:
        return False
    grad_on = torch.is_grad_enabled()
    if grad_on and (q.requires_grad or k.requires_grad or freqs_cis.requires_grad):
        return False
    if not _scales_eligible((q_scale, k_scale), dev, q.dtype, grad_on):
        return False
    return _rope_shapes_eligible(q, k, freqs_cis, rot_dim)


def _aligned_bf16_4(t: torch.Tensor) -> torch.Tensor:
    tc = t.contiguous()
    return tc.clone() if (tc.storage_offset() & 3) else tc


def _launch_fused_rms_rope_b1_d128(
    lib,
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_c: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    epsilon: float,
    fs_stride: int,
    fh_stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, S, H, D = q.shape
    qc = _aligned_bf16_4(q)
    kc = _aligned_bf16_4(k)
    qsc = _aligned_bf16_4(q_scale)
    ksc = _aligned_bf16_4(k_scale)
    q_out = torch.empty_like(qc)
    k_hds = torch.empty((1, H, D, S), device=q.device, dtype=q.dtype)
    n_tg = (S * H + 1) >> 1
    lib.fused_rms_rope_b1_kt_d128_bf16(
        qc,
        kc,
        qsc,
        ksc,
        freqs_c,
        q_out,
        k_hds,
        S,
        H,
        fs_stride,
        fh_stride,
        float(epsilon),
        threads=(n_tg * 64, 2),
        group_size=(64, 1),
    )
    return q_out, k_hds.permute(0, 3, 1, 2)


def mps_rms_rope_split_half(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor | None,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Bitwise-exact MPS fast path for ``comfy_kitchen.rms_rope_split_half`` on BF16 Q/K + FP32 freqs.

    Returns ``None`` whenever any precondition fails so callers cleanly fall back to
    ``comfy_kitchen.rms_rope_split_half``. Set ``REMI_MPS_METAL_ROPE=0`` to force the reference path.
    """
    if k_scale is None:
        k_scale = q_scale
    if not _rope_inputs_eligible(q, k, freqs_cis, q_scale, k_scale, rot_dim):
        return None
    lib = _compile_lib("rope", _ROPE_METAL_SRC)
    if lib is None:
        return None

    B, S, H, D = q.shape
    if B == 1 and D == 128 and S > 0 and H > 0 and S * H <= (1 << 30) and q_scale is not None and k_scale is not None and q_scale.shape == (128,) and k_scale.shape == (128,):
        freqs_c = freqs_cis.contiguous()
        fs_stride = freqs_c.stride(1)
        fh_stride = 0 if freqs_c.shape[2] == 1 else freqs_c.stride(2)
        return _launch_fused_rms_rope_b1_d128(lib, q, k, freqs_c, q_scale, k_scale, epsilon, fs_stride, fh_stride)

    half_D = D >> 1
    q_n = F.rms_norm(q, (D,), weight=q_scale, eps=epsilon)
    k_n = F.rms_norm(k, (D,), weight=k_scale, eps=epsilon)
    if B == 0 or S == 0 or H == 0:
        return q_n, k_n

    # Guarantee fresh, contiguous, non-aliasing buffers before in-place Metal rotation.
    if not q_n.is_contiguous() or q_n.data_ptr() == q.data_ptr():
        q_n = q_n.contiguous().clone()
    if not k_n.is_contiguous() or k_n.data_ptr() == k.data_ptr() or k_n.data_ptr() == q_n.data_ptr():
        k_n = k_n.contiguous().clone()

    freqs_c = freqs_cis.contiguous()
    fb_stride = 0 if freqs_c.shape[0] == 1 else freqs_c.stride(0)
    fs_stride = freqs_c.stride(1)
    fh_stride = 0 if freqs_c.shape[2] == 1 else freqs_c.stride(2)

    lib.rope_split_half_bf16(
        q_n,
        k_n,
        freqs_c,
        B,
        S,
        H,
        D,
        fb_stride,
        fs_stride,
        fh_stride,
        threads=(half_D, B * S * H, 2),
        group_size=(min(half_D, 256), 1, 1),
    )
    return q_n, k_n


def _is_colmajor_candidate(mod: torch.nn.Module, min_dim: int) -> bool:
    if not isinstance(mod, torch.nn.Linear):
        return False
    if getattr(mod, "weight_function", None):
        return False
    w = getattr(mod, "weight", None)
    if type(w) is not torch.nn.Parameter or type(w.data) is not torch.Tensor:
        return False
    if w.device.type != "mps" or w.dtype != torch.bfloat16 or w.ndim != 2:
        return False
    if w.shape[0] < min_dim or w.shape[1] < min_dim or not w.is_contiguous():
        return False
    return not (w.is_inference() and not torch.is_inference_mode_enabled())


def _storage_owner_counts(root: torch.nn.Module) -> dict[int, int]:
    counts: dict[int, int] = {}
    seen_tids: set[int] = set()
    for t in (*root.parameters(), *root.buffers()):
        tid = id(t)
        if tid in seen_tids:
            continue
        seen_tids.add(tid)
        if type(t.data) is not torch.Tensor or t.device.type != "mps":
            continue
        try:
            sptr = t.untyped_storage().data_ptr()
        except Exception:
            continue
        counts[sptr] = counts.get(sptr, 0) + 1
    return counts


def prepare_mps_colmajor_linears(root: torch.nn.Module, *, min_dim: int = 2048) -> int:
    """Convert eligible resident MPS BF16 Linear weights in ``root.blocks`` to column-major layout.

    Preserves exact mathematical and int16 bitwise GEMM outputs (``W.t().contiguous().t()``),
    converts at most ~32 MiB before syncing so transient memory stays bounded, skips quantized /
    hooked / aliased-storage / view weights, and is an O(1)-per-weight check once converted.
    Set ``REMI_MPS_COLMAJOR_LINEAR=0`` to disable.
    """
    if os.environ.get("REMI_MPS_COLMAJOR_LINEAR", "1") == "0":
        return 0
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return 0
    blocks = getattr(root, "blocks", None)
    if blocks is None:
        return 0

    candidates = [m for m in blocks.modules() if _is_colmajor_candidate(m, min_dim)]
    if not candidates:
        return 0

    sptr_counts = _storage_owner_counts(root)
    converted = 0
    pending_bytes = 0
    seen_params: set[int] = set()
    for mod in candidates:
        w = mod.weight
        pid = id(w)
        if pid in seen_params:
            continue
        seen_params.add(pid)
        st = w.untyped_storage()
        if w.storage_offset() != 0 or st.nbytes() != w.nbytes or sptr_counts.get(st.data_ptr(), 0) != 1:
            continue
        w.data = w.data.t().contiguous().t()
        converted += 1
        pending_bytes += w.nbytes
        if pending_bytes >= 32 * 1024 * 1024:
            torch.mps.synchronize()
            pending_bytes = 0
    if pending_bytes > 0:
        torch.mps.synchronize()
    return converted


_SCALE_SOFTMAX_METAL_SRC = (
    _METAL_BF16_COMMON
    + r"""
inline float round_bf16_1(float v) {
    return float(f32_to_bf16_rne(v));
}

inline float4 round_bf16_4(float4 v) {
    return float4(f4_bf16(v));
}

inline void omerge(thread float& m, thread float& d, float m2, float d2) {
    if (isnan(m) || isnan(m2)) {
        m = NAN;
        d = NAN;
        return;
    }
    if (m2 == -INFINITY) return;
    if (m == -INFINITY) {
        m = m2;
        d = d2;
        return;
    }
    if (m2 > m) {
        d = d * exp(m - m2) + d2;
        m = m2;
    } else {
        d = d + d2 * exp(m2 - m);
    }
}

kernel void scale_softmax_exact_bf16(
    device bfloat4* buf [[buffer(0)]],
    constant ulong& rows [[buffer(1)]],
    constant ulong& N4 [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    ulong row = ulong(tg_id) * ulong(simds_per_tg) + ulong(sid);
    if (row >= rows) return;
    device bfloat4* r4 = buf + row * N4;
    ulong main4 = (N4 / 32) * 32;

    float4 vm = float4(-INFINITY);
    float4 vd = float4(0.0f);
    for (ulong i = lane; i < main4; i += 32) {
        float4 v = round_bf16_4(float4(r4[i]) * scale);
        bool4 has_nan = isnan(vm) | isnan(v);
        bool4 gt = v > vm;
        float4 nm = select(select(vm, v, gt), float4(NAN), has_nan);
        float4 vd_gt = select(vd * exp(vm - v), float4(0.0f), vm == -INFINITY) + 1.0f;
        float4 vd_le = vd + select(exp(v - vm), float4(0.0f), v == -INFINITY);
        vd = select(select(vd_le, vd_gt, gt), float4(NAN), has_nan);
        vm = nm;
    }
    float m = vm.x, d = vd.x;
    ulong cols = N4 * 4;
    device bfloat* r = (device bfloat*)r4;
    for (ulong i = main4 * 4 + lane; i < cols; i += 32) {
        float v = round_bf16_1(float(r[i]) * scale);
        omerge(m, d, v, 1.0f);
    }
    omerge(m, d, vm.y, vd.y);
    omerge(m, d, vm.z, vd.z);
    omerge(m, d, vm.w, vd.w);
    for (uint off = 16; off > 0; off >>= 1) {
        float om = simd_shuffle_down(m, off);
        float od = simd_shuffle_down(d, off);
        omerge(m, d, om, od);
    }
    m = simd_broadcast_first(m);
    d = simd_broadcast_first(d);
    float inv = precise::divide(1.0f, d);
    for (ulong i = lane; i < N4; i += 32) {
        float4 v = round_bf16_4(float4(r4[i]) * scale);
        r4[i] = f4_bf16(exp(v - m) * inv);
    }
}
"""
)


def _scale_softmax_eligible(sim: torch.Tensor, scale: float) -> tuple[int, int] | None:
    if os.environ.get("REMI_MPS_SCALE_SOFTMAX", "1") == "0":
        return None
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return None
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale):
        return None
    if sim.device.type != "mps" or sim.dtype != torch.bfloat16 or sim.ndim != 3 or not sim.is_contiguous():
        return None
    if (sim.storage_offset() & 3) != 0:
        return None
    rows = sim.shape[0] * sim.shape[1]
    cols = sim.shape[2]
    if rows < 256 or rows > (1 << 30) or cols < 128 or (cols & 3) != 0:
        return None
    return rows, cols >> 2


def mps_scale_softmax_inplace_bf16(sim: torch.Tensor, scale: float) -> bool:
    """Bitwise-exact in-place MPS Metal fused ``(sim * scale).softmax(dim=-1)`` for BF16.

    Replicates MPSGraph's 32-lane vec4 online softmax reduction down to the last bit while
    eliminating the intermediate ``sim * scale`` and output softmax allocations.
    Set ``REMI_MPS_SCALE_SOFTMAX=0`` to force the reference path.
    """
    dims = _scale_softmax_eligible(sim, scale)
    if dims is None:
        return False
    lib = _compile_lib("scale_softmax", _SCALE_SOFTMAX_METAL_SRC)
    if lib is None:
        return False
    rows, n4 = dims
    n_tg = (rows + 1) >> 1
    lib.scale_softmax_exact_bf16(sim, rows, n4, float(scale), threads=(n_tg * 64,), group_size=(64,))
    return True


_WAN_RMS_METAL_SRC = (
    _METAL_BF16_COMMON
    + r"""
kernel void wan_rms_apply_vec4_bf16(
    device const bfloat4* x [[buffer(0)]],
    device const bfloat4* denom [[buffer(1)]],
    device const bfloat* gamma [[buffer(2)]],
    device bfloat4* out [[buffer(3)]],
    constant ulong& B [[buffer(4)]],
    constant ulong& C [[buffer(5)]],
    constant ulong& S4 [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]
) {
    ulong s4 = ulong(gid.x), c = ulong(gid.y), b = ulong(gid.z);
    if (s4 >= S4 || c >= C || b >= B) return;
    ulong idx = (b * C + c) * S4 + s4;
    float4 d_raw = float4(denom[b * S4 + s4]);
    float4 d_bf = float4(f4_bf16(select(d_raw, float4(1e-12f), d_raw < 1e-12f)));
    float4 v = float4(x[idx]);
    float4 n = float4(f4_bf16(float4(
        precise::divide(v.x, d_bf.x),
        precise::divide(v.y, d_bf.y),
        precise::divide(v.z, d_bf.z),
        precise::divide(v.w, d_bf.w)
    )));
    float4 ns = float4(f4_bf16(n * scale));
    out[idx] = f4_bf16(ns * float(gamma[c]));
}

kernel void wan_rms_apply_scalar_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* denom [[buffer(1)]],
    device const bfloat* gamma [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant ulong& B [[buffer(4)]],
    constant ulong& C [[buffer(5)]],
    constant ulong& S [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]
) {
    ulong s = ulong(gid.x), c = ulong(gid.y), b = ulong(gid.z);
    if (s >= S || c >= C || b >= B) return;
    ulong idx = (b * C + c) * S + s;
    float d_raw = float(denom[b * S + s]);
    float d_bf = float(f32_to_bf16_rne(d_raw < 1e-12f ? 1e-12f : d_raw));
    float v = float(x[idx]);
    float n = float(f32_to_bf16_rne(precise::divide(v, d_bf)));
    float ns = float(f32_to_bf16_rne(n * scale));
    out[idx] = f32_to_bf16_rne(ns * float(gamma[c]));
}
"""
)


def _wan_rms_eligible(x: torch.Tensor, gamma: torch.Tensor) -> tuple[int, int, int] | None:
    if os.environ.get("REMI_MPS_WAN_RMS_NORM", "1") == "0":
        return None
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return None
    if x.device.type != "mps" or x.dtype != torch.bfloat16 or x.ndim < 3:
        return None
    B, C = x.shape[0], x.shape[1]
    if B == 0 or C == 0 or x.numel() == 0 or B > 65535 or C > 65535:
        return None
    S = x.numel() // (B * C)
    if S > (1 << 30) or gamma.shape != (C,) + (1,) * (x.ndim - 2):
        return None
    return B, C, S


def mps_wan_rms_norm_bf16(x: torch.Tensor, gamma: torch.Tensor, scale: float) -> torch.Tensor | None:
    """Bitwise-exact MPS fast path for channel-first bias-free ``WanVAE.RMS_norm`` on BF16."""
    dims = _wan_rms_eligible(x, gamma)
    if dims is None:
        return None
    lib = _compile_lib("wan_rms", _WAN_RMS_METAL_SRC)
    if lib is None:
        return None

    B, C, S = dims
    xc = x.contiguous()
    denom = xc.norm(2, dim=1).contiguous()
    g = gamma.to(device=xc.device, dtype=torch.bfloat16).reshape(C).contiguous()
    out = torch.empty_like(xc)
    if (S & 3) == 0 and (xc.storage_offset() & 3) == 0:
        S4 = S >> 2
        lib.wan_rms_apply_vec4_bf16(xc, denom, g, out, B, C, S4, float(scale), threads=(S4, C, B), group_size=(min(S4, 256), 1, 1))
    else:
        lib.wan_rms_apply_scalar_bf16(xc, denom, g, out, B, C, S, float(scale), threads=(S, C, B), group_size=(min(S, 256), 1, 1))
    return out
