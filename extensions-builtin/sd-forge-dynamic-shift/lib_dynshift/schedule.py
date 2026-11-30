"""
Dynamic-shift sigma schedule math for flow-matching models (pure python, no torch).

Background:
    Forge Neo's flow models (Anima / PredictionDiscreteFlow) map a uniform
    timestep t in (0, 1] to a noise level via the "time SNR shift":

        sigma(t, s) = s * t / (1 + (s - 1) * t)

    The built-in "Shift" slider applies ONE constant s to the whole schedule.
    Here we interpolate s per-step between shift_start (step 0, high noise /
    composition phase) and shift_end (last step, low noise / detail phase),
    producing a schedule that can e.g. linger in the composition regime early
    while still resolving fine detail late.

    Because PredictionDiscreteFlow.timestep(sigma) == sigma * 1000, any
    monotonically decreasing sigma sequence is a valid schedule for the
    sampler; shift only ever changes step *spacing*.
"""

import math

CURVES = ["Linear", "Cosine", "Exponential"]

# diffusers' FlowMatchEulerDiscreteScheduler (static shift s): its training sigmas are
# time_snr_shift(s, k / 1000) for k = 1000..1, so its sigma_min is time_snr_shift(s, 1/1000);
# set_timesteps spaces the timesteps linearly from sigma_max (1.0) to that sigma_min and then
# applies the shift again. The base grid below follows it, so a constant ramp gives the same
# sigmas as the FlowMatchEulerDiscrete scheduler (and the last step's shift sets the grid's end).
_T_MIN = 1.0 / 1000.0


def grid_end(shift: float) -> float:
    """The last base timestep of an n-step FlowMatchEulerDiscrete grid at constant ``shift``."""
    return time_snr_shift(shift, _T_MIN)


def time_snr_shift(shift: float, t: float) -> float:
    return shift * t / (1.0 + (shift - 1.0) * t)


def _interp_shift(s0: float, s1: float, u: float, curve: str) -> float:
    """Interpolate shift value at progress u in [0, 1] (0 = first step)."""
    if curve == "Cosine":
        w = (1.0 - math.cos(math.pi * u)) / 2.0
    elif curve == "Exponential":
        # geometric interpolation; both shifts are > 0 by UI constraint
        return s0 * (s1 / s0) ** u
    else:  # Linear
        w = u
    return s0 + (s1 - s0) * w


def compute_sigmas(n: int, shift_start: float, shift_end: float, curve: str = "Linear") -> list[float]:
    """
    Compute n+1 sigma values (n steps + trailing 0.0) for a flow-matching
    sampler, with the shift interpolated from shift_start to shift_end
    across the steps.

    Returns a strictly decreasing list of floats ending in 0.0.
    """
    n = max(int(n), 1)
    shift_start = max(float(shift_start), 0.01)
    shift_end = max(float(shift_end), 0.01)

    t_end = grid_end(shift_end)
    sigmas: list[float] = []
    for i in range(n):
        u = i / max(n - 1, 1)                    # 0 .. 1 across steps
        t = 1.0 + (t_end - 1.0) * u              # 1.0 .. grid_end(shift_end), linear
        s = _interp_shift(shift_start, shift_end, u, curve)
        sigmas.append(time_snr_shift(s, t))

    # Enforce strict monotonic decrease. When shift_end > shift_start the
    # raw values can locally rise (sigma increases with shift); clamp them.
    for i in range(1, n):
        if sigmas[i] >= sigmas[i - 1]:
            sigmas[i] = sigmas[i - 1] * 0.9999

    sigmas.append(0.0)
    return sigmas
