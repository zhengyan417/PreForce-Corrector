"""Training-free real-time chunking for flow-matching action policies."""

from dataclasses import dataclass
import math

import torch


def require_fast_backend(backend):
    if backend != "fast":
        raise ValueError("RTC is supported only by the FastInfer backend")


@dataclass(frozen=True)
class RTCCondition:
    target: torch.Tensor  # [B, H, D], normalized and right-padded
    overlap: int  # H - s, the previous chunk available at this observation
    delay: int  # d, the forecast number of actions consumed during inference
    max_guidance: float = 5.0
    dimensions: torch.Tensor | None = None  # False where the target is undefined
    training_time: bool = False
    shared_flow_time: bool = False  # legacy RTC checkpoints use a scalar AdaRMS time


def sample_rtc_training_flow(action, action_mask, max_delay, *, noise=None, base_time=None, delays=None):
    """Create training-time RTC flow-matching inputs and suffix-only targets.

    DM05 uses noise-to-data time, so clean conditioned actions have time zero.
    Delays are sampled uniformly from integer ticks ``[0, max_delay)``.
    """
    if action.ndim != 3:
        raise ValueError("RTC training actions must have shape [B, H, D]")
    batch, horizon, _ = action.shape
    if not 0 < max_delay < horizon:
        raise ValueError("RTC training delay limit must be in [1, horizon)")
    if noise is None:
        noise = torch.randn_like(action)
    if noise.shape != action.shape:
        raise ValueError("RTC training noise must match the action shape")
    if base_time is None:
        base_time = (
            torch.distributions.Beta(1.5, 1.0)
            .sample((batch,))
            .to(action.device, dtype=action.dtype)
            * 0.999
            + 0.001
        )
    if base_time.shape != (batch,):
        raise ValueError("RTC training base times must have shape [B]")
    if delays is None:
        delays = torch.randint(max_delay, (batch,), device=action.device)
    else:
        delays = torch.as_tensor(delays, device=action.device, dtype=torch.long)
    if delays.shape != (batch,) or torch.any(delays < 0) or torch.any(delays >= max_delay):
        raise ValueError("RTC training delays must be in [0, max_delay) for each sample")

    index = torch.arange(horizon, device=action.device)[None, :]
    conditioned = index < delays[:, None]
    time = base_time[:, None].expand(batch, horizon).clone()
    time.masked_fill_(conditioned, 0.0)
    x_t = time[..., None] * noise + (1.0 - time[..., None]) * action
    x_t = x_t * action_mask
    flow_target = noise - action
    suffix_mask = (~conditioned)[..., None].to(dtype=action_mask.dtype)
    loss_mask = action_mask * suffix_mask
    return x_t, time, flow_target, loss_mask, delays


def rtc_soft_mask(horizon, overlap, delay, *, device=None):
    """Equation 5 from RTC, with ``overlap = H - s``."""
    if not 0 <= delay <= overlap <= horizon:
        raise ValueError("RTC delay must fit in the overlap and horizon")
    index = torch.arange(horizon, device=device, dtype=torch.float32)
    c = (overlap - index) / (overlap - delay + 1)
    exponential = c * torch.expm1(c) / math.expm1(1.0)
    return torch.where(index < delay, 1.0, torch.where(index < overlap, exponential, 0.0))


def rtc_sample(initial_noise, velocity, condition, steps, action_mask):
    """Integrate reverse-time ΠGDM with RTC's exponentially soft mask."""
    if steps < 1:
        raise ValueError("RTC requires at least one denoising step")
    if condition.training_time:
        return rtc_sample_training_time(initial_noise, velocity, condition, steps, action_mask)
    if not math.isfinite(condition.max_guidance) or condition.max_guidance <= 0:
        raise ValueError("RTC guidance cap must be positive and finite")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("RTC guidance requires inference mode to be disabled")

    state = initial_noise.float()
    batch, horizon, dimensions = state.shape
    target = condition.target.to(device=state.device, dtype=state.dtype)
    if target.shape != state.shape or not torch.isfinite(target).all():
        raise ValueError("RTC target must match the noise shape and be finite")
    weights = rtc_soft_mask(
        horizon, condition.overlap, condition.delay, device=state.device
    )[None, :, None]
    if condition.dimensions is not None:
        active = torch.as_tensor(condition.dimensions, device=state.device, dtype=torch.bool)
        if active.shape != (dimensions,):
            raise ValueError("RTC dimension mask must match the action dimension")
        weights = weights * active[None, None, :]
    if action_mask is not None:
        try:
            action_mask = torch.broadcast_to(
                action_mask.to(device=state.device, dtype=state.dtype), state.shape
            )
        except RuntimeError as error:
            raise ValueError("RTC action mask must broadcast to the action chunk") from error
        weights = weights * action_mask

    def masked(value):
        return value if action_mask is None else value * action_mask

    for index in range(steps):
        time = 1.0 - index / steps  # DM05's reverse time, 1=noise and 0=clean
        time_tensor = initial_noise.new_full((batch,), time)
        tau = 1.0 - time
        ratio = (
            (tau * tau + time * time) / (tau * time)
            if tau > 0 and time > 0
            else math.inf
        )
        gain = min(condition.max_guidance, ratio)
        with torch.enable_grad():
            noisy = masked(state.detach()).requires_grad_(True)
            flow = velocity(noisy, time_tensor).float()
            clean = noisy - time * flow
            correction, = torch.autograd.grad(
                clean,
                noisy,
                grad_outputs=(target - clean.detach()) * weights,
            )
        # DM05 parameterizes noise-to-data time, the reverse of paper τ.
        state = (masked(state) - (flow.detach() - gain * correction.float()) / steps).detach()
    return masked(state)


@torch.no_grad()
def rtc_sample_training_time(initial_noise, velocity, condition, steps, action_mask):
    """Euler sample with clean, fixed action prefixes learned during fine-tuning."""
    if steps < 1:
        raise ValueError("RTC requires at least one denoising step")
    state = initial_noise.float()
    batch, horizon, _ = state.shape
    target = condition.target.to(device=state.device, dtype=state.dtype)
    if target.shape != state.shape or not torch.isfinite(target).all():
        raise ValueError("RTC target must match the noise shape and be finite")
    if not 0 <= condition.delay <= condition.overlap <= horizon:
        raise ValueError("RTC delay must fit in the overlap and horizon")
    if action_mask is not None:
        try:
            action_mask = torch.broadcast_to(
                action_mask.to(device=state.device, dtype=state.dtype), state.shape
            )
        except RuntimeError as error:
            raise ValueError("RTC action mask must broadcast to the action chunk") from error
    delay = condition.delay
    if condition.shared_flow_time:
        times = initial_noise.new_empty((batch,))
    else:
        times = state.new_empty((batch, horizon))
        times[:, :delay] = 0.0
    fixed = target[:, :delay]
    for index in range(steps):
        time = 1.0 - index / steps
        if condition.shared_flow_time:
            times.fill_(time)
        else:
            times[:, delay:] = time
        if action_mask is None:
            state[:, :delay] = fixed
        else:
            state[:, :delay] = fixed * action_mask[:, :delay]
            state = state * action_mask
        flow = velocity(state, times).float()
        state = state - flow / steps
        if delay:
            state[:, :delay] = fixed if action_mask is None else fixed * action_mask[:, :delay]
    return state if action_mask is None else state * action_mask
