import math

import pytest
import torch

from opendm.model.dm05.rtc import (
    RTCCondition,
    require_fast_backend,
    rtc_sample,
    rtc_soft_mask,
    sample_rtc_training_flow,
)


def test_soft_mask_matches_equation_5():
    mask = rtc_soft_mask(6, 4, 2)
    expected = torch.tensor([
        1.0,
        1.0,
        (2 / 3) * math.expm1(2 / 3) / math.expm1(1.0),
        (1 / 3) * math.expm1(1 / 3) / math.expm1(1.0),
        0.0,
        0.0,
    ])
    torch.testing.assert_close(mask, expected)


def test_guidance_vjp_uses_reverse_time_and_masks_nonoverlap():
    weights = rtc_soft_mask(6, 4, 2)
    assert weights[0] == 1 and weights[1] == 1
    assert 1 > weights[2] > weights[3] > 0
    assert weights.tolist()[4:] == [0, 0]
    noise = torch.zeros(1, 6, 2)
    target = torch.ones_like(noise)
    condition = RTCCondition(target, 4, 2, 2, torch.tensor([True, False]))
    with torch.no_grad():
        result = rtc_sample(noise, lambda x, time: x * .25, condition, 1, None)
    torch.testing.assert_close(result[0, :, 0], weights * 1.5)
    assert torch.count_nonzero(result[0, :, 1]) == 0


def test_action_mask_broadcasts_over_the_chunk():
    noise = torch.zeros(1, 5, 2)
    target = torch.ones_like(noise)
    condition = RTCCondition(target, 3, 1)
    result = rtc_sample(
        noise, lambda x, time: torch.zeros_like(x), condition, 2,
        torch.tensor([[[True, False]]]),
    )
    assert torch.count_nonzero(result[..., 1]) == 0
    assert torch.isfinite(result).all()


def test_rtc_does_not_hard_overwrite_frozen_actions():
    noise = torch.zeros(1, 5, 1)
    target = torch.ones_like(noise)
    condition = RTCCondition(target, 3, 2)
    result = rtc_sample(noise, lambda x, time: torch.zeros_like(x), condition, 1, None)
    assert not torch.equal(result[:, :2], target[:, :2])
    assert torch.count_nonzero(result[:, 3:]) == 0


def test_guidance_rejects_inference_mode_and_bad_attention():
    condition = RTCCondition(torch.ones(1, 3, 1), 2, 1)
    with torch.inference_mode(), pytest.raises(RuntimeError, match='inference mode'):
        rtc_sample(torch.zeros(1, 3, 1), lambda x, time: x, condition, 1, None)
    with pytest.raises(ValueError, match='FastInfer'):
        require_fast_backend('default')
    require_fast_backend('fast')


def test_training_time_rtc_conditions_clean_prefix_and_masks_its_loss():
    action = torch.arange(10, dtype=torch.float32).reshape(2, 5, 1)
    action_mask = torch.ones_like(action)
    noise = torch.full_like(action, 20.0)
    x_t, times, target, loss_mask, delays = sample_rtc_training_flow(
        action,
        action_mask,
        3,
        noise=noise,
        base_time=torch.tensor([0.5, 0.25]),
        delays=torch.tensor([2, 0]),
    )
    assert delays.tolist() == [2, 0]
    torch.testing.assert_close(x_t[0, :2], action[0, :2])
    assert times[0, :2].tolist() == [0.0, 0.0]
    assert loss_mask[0, :2].count_nonzero() == 0
    assert loss_mask[0, 2:].count_nonzero() == 3
    torch.testing.assert_close(x_t[1], 0.25 * noise[1] + 0.75 * action[1])
    torch.testing.assert_close(target, noise - action)


def test_training_time_rtc_sampler_keeps_prefix_and_uses_token_times():
    noise = torch.zeros(1, 5, 1)
    target = torch.ones_like(noise)
    condition = RTCCondition(target, 4, 2, training_time=True)
    seen_times = []

    def velocity(state, time):
        seen_times.append(time.clone())
        return torch.ones_like(state)

    result = rtc_sample(noise, velocity, condition, 2, None)
    torch.testing.assert_close(result[0, :2, 0], torch.ones(2))
    torch.testing.assert_close(result[0, 2:, 0], torch.full((3,), -1.0))
    assert seen_times[0][0].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0]
    assert seen_times[1][0].tolist() == [0.0, 0.0, 0.5, 0.5, 0.5]


def test_shared_flow_trained_rtc_feeds_the_frozen_prefix_before_every_forward(monkeypatch):
    def forbid_vjp(*args, **kwargs):
        raise AssertionError('trained RTC tried to use autograd.grad')

    monkeypatch.setattr(torch.autograd, 'grad', forbid_vjp)
    noise = torch.zeros(1, 5, 1)

    def sample_with_prefix(value):
        target = torch.full_like(noise, value)
        condition = RTCCondition(target, 4, 2, training_time=True, shared_flow_time=True)
        times = []

        def velocity(state, time):
            assert not torch.is_grad_enabled()
            torch.testing.assert_close(state[:, :2], target[:, :2])
            times.append(time.tolist())
            return state[:, :2].mean(dim=1, keepdim=True).expand_as(state)

        result = rtc_sample(noise, velocity, condition, 2, None)
        assert times == [[1.0], [0.5]]
        torch.testing.assert_close(result[:, :2], target[:, :2])
        return result[:, 2:]

    torch.testing.assert_close(sample_with_prefix(1.), torch.full((1, 3, 1), -1.))
    torch.testing.assert_close(sample_with_prefix(2.), torch.full((1, 3, 1), -2.))


def test_fast_prepared_decode_preserves_the_conditioned_prefix_at_every_step():
    from types import SimpleNamespace
    from opendm.infer.dm05_infer_arch import DM05FastForCausalLM

    seen = []

    def suffix(**kwargs):
        state = kwargs['suffix_embeds']
        seen.append(state.clone())
        return 2 * state[:, :2].mean(dim=1, keepdim=True).expand_as(state)

    model = SimpleNamespace(noise_dtype=torch.float32, _action_input_proj=lambda t: t,
                            _action_output_proj=lambda t: t,
                            _slice_suffix_time_modulations=lambda *_: (None,) * 3,
                            action_expert=SimpleNamespace(_suffix_forward_layers_fast_bigkernel=suffix))
    initial = torch.zeros(1, 5, 1)
    prefix = torch.full_like(initial, 2)
    mask = torch.zeros_like(initial, dtype=torch.bool)
    mask[:, :2] = True
    out = DM05FastForCausalLM.decode_fast_prepared(
        model, initial_noise=initial, diffusion_steps=2, action_mask=torch.ones(1, 1, 1),
        prefix_visible_mask=None, prefix_cache_keys=(), prefix_cache_values=(),
        rope_embeddings={}, time_modulations=(), fixed_prefix=prefix, fixed_mask=mask,
    )
    assert len(seen) == 2
    for state in seen:
        torch.testing.assert_close(state[:, :2], prefix[:, :2])
    torch.testing.assert_close(out[:, 2:], torch.full((1, 3, 1), -4.))
