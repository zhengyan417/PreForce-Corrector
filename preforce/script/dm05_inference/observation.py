"""Canonical observation shared by inference and training."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


JOINT_INDICES = (*range(7), *range(8, 15))
OBS_WIDTHS = (1024, 14, 12, 16)
OBS_DIM = sum(OBS_WIDTHS)
JOINT_DIM = len(JOINT_INDICES)
ACTION_DIM = OBS_WIDTHS[-1]
Vector = Tensor | Sequence[float]


@dataclass(frozen=True)
class PegObservation:
    token: Vector
    fk: Vector
    wrench: Vector
    base_target: Vector

    def _fields(self) -> tuple[Vector, Vector, Vector, Vector]:
        return self.token, self.fk, self.wrench, self.base_target

    def as_tensors(self, device: torch.device | str = 'cpu') -> PegObservation:
        fields = tuple(
            torch.as_tensor(value, device=device, dtype=torch.float32).detach()
            for value in self._fields()
        )
        if fields[0].ndim not in (1, 2):
            raise ValueError('observation tensors must be vectors or batched matrices')
        batch_shape = fields[0].shape[:-1]
        if any(
            value.shape != (*batch_shape, width)
            for value, width in zip(fields, OBS_WIDTHS)
        ):
            raise ValueError(f'observation widths must be {OBS_WIDTHS}')
        if not all(torch.isfinite(value).all() for value in fields):
            raise ValueError('observation tensors must be finite')
        return PegObservation(*fields)

    def _features(self) -> Tensor:
        return torch.cat(self._fields(), dim=-1)

    def _select(self, mask: Tensor) -> PegObservation:
        return PegObservation(*(value[mask] for value in self._fields()))


def header_stamp_ns(message):
    header = getattr(message, 'header', None)
    if header is None:
        return None
    stamp = header.stamp
    if stamp.sec < 0 or not 0 <= stamp.nanosec < 1_000_000_000:
        return None
    return stamp.sec * 1_000_000_000 + stamp.nanosec or None
