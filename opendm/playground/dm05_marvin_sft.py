"""Compatibility CLI for the DM05 Marvin experiment."""

import tyro

from opendm.dm05.marvin import (
    DM05DataConfig,
    DM05Exp,
    DM05InferenceConfig,
    DM05ModelConfig,
    DM05OptimizerConfig,
    DM05TrainerConfig,
)

__all__ = [
    "DM05DataConfig",
    "DM05Exp",
    "DM05InferenceConfig",
    "DM05ModelConfig",
    "DM05OptimizerConfig",
    "DM05TrainerConfig",
]


if __name__ == "__main__":
    exp = tyro.cli(DM05Exp)
    if exp.task == "train":
        exp.train()
    elif exp.task == "inference":
        exp.inference()
    else:
        raise ValueError(f"Invalid task: {exp.task}")
