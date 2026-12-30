"""DM05 Marvin experiment configuration.

The command-line wrapper remains in ``playground/dm05_marvin_sft.py`` so
existing Slurm submissions keep their entrypoint.
"""

from dataclasses import dataclass, field
from typing import Literal

from opendm.constants.precision import BF16_MIXED_PRECISION_POLICY
from opendm.data.transforms import Normalize
from opendm.exp.dm05_exp import DM05DataConfig as _DM05DataConfig
from opendm.exp.dm05_exp import DM05Exp as _DM05Exp
from opendm.exp.dm05_exp import DM05InferenceConfig as _DM05InferenceConfig
from opendm.exp.dm05_exp import DM05ModelConfig as _DM05ModelConfig
from opendm.exp.dm05_exp import DM05OptimizerConfig as _DM05OptimizerConfig
from opendm.exp.dm05_exp import DM05TrainerConfig as _DM05TrainerConfig


@dataclass
class DM05DataConfig(_DM05DataConfig):
    dataset_name: str = field(default="peg_in_hole")

    def build_dataset(self, *args, **kwargs):
        dataset, collator = super().build_dataset(*args, **kwargs)

        for transform in dataset.transforms.transforms:
            if isinstance(transform, Normalize):
                transform.clip_to_bounds = False

        return dataset, collator


@dataclass
class DM05ModelConfig(_DM05ModelConfig):
    precision_policy: Literal["bf16_mixed", "fp32_mixed"] = field(
        default=BF16_MIXED_PRECISION_POLICY
    )


@dataclass
class DM05OptimizerConfig(_DM05OptimizerConfig):
    base_lr: float = field(default=2.5e-5)


@dataclass
class DM05TrainerConfig(_DM05TrainerConfig):
    output_dir: str = field(default="user_checkpoints/dm05_marvin_sft")
    per_device_train_batch_size: int = field(default=8)
    gradient_accumulation_steps: int = field(default=1)
    save_steps: int = field(default=10000)
    num_train_steps: int = field(default=50000)
    save_only_model: bool = field(default=False)


@dataclass
class DM05InferenceConfig(_DM05InferenceConfig):
    output_action_dim: int = field(default=16)
    image_prompts: list[str] = field(
        default_factory=lambda: ["Head", "Left wrist", "Right wrist"]
    )


@dataclass
class DM05Exp(_DM05Exp):
    use_lora: bool | None = field(default=False)
    model_config: DM05ModelConfig = field(default_factory=DM05ModelConfig)
    optimizer_config: DM05OptimizerConfig = field(default_factory=DM05OptimizerConfig)
    trainer_config: DM05TrainerConfig = field(default_factory=DM05TrainerConfig)
    data_config: DM05DataConfig = field(default_factory=DM05DataConfig)
    inference_config: DM05InferenceConfig = field(
        default_factory=DM05InferenceConfig
    )


__all__ = [
    "DM05DataConfig",
    "DM05Exp",
    "DM05InferenceConfig",
    "DM05ModelConfig",
    "DM05OptimizerConfig",
    "DM05TrainerConfig",
]
