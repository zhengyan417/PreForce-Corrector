"""Register a user-provided Marvin peg-in-hole training dataset."""

import os
from pathlib import Path

from opendm.constants.robot import RobotStateDesc
from opendm.dataset.register import register_dataset

DATA_ROOT = Path(os.environ["DM05_DATA_ROOT"]).expanduser()
MEDIA_ROOT = Path(os.environ.get("DM05_MEDIA_ROOT", str(DATA_ROOT))).expanduser()
ARM_STATE_DESC = [RobotStateDesc.JOINT] * 7 + [RobotStateDesc.GRIPPER]

register_dataset(
    {
        "peg_in_hole": {
            "jsonl_dir": str(DATA_ROOT / "train"),
            "image_dir": str(MEDIA_ROOT),
            "image_keys": ["images_1", "images_2", "images_3"],
            "image_prompts": ["Head", "Left wrist", "Right wrist"],
            "robot_type": "Marvin Pro",
            "control_mode": "joint",
            "state_desc": ARM_STATE_DESC * 2,
            "fps": 50,
        },
    }
)
