import os

from opendm.constants.robot import RobotStateDesc
from opendm.dataset.register import register_dataset


DATA_ROOT = os.environ.get("DM05_NEW_PEG_DATA_ROOT", "./data/new_peg_in_hole")
ARM_STATE_DESC = [RobotStateDesc.JOINT] * 7 + [RobotStateDesc.GRIPPER]

register_dataset(
    {
        "new_peg_in_hole": {
            "jsonl_dir": f"{DATA_ROOT}/train",
            "image_dir": DATA_ROOT,
            "image_keys": ["images_1", "images_2", "images_3"],
            "image_prompts": ["Head", "Left wrist", "Right wrist"],
            "robot_type": "Marvin Pro",
            "state_desc": ARM_STATE_DESC * 2,
            "control_mode": "joint",
            "fps": 50,
        },
    },
)
