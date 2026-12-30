"""User-supplied runtime artifacts for replay and checkpoint validation."""

import os
from pathlib import Path


def runtime_options(root):
    root = Path(root)
    checkpoint = root / os.environ['DM05_RL_VLA_CHECKPOINT']
    context = root / os.environ['DM05_RL_CONTEXT_CHECKPOINT']
    engine = os.environ.get('DM05_RL_VISION_ENGINE')
    return dict(checkpoint=checkpoint, context_checkpoint=context,
                backend='fast' if engine else 'default', diffusion_steps=6 if engine else 10,
                vision_engine=root / engine if engine else None)
