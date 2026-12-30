"""Compatibility import for training and archived diagnostics."""
import sys
from script.dm05_inference import execution as _implementation

sys.modules[__name__] = _implementation
