"""Ensure the project root is importable so ``import psha`` works under pytest."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
