"""Step 1: run the tests. All should pass before building anything."""
import sys

import pytest

import _bootstrap  # noqa: F401  (sets the project root)

sys.exit(pytest.main(["-q"]))
