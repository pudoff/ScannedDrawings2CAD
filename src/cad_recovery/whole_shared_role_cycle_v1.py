"""Switch C7's isolated hooks, preserving every preceding runtime version."""
from contextlib import contextmanager
from unittest.mock import patch
from . import whole_source_family_cycle_v1 as previous
from .shared_role_cycle_v1 import apply
from .shared_cycle_role_guard_v1 import apply as role_guard


@contextmanager
def whole_shared_role_cycle():
    with patch.object(previous,'apply',apply),patch.object(previous,'role_guard',role_guard):
        yield
