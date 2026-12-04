"""Install the complete weak-family consumer at the actual V16 stack hook."""
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def whole_weak_curvature():
    from . import cad_object_assembly_v9 as stage
    from .continued_weak_curvature_fitter_v1 import Fitter
    with patch.object(stage,'Fitter',Fitter):yield
