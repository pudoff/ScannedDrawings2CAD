"""Use complete glyph context inside the existing source-owned role receivers."""
from contextlib import contextmanager,ExitStack
from unittest.mock import patch


@contextmanager
def whole_glyph_context():
    from . import continued_source_region_roles_v1 as source,continued_grid_role_revision_v1 as grid
    from .continued_glyph_context_v1 import source_glyph_context,grid_glyph_context
    with ExitStack() as stack:
        stack.enter_context(patch.object(source,'glyph_context',source_glyph_context))
        stack.enter_context(patch.object(grid,'glyph_context',grid_glyph_context))
        yield
