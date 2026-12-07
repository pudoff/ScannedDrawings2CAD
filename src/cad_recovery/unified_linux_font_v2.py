"""Register the pinned Linux font without activating historical profile factories."""
import os
from pathlib import Path
from .unified_release_runtime_v1 import load_distribution,digest


def prepare(root):
    root=Path(root).resolve()
    _,index,_=load_distribution(root)
    font=index.get('font')
    if not font:raise ValueError('Pinned Linux CAD font is required')
    path=Path(os.environ.get('WINDIR','/font'))/'Fonts'/font['file']
    if not path.is_file() or digest(path)!=font['sha256']:
        raise ValueError('Pinned Linux CAD font differs')
    from .compact_runtime_v1 import _prepare_pinned_font
    _prepare_pinned_font(index)
    return dict(file=font['file'],sha256=font['sha256'],historical_profile_adapters_activated=False)
