"""Atomic Linux directory publication; an existing destination always survives."""
import ctypes
import errno
import os
from pathlib import Path
import stat
import sys

RENAME_NOREPLACE=1


def _renameat2():
    library=ctypes.CDLL(None,use_errno=True)
    try:function=library.renameat2
    except AttributeError:
        raise OSError(errno.ENOTSUP,'Atomic Linux no-replace publication is unavailable') from None
    function.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
    function.restype=ctypes.c_int
    return function


def _identity(value):return value.st_dev,value.st_ino


def publish(stage,target):
    """Publish a verified sibling stage without replacing even an empty directory.

    Unsupported kernels/filesystems fail closed. No fallback overwrites a
    competing directory, and this function deletes no failed/foreign content.
    """
    if sys.platform!='linux':raise OSError(errno.ENOTSUP,'Linux publication required')
    stage,target=Path(stage).absolute(),Path(target).absolute()
    if stage.parent!=target.parent or stage.name==target.name:
        raise ValueError('Distinct same-parent retained cache directories required')
    parent=stage.parent
    for ancestor in (parent,*parent.parents):
        if ancestor.is_symlink() or getattr(ancestor,'is_junction',lambda:False)():
            raise ValueError('Linked cache publication parent')
    expected=stage.lstat()
    if not stat.S_ISDIR(expected.st_mode):raise ValueError('Regular stage directory required')
    descriptor=os.open(parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        parent_identity=_identity(os.fstat(descriptor))
        if _identity(parent.stat())!=parent_identity:
            raise ValueError('Cache parent changed while opening publication scope')
        current=os.stat(stage.name,dir_fd=descriptor,follow_symlinks=False)
        if not stat.S_ISDIR(current.st_mode) or _identity(current)!=_identity(expected):
            raise ValueError('Cache stage changed before publication')
        rename=_renameat2()
        ctypes.set_errno(0)
        result=rename(descriptor,os.fsencode(stage.name),descriptor,os.fsencode(target.name),RENAME_NOREPLACE)
        if result:
            code=ctypes.get_errno() or errno.EIO
            raise OSError(code,'Atomic retained cache no-replace publication failed',str(target))
        published=os.stat(target.name,dir_fd=descriptor,follow_symlinks=False)
        if _identity(published)!=_identity(expected) or not stat.S_ISDIR(published.st_mode):
            raise ValueError('Published cache identity differs from verified stage')
        if parent.is_symlink() or _identity(parent.stat())!=parent_identity:
            raise ValueError('Cache parent changed after publication; diagnostic content retained')
        return target
    finally:os.close(descriptor)
