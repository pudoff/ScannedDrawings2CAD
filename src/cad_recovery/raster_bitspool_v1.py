"""Exact thresholded PNG ink in a bounded one-bit spool; source limits stay unchanged."""
from contextlib import contextmanager
from copy import deepcopy
import errno
from tempfile import TemporaryFile

import numpy as np


class InkSpoolResourceError(OSError):
    code = 'ink_spool_resource_limit'


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _spool_io(operation, *args):
    try:
        return operation(*args)
    except OSError as error:
        if error.errno in (errno.ENOSPC, getattr(errno, 'EDQUOT', -1), errno.EFBIG):
            raise InkSpoolResourceError(error.errno, 'Feedback ink temporary storage limit') from error
        raise


class PackedInk:
    def __init__(self, stream, shape, threshold):
        height, width = shape
        _require(type(height) is int and type(width) is int and height > 0 and width > 0,
                 'Positive ink raster dimensions required')
        self.stream, self.shape, self.threshold = stream, shape, threshold
        self.row_bytes = (width + 7) // 8
        self.packed_bytes = self.row_bytes * height

    def __getitem__(self, coordinates):
        y, x = (np.asarray(value) for value in coordinates)
        height, width = self.shape
        _require(x.shape == y.shape and x.dtype.kind in 'iu' and y.dtype.kind in 'iu',
                 'Matching integer ink coordinates required')
        _require(not (np.any(x < 0) or np.any(y < 0) or np.any(x >= width) or np.any(y >= height)),
                 'Ink coordinates outside raster')
        result = np.empty(x.size, dtype=np.uint8)
        if not x.size:
            return result.reshape(x.shape)
        flat_y, flat_x = y.ravel(), x.ravel()
        order = np.argsort(flat_y.astype(np.int64) * width + flat_x)
        groups = np.split(order, np.flatnonzero(np.diff(flat_y[order])) + 1)
        for indices in groups:
            first, last = int(flat_x[indices[0]]) // 8, int(flat_x[indices[-1]]) // 8
            _spool_io(self.stream.seek, int(flat_y[indices[0]]) * self.row_bytes + first)
            data = _spool_io(self.stream.read, last - first + 1)
            if len(data) != last - first + 1:
                raise OSError(errno.EIO, 'Feedback ink spool is truncated')
            window = np.frombuffer(data, dtype=np.uint8)
            values = flat_x[indices].astype(np.int64)
            result[indices] = (window[values // 8 - first] >> (values % 8)) & 1
        return result.reshape(x.shape)


def _strips(reader, shape):
    height, width = shape
    rows = 0
    for top, strip in reader.iter_gray():
        _require(top == rows and isinstance(strip, np.ndarray) and strip.dtype == np.uint8
                 and strip.ndim == 2 and strip.shape[1] == width and 0 < strip.shape[0] <= 128,
                 'PNG feedback strip order or format changed')
        rows += strip.shape[0]
        _require(rows <= height, 'PNG feedback raster exceeded declared height')
        yield strip
    _require(rows == height and reader.validated, 'PNG feedback source did not finish validation')


@contextmanager
def packed_png_ink(reader, reader_factory, threshold_function, *, spool_factory=None):
    """Authenticate both strip passes; preserve the caller's exact threshold math."""
    meta = deepcopy(reader.meta)
    width, height = meta['size_px']
    shape = (height, width)
    histogram = np.zeros(256, dtype=np.int64)
    for strip in _strips(reader, shape):
        histogram += np.bincount(strip.ravel(), minlength=256)
    _require(int(histogram.sum()) == width * height, 'Incomplete PNG feedback histogram')
    threshold = threshold_function(histogram)
    _require(type(threshold) is int and 0 <= threshold <= 255, 'Invalid feedback ink threshold')
    second = reader_factory()
    _require(second.meta == meta, 'PNG feedback source changed between authenticated passes')
    stream = None
    try:
        stream = _spool_io(spool_factory or TemporaryFile)
        ink = PackedInk(stream, shape, threshold)
        for strip in _strips(second, shape):
            packed = np.packbits(strip <= threshold, axis=1, bitorder='little').tobytes()
            count = _spool_io(stream.write, packed)
            if count != len(packed):
                raise OSError(errno.EIO, 'Short feedback ink spool write')
        _require(stream.tell() == ink.packed_bytes, 'Feedback ink spool length differs')
        _spool_io(stream.flush)
        _spool_io(stream.seek, 0)
        yield ink
    except BaseException as original:
        if stream is not None:
            try:
                stream.close()
            except BaseException as cleanup:
                original.add_note('Feedback ink cleanup also failed: ' + type(cleanup).__name__)
        raise
    else:
        _spool_io(stream.close)
