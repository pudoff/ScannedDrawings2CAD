"""Allocation-only feedback contract: exact old pixels, features, integrity and failures."""
import errno
import hashlib
import io
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from cad_recovery import cad_editor_learning_v1 as learning
from cad_recovery.raster_bitspool_v1 import PackedInk, InkSpoolResourceError, packed_png_ink
from cad_recovery.raster_stream_v2 import PNGReader, RasterInputError


def source(tmp_path, gray):
    path = tmp_path / 'source.png'
    Image.fromarray(gray).save(path)
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, lambda: PNGReader(path, expected_sha=checksum)


@pytest.mark.parametrize('width', [1, 7, 8, 9, 17, 257])
def test_real_png_matches_legacy_pixels_order_padding_and_threshold(tmp_path, width):
    gray = np.random.default_rng(width).integers(0, 256, (131, width), dtype=np.uint8)
    path, factory = source(tmp_path, gray)
    threshold = learning.otsu_threshold(np.bincount(gray.ravel(), minlength=256))
    expected = (gray <= threshold).astype(np.uint8)
    with packed_png_ink(factory(), factory, learning.otsu_threshold) as ink:
        assert ink.threshold == threshold
        assert ink.packed_bytes == 131 * ((width + 7) // 8)
        y, x = np.indices(gray.shape)
        assert np.array_equal(ink[y, x], expected)
        rng = np.random.default_rng(59)
        yy = rng.integers(0, 131, (3, 73), dtype=np.uint64)
        xx = rng.integers(0, width, yy.shape, dtype=np.uint64)
        assert np.array_equal(ink[yy, xx], expected[yy, xx])
        assert ink[np.array(130), np.array(width-1)].item() == expected[-1, -1]
        assert ink[np.array([], dtype=int), np.array([], dtype=int)].shape == (0,)
        ink.stream.seek(0)
        assert ink.stream.read() == np.packbits(expected, axis=1, bitorder='little').tobytes()
    assert ink.stream.closed and path.exists()


def test_real_positive_and_empty_feature_vectors_match_gray_spool(tmp_path):
    gray = np.full((150, 257), 255, dtype=np.uint8)
    gray[71:74, 20:236] = 0
    _, factory = source(tmp_path, gray)
    legacy = learning.StripInk(io.BytesIO(gray.tobytes()), gray.shape, 0)
    with packed_png_ink(factory(), factory, learning.otsu_threshold) as ink:
        points = [[22, 72], [234, 72]]
        before = learning.features(points, np.eye(3), legacy)
        assert before is not None and before[14] == 1
        assert learning.features(points, np.eye(3), ink) == before
        assert learning.features([[22, 20], [234, 20]], np.eye(3), ink) is None


@pytest.mark.parametrize('y,x', [([-1], [0]), ([0], [9]), ([2], [0]),
                              ([0.0], [0]), ([False], [0]), ([0, 1], [0])])
def test_invalid_coordinates_are_rejected(y, x):
    ink = PackedInk(io.BytesIO(b'\x00' * 4), (2, 9), 0)
    with pytest.raises(ValueError):
        ink[np.asarray(y), np.asarray(x)]


def test_truncated_spool_is_hard_io_failure():
    ink = PackedInk(io.BytesIO(b'\x00'), (2, 9), 0)
    with pytest.raises(OSError) as caught:
        ink[np.array([1]), np.array([8])]
    assert caught.value.errno == errno.EIO


def test_real_source_change_between_passes_is_integrity_failure(tmp_path):
    path, factory = source(tmp_path, np.zeros((3, 9), dtype=np.uint8))
    first = factory()
    def changed():
        Image.fromarray(np.full((3, 9), 255, dtype=np.uint8)).save(path)
        return factory()
    with pytest.raises(RasterInputError) as caught:
        with packed_png_ink(first, changed, learning.otsu_threshold):
            pytest.fail('Changed source became available')
    assert caught.value.code == 'input_integrity'


def test_source_changed_during_second_pass_never_yields(tmp_path):
    path, factory = source(tmp_path, np.zeros((131, 9), dtype=np.uint8))
    first, second = factory(), factory()
    original = second.iter_gray
    def changed():
        for top, strip in original():
            if top == 0:
                path.write_bytes(b'changed source')
            yield top, strip
    second.iter_gray = changed
    with pytest.raises(RasterInputError) as caught:
        with packed_png_ink(first, lambda: second, learning.otsu_threshold):
            pytest.fail('Source changed during decoding was accepted')
    assert caught.value.code == 'input_integrity'


def test_corrupt_png_is_a_hard_input_failure(tmp_path):
    path, _ = source(tmp_path, np.zeros((131, 9), dtype=np.uint8))
    data = bytearray(path.read_bytes())
    data[-8] ^= 1
    path.write_bytes(data)
    with pytest.raises(RasterInputError) as caught:
        PNGReader(path)
    assert caught.value.code == 'input_png_crc'


@pytest.mark.parametrize('mode', ['meta', 'unfinished', 'wrong_order', 'wrong_dtype', 'overflow'])
def test_invalid_second_pass_never_yields(tmp_path, mode):
    _, factory = source(tmp_path, np.zeros((3, 9), dtype=np.uint8))
    second = factory()
    if mode == 'meta':
        second.meta = dict(second.meta, bytes=999)
    else:
        def malformed():
            if mode == 'unfinished':
                yield 0, np.zeros((3, 9), dtype=np.uint8)
            elif mode == 'wrong_order':
                yield 1, np.zeros((3, 9), dtype=np.uint8)
            elif mode == 'wrong_dtype':
                yield 0, np.zeros((3, 9), dtype=np.float64)
            elif mode == 'overflow':
                yield 0, np.zeros((4, 9), dtype=np.uint8)
        second.iter_gray = malformed
    with pytest.raises(ValueError):
        with packed_png_ink(factory(), lambda: second, learning.otsu_threshold):
            pytest.fail('Unauthenticated source became available')


class FailingSpool(io.BytesIO):
    def __init__(self, number, phase):
        super().__init__()
        self.number, self.phase = number, phase

    def write(self, data):
        if self.phase == 'write':
            raise OSError(self.number, 'Injected spool error')
        if self.phase == 'short':
            return super().write(data[:-1])
        return super().write(data)

    def flush(self):
        if self.phase == 'flush':
            raise OSError(self.number, 'Injected spool error')
        return super().flush()


@pytest.mark.parametrize('number', [errno.ENOSPC, errno.EFBIG, getattr(errno, 'EDQUOT', 122), errno.EIO])
@pytest.mark.parametrize('phase', ['open', 'write', 'flush'])
def test_resource_limits_are_distinguished_from_other_io(tmp_path, number, phase):
    _, factory = source(tmp_path, np.zeros((3, 9), dtype=np.uint8))
    stream = FailingSpool(number, phase)
    def spool():
        if phase == 'open':
            raise OSError(number, 'Injected open error')
        return stream
    expected = OSError if number == errno.EIO else InkSpoolResourceError
    with pytest.raises(expected) as caught:
        with packed_png_ink(factory(), factory, learning.otsu_threshold, spool_factory=spool):
            pytest.fail('Spool error was swallowed')
    assert caught.value.errno == number
    assert isinstance(caught.value, InkSpoolResourceError) == (number != errno.EIO)
    assert phase == 'open' or stream.closed


def test_short_write_and_primary_consumer_failure_survive_cleanup(tmp_path):
    _, factory = source(tmp_path, np.zeros((3, 9), dtype=np.uint8))
    with pytest.raises(OSError) as caught:
        with packed_png_ink(factory(), factory, learning.otsu_threshold,
                            spool_factory=lambda: FailingSpool(0, 'short')):
            pytest.fail('Short write accepted')
    assert caught.value.errno == errno.EIO
    class BadClose(io.BytesIO):
        def close(self):
            super().close()
            raise OSError(errno.ENOSPC, 'Cleanup error')
    with pytest.raises(RuntimeError, match='primary') as caught:
        with packed_png_ink(factory(), factory, learning.otsu_threshold, spool_factory=BadClose):
            raise RuntimeError('primary')
    assert caught.value.__notes__ == ['Feedback ink cleanup also failed: OSError']


def test_page_ink_resource_status_and_small_path_are_preserved(tmp_path, monkeypatch):
    gray = np.full((2, 9), 255, dtype=np.uint8)
    path, factory = source(tmp_path, gray)
    ref = dict(path=path.name, size_bytes=path.stat().st_size,
               sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    files = SimpleNamespace(path=lambda _: path)
    with learning.page_ink(files, ref, (9, 2)) as ink:
        assert isinstance(ink, np.ndarray) and not ink.any()
    monkeypatch.setattr(learning, 'PNGReader', lambda *args, **kwargs:
                        SimpleNamespace(meta=dict(size_px=[5000, 5000], bytes=ref['size_bytes'])))
    monkeypatch.setattr(learning, 'packed_png_ink', lambda *args, **kwargs:
                        (_ for _ in ()).throw(InkSpoolResourceError(errno.ENOSPC, 'full')))
    # Isolate exception translation; actual large pixels have a separate admission.
    with pytest.raises(learning.RasterUnavailable):
        with learning.page_ink(files, ref, [5000, 5000]):
            pytest.fail('Resource exhaustion accepted')
