"""Reproduce the KOMPAS / Haru stream layout without shipping a user drawing."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import zlib

import fitz

from cad_recovery import lossless_pdf_input_v1 as pdf


def drawing():
    data = zlib.compress(b"0 0 m 100 100 l S\n")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1190 842] /Contents 4 0 R >>",
        b"<< /Length 5 0 R /Filter [ /FlateDecode ] >>\nstream\n" + data + b"\nendstream",
        str(len(data)).encode(),
    ]
    result = bytearray(b"%PDF-1.6\n")
    rows = [b"0000000000 65535 f \n"]
    for number, body in enumerate(objects, 1):
        rows.append(f"{len(result):010d} 00000 n \n".encode())
        result.extend(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    start = len(result)
    result.extend(b"xref\n0 6\n" + b"".join(rows))
    result.extend(b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % start)
    return bytes(result)


class PDFInputTests(unittest.TestCase):
    def test_native_candidate_requests_cv_for_vector_pdf_but_legacy_keeps_direct_export(self):
        from cad_recovery import profile_pipeline_v3 as legacy
        from cad_recovery import profile_pipeline_v4 as native
        from cad_recovery import profile_pipeline_v5 as candidate

        class ReachedCV(Exception):
            pass

        def direct_page(source, output, **kwargs):
            output.mkdir()
            return dict(parameters={}, pages=[dict(page_index=0,
                        demo_export=dict(mode='pdf_vector_draft'),
                        preprocessing=dict(artifacts=dict(grayscale='page-001-processed.png')))])

        with (tempfile.TemporaryDirectory() as folder,
              patch.object(legacy, 'resolve_profile', return_value={'sha256': 'x'}),
              patch.object(native, 'resolve_profile', return_value={'sha256': 'y'}),
              patch.object(candidate, 'resolve_profile', return_value={'sha256': 'z'}),
              patch.object(legacy, 'verify_models'),
              patch('cad_recovery.demo_pipeline_v1.run_demo_pipeline', side_effect=direct_page),
              patch('cad_recovery.profile_pipeline_v1.validate_result'),
              patch('cad_recovery.experimental_cv_v1.analyze', side_effect=ReachedCV) as analyze):
            root = Path(folder).resolve()
            source = root / 'vector.PDF'
            source.write_bytes(drawing())
            output = root / 'native'
            with self.assertRaises(ReachedCV):
                candidate.run_profile(source, output, {'profile': candidate.CANDIDATE})
            analyze.assert_called_once_with(output / 'page-001-processed.png',
                                            output / 'private/page-001/experimental')
            analyze.reset_mock()
            report = legacy.run_profile(source, root / 'legacy', {'profile': legacy.EXPERIMENTAL})
            analyze.assert_not_called()
            self.assertEqual(report['pages'][0]['experimental_cv']['branch'], 'direct_vector_pdf')

    def test_indirect_length_and_flate_array_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "А3 Чертеж цифровой.pdf"
            original = drawing()
            source.write_bytes(original)
            target, proof = pdf.normalize(source, Path(folder) / "normalized")
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(proof["page_count"], 1)
            self.assertEqual(len(proof["streams"]), 1)
            self.assertEqual(proof["streams"][0]["verification"], "identical_encoded_bytes")
            with fitz.open(source) as before, fitz.open(target) as after:
                self.assertEqual(before.xref_get_key(4, "Length"), ("xref", "5 0 R"))
                self.assertEqual(before.xref_get_key(4, "Filter")[0], "array")
                self.assertEqual(after.xref_get_key(4, "Length")[0], "int")
                self.assertEqual(pdf.stream(before, 4), pdf.stream(after, 4))
                self.assertEqual(before[0].get_pixmap().digest, after[0].get_pixmap().digest)

    def test_invalid_length_rejected_before_stream_read(self):
        for key, resolved, code in [
            (("xref", "5 0 R"), "-1", "pdf_stream_budget"),
            (("xref", "5 0 R"), str(pdf.POLICY["maximum_stream_bytes"] + 1), "pdf_stream_budget"),
            (("int", str(pdf.POLICY["maximum_stream_bytes"] + 1)), None, "pdf_stream_budget"),
            (("xref", "5 0 R"), "(5)", "pdf_stream_format"),
            (("xref", "5 0 R"), "5 0 R", "pdf_stream_format"),
            (("xref", "6 0 R"), None, "pdf_stream_format"),
            (("null", "null"), None, "pdf_stream_format"),
        ]:
            with self.subTest(key=key, resolved=resolved):
                doc = Mock()
                doc.xref_length.return_value = 6
                doc.xref_get_key.return_value = key
                doc.xref_object.return_value = resolved
                with self.assertRaises(pdf.RasterInputError) as error:
                    pdf.stream(doc, 4)
                self.assertEqual(error.exception.code, code)
                doc.xref_stream_raw.assert_not_called()

    def test_length_mismatch_and_filter_chains_are_not_accepted_as_flate(self):
        doc = Mock()
        doc.xref_get_key.side_effect = [("int", "4"), ("int", "3"),
                                        ("array", "[/ASCII85Decode/FlateDecode]")]
        doc.xref_stream_raw.return_value = b"abc"
        with self.assertRaisesRegex(pdf.RasterInputError, "length differs"):
            pdf.stream(doc, 4)
        raw, filters = pdf.stream(doc, 4)
        with self.assertRaisesRegex(pdf.RasterInputError, "filter"):
            pdf.decoded_hash(raw, filters)
