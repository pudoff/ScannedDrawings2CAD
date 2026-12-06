"""Evaluate a local RapidOCR recognizer on fixed crops, without text correction."""
import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from .font_data import BASE_MODEL, HERE, ROOT, sha256


def distance(expected, actual):
    row = list(range(len(actual) + 1))
    for i, a in enumerate(expected, 1):
        new = [i]
        for j, b in enumerate(actual, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (a != b)))
        row = new
    return row[-1]


def real_crops():
    cases = HERE / "cases.json"
    for case in json.loads(cases.read_text(encoding="utf-8")):
        path = cases.parent / case["image"]
        yield {"id": case["id"], "expected": case["expected"], "source_sha256": sha256(path)}, Image.open(path).convert("RGB")


def qa_crops(data_root=ROOT, revision=None):
    worksheet = HERE / "qa_review.csv"
    # Reviewed scans include a 279 MP page. Decode grayscale, one page at a time.
    current, page, source_hash = None, None, None
    with worksheet.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            if not row["ground_truth"].strip():
                continue
            path = data_root / "dataset/clear_sum_dataset/vse_png" / row["image"]
            if path != current:
                page = None
                with path.open("rb") as png:
                    header = png.read(24)
                width = int.from_bytes(header[16:20], "big")
                height = int.from_bytes(header[20:24], "big")
                if header[:8] != b"\x89PNG\r\n\x1a\n" or not 0 < width * height <= 300_000_000:
                    raise ValueError(f"Expected a QA PNG within the pixel limit: {path}")
                # libpng decodes directly to one byte/pixel, including the 279 MP sheets.
                page = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if page is None:
                    raise ValueError(f"Cannot decode QA image: {path}")
                current, source_hash = path, sha256(path)
            box = tuple(round(float(x)) for x in row["bbox_xyxy_px"].split(","))
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= page.shape[1] and 0 <= y1 < y2 <= page.shape[0]):
                raise ValueError(f"Invalid QA region {box} in {path}")
            item = revision[line] if revision else {}
            yield {"id": row["image"] + ":" + row["text_id"], "expected": row["ground_truth"],
                   "csv_line": line, "revision": item,
                   "bbox": box, "source_sha256": source_hash}, Image.fromarray(page[y1:y2, x1:x2]).convert("RGB")


def synthetic_crops(data):
    for line in (data / "val.txt").read_text(encoding="utf-8").splitlines():
        relative, text = line.split("\t", 1)
        path = data / relative
        yield {"id": relative, "expected": text, "source_sha256": sha256(path)}, Image.open(path).convert("RGB")


def evaluate(crops, model, dictionary, output, orientations=(0, 90, 180, 270)):
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
    engine = RapidOCR(params={"Global.use_det": False, "Global.use_cls": False,
                              "Global.text_score": 0, "Global.log_level": "error",
                              "Rec.model_path": str(model.resolve()), "Rec.rec_keys_path": str(dictionary.resolve()),
                              "Rec.lang_type": LangRec.ESLAV, "Rec.ocr_version": OCRVersion.PPOCRV5,
                              "Rec.model_type": ModelType.MOBILE,
                              "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                              "EngineConfig.onnxruntime.inter_op_num_threads": 1})
    output.mkdir(parents=True, exist_ok=False)
    records = []
    started = time.perf_counter()
    for case, image in crops:
        readings = []
        for angle in orientations:
            result = engine(np.asarray(image.rotate(angle, expand=True, fillcolor="white")), use_det=False, use_cls=False)
            readings.append({"angle": angle, "text": result.txts[0] if result.txts else "",
                             "confidence": float(result.scores[0]) if result.scores else 0})
        selected = max(readings, key=lambda x: x["confidence"])
        records.append({**case, "actual": selected["text"], "angle": selected["angle"],
                        "errors": distance(case["expected"], selected["text"]), "readings": readings})
    if not records:
        raise ValueError("No evaluation examples selected")
    chars = sum(len(r["expected"]) for r in records)
    report = {"scope": "recognition-only, supplied text crops; not full-page detection accuracy",
              "selection": "maximum recognition confidence across fixed rotations, never the reference label",
              "model_sha256": sha256(model), "dictionary_sha256": sha256(dictionary),
              "rapidocr_version": version("rapidocr"), "onnxruntime_version": version("onnxruntime"),
              "cases": len(records), "exact": sum(r["actual"] == r["expected"] for r in records),
              "cer": sum(r["errors"] for r in records) / chars,
              "seconds": time.perf_counter() - started, "records": records}
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {k: v for k, v in report.items() if k != "records"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=BASE_MODEL)
    parser.add_argument("--dictionary", type=Path, default=HERE / "ppocrv5_eslav_dict.txt")
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--qa", action="store_true")
    group.add_argument("--synthetic", type=Path)
    args = parser.parse_args()
    crops = qa_crops() if args.qa else synthetic_crops(args.synthetic) if args.synthetic else real_crops()
    rotations = (0,) if args.synthetic else (0, 90, 180, 270)
    print(json.dumps(evaluate(crops, args.model, args.dictionary, args.out, rotations), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
