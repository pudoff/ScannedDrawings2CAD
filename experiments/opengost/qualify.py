"""One frozen paired recognition experiment; never trains or selects models by GT."""
import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path
import time

from .font_data import HERE, prepare, sha256, verify_dataset
from .benchmark import evaluate, qa_crops, synthetic_crops, distance


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def revision():
    rows = list(csv.DictReader((HERE / "qa_review.csv").open(encoding="utf-8-sig", newline="")))
    corrected = {23: "Нач. отдела", 126: "Масшт.", 160: "Инв. № дубл."}
    result = []
    for line, row in enumerate(rows, 2):
        gt = row["ground_truth"]
        uncertain = any(s in row["qa_note"].lower() for s in
                        ("не уверен", "неизвестно", "не понятно", "скорее всего", "не поправлено", "не исправлены английские"))
        status = "UNKNOWN" if not gt.strip() or uncertain or line == 159 else "owner_reference"
        expected = corrected.get(line, gt)
        if line in corrected:
            status = "review_corrected"
        result.append({"csv_line": line, "id": row["image"] + ":" + row["text_id"],
                       "original": gt, "expected": expected if status != "UNKNOWN" else None,
                       "candidate": "Инв. № подл." if line == 159 else expected,
                       "status": status, "originally_included": bool(gt.strip()), "note": row["qa_note"]})
    return {"schema": "opengost-qa/2", "source_sha256": sha256(HERE / "qa_review.csv"),
            "policy": "Russian title-block words use Cyrillic; engineering symbols remain literal. "
                      "No global homoglyph substitution. Unknown labels excluded only from revised metrics. "
                      "CSV159 numero mark remains unresolved. Owner references are not new independent verification.",
            "records": result}


def summary(records, key="actual"):
    chars = sum(len(r["expected"]) for r in records)
    errors = sum(distance(r["expected"], r[key]) for r in records)
    return {"cases": len(records), "exact": sum(r["expected"] == r[key] for r in records),
            "characters": chars, "errors": errors, "cer": errors / chars if chars else None}


def compare(a, b, revised=False):
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("Paired record IDs differ")
    pairs = []
    for old, new in zip(a, b):
        if old["expected"] != new["expected"] or old["source_sha256"] != new["source_sha256"]:
            raise ValueError("Paired inputs differ")
        expected = old["revision"]["expected"] if revised else old["expected"]
        if expected is None:
            continue
        pairs.append({**old, "expected": expected, "baseline": old["actual"], "candidate": new["actual"],
                      "candidate_readings": new["readings"]})
    losses = [r for r in pairs if r["baseline"] == r["expected"] != r["candidate"]]
    gains = [r for r in pairs if r["candidate"] == r["expected"] != r["baseline"]]
    return {"baseline": summary(pairs, "baseline"), "candidate": summary(pairs, "candidate"),
            "gains": gains, "losses": losses,
            "policy": "Baseline remains default. Candidate disagreements require review; no cross-model confidence arbitration."}


def run(data_root, out):
    if (version("rapidocr"), version("onnxruntime")) != ("3.9.2", "1.31.0"):
        raise RuntimeError("Use pinned service runtime, do not upgrade")
    out.mkdir(parents=True, exist_ok=False)
    rev = revision()
    write(out / "qa-v2.json", rev)
    base = data_root / "artifacts/models/ppocr-v5/eslav_PP-OCRv5_rec_mobile.onnx"
    candidate = HERE / "rec_opengost.onnx"
    if sha256(base) != "08705d6721849b1347d26187f15a5e362c431963a2a62bfff4feac578c489aab" or sha256(candidate) != "6ae9ba0c3ea142b0800657e1d7d2d59149f96b67125bd58d58badb4facd633ef":
        raise ValueError("Frozen model mismatch")
    sources = sorted({r["id"].split(":")[0] for r in rev["records"]})
    inputs = [{"path": name, "sha256": sha256(data_root / "dataset/clear_sum_dataset/vse_png" / name)} for name in sources]
    plan = {"schema": "opengost-paired-plan/1", "models": [sha256(base), sha256(candidate)],
            "sources": inputs, "qa_sha256": sha256(out / "qa-v2.json"),
            "search": "Fresh PR refs unchanged. Submitted report contains aggregate current-model results and old rejected per-row fit only; no current 159/500 saved predictions found in available OpenGOST evidence.",
            "runtime": {p: version(p) for p in ("rapidocr", "onnxruntime", "Pillow", "numpy", "fonttools", "opencv-python")},
            "resources": {"workers": 1, "ort_threads": 2, "real_rotations": [0,90,180,270], "synthetic_rotations": [0]},
            "criteria": "Report exact/CER/gains/losses on all 159 legacy references and revised known subset. "
                        "No tuning or training. Any critical regression prevents default promotion. "
                        "Synthetic rerender is a new pixel-pinned set, not proof of historical training pixels."}
    write(out / "plan.json", plan)
    started = time.monotonic()
    prepare(out / "synthetic")
    verify_dataset(out / "synthetic")
    rev_index = {r["csv_line"]: r for r in rev["records"]}
    for group in ("qa", "synthetic"):
        for name, model in (("baseline", base), ("candidate", candidate)):
            crops = qa_crops(data_root, rev_index) if group == "qa" else synthetic_crops(out / "synthetic")
            result = evaluate(crops, model, HERE / "ppocrv5_eslav_dict.txt", out / f"{group}-{name}",
                              (0,90,180,270) if group == "qa" else (0,))
            print(group, name, json.dumps(result), flush=True)
        reports = [json.loads((out / f"{group}-{name}/metrics.json").read_text(encoding="utf-8"))["records"]
                   for name in ("baseline", "candidate")]
        write(out / f"{group}-paired.json", compare(*reports))
        if group == "qa":
            write(out / "qa-revised-paired.json", compare(*reports, revised=True))
    write(out / "completion.json", {"seconds": time.monotonic() - started, "training": False,
                                    "historical_training_pixels": "unavailable; not retrospectively certified"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data_root.resolve(), args.out.resolve())
