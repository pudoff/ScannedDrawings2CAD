"""Run tiled drawing OCR with the OpenGOST recognizer in the project runtime."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path

from cad_recovery.ocr import recognize_text
from cad_recovery.ocr_engine import (
    LocalOCREngine, _initialize_rapidocr, _offline_backend_scope, _preflight, _sha256,
)

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parents[1] / "artifacts/models/ppocr-v5"
WEIGHTS = HERE / "rec_opengost.onnx"
WEIGHTS_SHA256 = "6ae9ba0c3ea142b0800657e1d7d2d59149f96b67125bd58d58badb4facd633ef"


class OpenGOSTEngine(LocalOCREngine):
    def __init__(self):
        baseline, paths, evidence = _preflight(MODEL_DIR)
        for package in ("rapidocr", "onnxruntime"):
            if version(package) != baseline[f"{package}_version"]:
                raise RuntimeError(f"Install the project runtime version of {package}")
        if _sha256(WEIGHTS) != WEIGHTS_SHA256:
            raise ValueError("OpenGOST recognizer SHA-256 mismatch")
        paths["rec"] = WEIGHTS
        models = [entry if entry["role"] != "rec" else {
            "role": "rec", "filename": WEIGHTS.name, "sha256": WEIGHTS_SHA256,
            "bytes": WEIGHTS.stat().st_size,
        } for entry in evidence]
        threads = min(4, os.cpu_count() or 1)
        with _offline_backend_scope():
            self._backend = _initialize_rapidocr(paths, threads)
        self._provenance = {
            "engine": "RapidOCR", "engine_version": version("rapidocr"),
            "onnxruntime_version": version("onnxruntime"), "provider": "CPUExecutionProvider",
            "profile": "opengost", "base_model_manifest_id": baseline["id"], "models": models,
            "intra_op_threads": threads, "inter_op_threads": 1, "offline": True,
            "character_dictionary": "embedded_onnx_metadata",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    engine = OpenGOSTEngine()
    args.out.mkdir(parents=True, exist_ok=True)
    report = recognize_text(args.image, args.out, engine=engine)
    print(json.dumps(report["artifacts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
