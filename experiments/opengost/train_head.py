"""Fit the final CTC projection of the shipped eslav ONNX recognizer on CPU."""
import argparse
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch

from .font_data import BASE_MODEL, HERE, sha256, verify_dataset


def load_projection(model):
    # The pinned PP-OCRv5 eslav graph ends with MatMul, Add, Identity, Softmax.
    matmul, add, identity, softmax = model.graph.node[-4:]
    if [node.op_type for node in (matmul, add, identity, softmax)] != ["MatMul", "Add", "Identity", "Softmax"]:
        raise ValueError("Unrecognised CTC head")
    tensors = {tensor.name: tensor for tensor in model.graph.initializer}
    return matmul.input[0], tensors[matmul.input[1]], tensors[add.input[1]]


def input_batch(paths):
    images = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in paths]
    widths = [math.ceil(48 * im.shape[1] / im.shape[0]) for im in images]
    batch = np.zeros((len(images), 3, 48, max(320, max(widths))), dtype=np.float32)
    for i, (image, width) in enumerate(zip(images, widths)):
        pixels = cv2.resize(image, (width, 48)).astype(np.float32)
        batch[i, :, :, :width] = (pixels.transpose(2, 0, 1) / 255 - 0.5) * 2
    return batch


def train(data, base, out):
    if sha256(base) != "08705d6721849b1347d26187f15a5e362c431963a2a62bfff4feac578c489aab":
        raise ValueError("Expected the original eslav recognizer")
    data_manifest = verify_dataset(data)
    dictionary = HERE / "ppocrv5_eslav_dict.txt"
    if sha256(dictionary) != data_manifest["dictionary_sha256"]:
        raise ValueError("The training dictionary differs from the dataset dictionary")
    vocab = dictionary.read_text(encoding="utf-8").splitlines()
    model = onnx.load(base)
    metadata = {p.key: p.value for p in model.metadata_props}
    if metadata["character"].splitlines() != vocab:
        raise ValueError("The embedded model alphabet differs from the training dictionary")
    ids = {c: i for i, c in enumerate([*vocab, " "], start=1)}
    features, weights, bias = load_projection(model)
    original_output = model.graph.output.pop()
    model.graph.output.append(helper.make_tensor_value_info(features, TensorProto.FLOAT, [None, None, weights.dims[0]]))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    encoder = ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    model.graph.output.pop()
    model.graph.output.append(original_output)
    w, b = [torch.nn.Parameter(torch.from_numpy(numpy_helper.to_array(t).copy())) for t in (weights, bias)]
    opt = torch.optim.Adam([w, b], lr=0.0003)
    ctc = torch.nn.CTCLoss(blank=0)
    rows = [line.split("\t", 1) for line in (data / "train.txt").read_text(encoding="utf-8").splitlines()]
    if not rows or len(rows) != data_manifest["train_count"]:
        raise ValueError("Training sample count differs from the manifest")
    random.Random(1024).shuffle(rows)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    for start in range(0, len(rows), 16):
        batch = rows[start:start + 16]
        inputs = input_batch([data / path for path, _ in batch])
        encoded, = encoder.run(None, {encoder.get_inputs()[0].name: inputs})
        logits = torch.from_numpy(encoded) @ w + b
        log_probs = logits.log_softmax(2).transpose(0, 1)
        targets = torch.tensor([ids[c] for _, text in batch for c in text])
        loss = ctc(log_probs, targets, [encoded.shape[1]] * len(batch), [len(text) for _, text in batch])
        if not loss.isfinite():
            raise ValueError(f"Non-finite CTC loss at sample {start}")
        opt.zero_grad()
        loss.backward()
        opt.step()
        if start % 512 == 0:
            print(f"{start}/{len(rows)}  CTC {loss.item():.4f}", flush=True)
    for tensor, learned in ((weights, w), (bias, b)):
        tensor.CopyFrom(numpy_helper.from_array(learned.detach().numpy(), tensor.name))
    onnx.checker.check_model(model)
    target = out / "recognizer.onnx"
    onnx.save(model, target)
    provenance = {"base_sha256": sha256(base), "onnx_sha256": sha256(target),
                  "data_manifest_sha256": sha256(data / "manifest.json"),
                  "image_manifest_sha256": sha256(data / "samples.jsonl"), "samples": len(rows),
                  "train_labels_sha256": sha256(data / "train.txt"), "epochs": 1, "batch": 16,
                  "optimizer": "Adam", "lr": 0.0003, "shuffle_seed": 1024, "trainable": [weights.name, bias.name],
                  "torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__}
    (out / "training.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=BASE_MODEL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.data, args.base, args.out)
