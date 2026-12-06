"""Render licensed drawing fonts as PaddleOCR recognition training pairs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from importlib.metadata import version

from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FONTS = HERE / "fonts"
BASE_MODEL = ROOT / "artifacts/models/ppocr-v5/eslav_PP-OCRv5_rec_mobile.onnx"
WORDS = ("Втулка", "Шайба", "Крышка", "Корпус", "Вал", "Гайка", "Болт", "Фланец",
         "Разраб.", "Проверил", "Масштаб", "Лист", "Листов", "Подпись", "Материал")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_fonts():
    entries = json.loads((FONTS / "manifest.json").read_text(encoding="utf-8"))["fonts"]
    for entry in entries:
        path = FONTS / entry["file"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Font checksum mismatch: {path}")
        with TTFont(path) as font:
            entry["characters"] = set(map(chr, font.getBestCmap()))
        entry["path"] = path
    return entries


def label_key(text):
    return "".join(text.split())


def held_out_labels():
    cases = HERE / "cases.json"
    worksheet = HERE / "qa_review.csv"
    labels = {label_key(x["expected"]) for x in json.loads(cases.read_text(encoding="utf-8"))}
    with worksheet.open(encoding="utf-8-sig", newline="") as stream:
        labels.update(label_key(row["ground_truth"]) for row in csv.DictReader(stream))
    return labels, {str(p.relative_to(ROOT)): sha256(p) for p in (cases, worksheet)}


def render(text, font_path, size=48, slant=15, stretch=1):
    font = ImageFont.truetype(str(font_path), size)
    box = font.getbbox(text)
    image = Image.new("L", (box[2] - box[0] + 8, box[3] - box[1] + 8), 255)
    ImageDraw.Draw(image).text((4 - box[0], 4 - box[1]), text, font=font, fill=0)
    shear = math.tan(math.radians(slant))
    shift = math.ceil(abs(shear) * image.height)
    image = image.transform((image.width + shift, image.height), Image.Transform.AFFINE,
                            (1, shear, -shift if shear >= 0 else 0, 0, 1, 0),
                            resample=Image.Resampling.BICUBIC, fillcolor=255)
    return image.resize((max(1, round(image.width * stretch)), image.height), Image.Resampling.LANCZOS)


def augment(image, rng):
    image = image.rotate(rng.uniform(-2, 2), resample=Image.Resampling.BICUBIC,
                         expand=True, fillcolor=255)
    if rng.random() < .5:
        factor = rng.uniform(.5, .9)
        small = image.resize((max(1, round(image.width * factor)), max(1, round(image.height * factor))))
        image = small.resize(image.size, Image.Resampling.BILINEAR)
    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0, .6)))
    pixels = np.asarray(image, dtype=np.float32)
    noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(0, 5), pixels.shape)
    return Image.fromarray(np.uint8(np.clip(pixels + noise - rng.uniform(0, 10), 0, 255)))


def random_label(rng):
    value = str(rng.randint(1, 999))
    if rng.random() < .35:
        value += "," + str(rng.randint(1, 9))
    kind = rng.randrange(6)
    if kind == 0:
        return rng.choice(("", "Ø", "R", "M", "⌀")) + value
    if kind == 1:
        return value + rng.choice(("h14", "H7", "±0,1", "+0,05", "*", "°"))
    if kind == 2:
        return f"{rng.randint(2, 12)} отв. Ø{value}"
    if kind == 3:
        return f"ГОСТ {rng.randint(100, 9999)}-{rng.randint(60, 99)}"
    if kind == 4:
        return rng.choice(WORDS) + " " + value
    return rng.choice(("Ст", "Ra", "Лист №", "Масса ")) + value


def prepare(output, train_count=5000, val_count=500, seed=20261204):
    if train_count < 1 or val_count < 1:
        raise ValueError("Training and validation counts must be positive")
    fonts = load_fonts()
    held_out, references = held_out_labels()
    alphabet_path = HERE / "ppocrv5_eslav_dict.txt"
    alphabet = set(alphabet_path.read_text(encoding="utf-8").splitlines()) | {" "}
    rng = random.Random(seed)
    used = set(held_out)
    records = []
    output.mkdir(parents=True, exist_ok=False)
    for split, count in (("train", train_count), ("val", val_count)):
        (output / split).mkdir()
        labels = []
        for index in range(count):
            for _ in range(10000):
                text = random_label(rng)
                if label_key(text) not in used and len(text) <= 25 and set(text) <= alphabet:
                    break
            else:
                raise ValueError("Could not generate enough distinct labels")
            used.add(label_key(text))
            eligible = [f for f in fonts if set(text) <= f["characters"]]
            if not eligible:
                raise ValueError(f"No font covers all characters in {text!r}")
            chosen = rng.choice(eligible)
            slant = rng.choice((0, 10, 15, 15))
            image = render(text, chosen["path"], rng.randint(28, 54), slant, rng.uniform(.8, 1.1))
            image = augment(image, rng)
            relative = f"{split}/{index:06d}.png"
            image.save(output / relative)
            labels.append(f"{relative}\t{text}\n")
            records.append({"image": relative, "text": text, "font": chosen["file"], "slant_deg": slant,
                            "sha256": sha256(output / relative), "bytes": (output / relative).stat().st_size})
        (output / f"{split}.txt").write_text("".join(labels), encoding="utf-8", newline="\n")
    (output / "samples.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8", newline="\n")
    manifest = {"seed": seed, "train_count": train_count, "val_count": val_count,
                "scope": "synthetic recognition crops; not independent real-scan evaluation",
                "split": "distinct labels, including whitespace-equivalent labels; real QA labels excluded",
                "excluded_real_reference_files": references,
                "dictionary_sha256": sha256(alphabet_path),
                "fonts": [{k: v for k, v in f.items() if k not in {"path", "characters"}} for f in fonts]}
    manifest.update({"schema": "opengost-inputs/2", "generator_sha256": sha256(Path(__file__)),
                     "packages": {p: version(p) for p in ("Pillow", "numpy", "fonttools", "opencv-python")},
                     "samples_sha256": sha256(output / "samples.jsonl"),
                     "labels_sha256": {s: sha256(output / f"{s}.txt") for s in ("train", "val")}})
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def verify_dataset(data):
    """Reject modified, missing or unbound training inputs before creating a session."""
    data = Path(data)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "opengost-inputs/2":
        raise ValueError("Dataset lacks a verified image manifest; regenerate inputs, do not claim historical pixels")
    if sha256(data / "samples.jsonl") != manifest["samples_sha256"]:
        raise ValueError("Sample manifest checksum mismatch")
    records = [json.loads(r) for r in (data / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    indexed = {r["image"]: r for r in records}
    if len(indexed) != len(records):
        raise ValueError("Duplicate sample paths")
    listed = set()
    for split in ("train", "val"):
        if sha256(data / f"{split}.txt") != manifest["labels_sha256"][split]:
            raise ValueError("Label checksum mismatch")
        rows = [r.split("\t", 1) for r in (data / f"{split}.txt").read_text(encoding="utf-8").splitlines()]
        if len(rows) != manifest[f"{split}_count"]:
            raise ValueError("Sample count mismatch")
        for relative, label in rows:
            path = data / relative
            if not path.resolve().is_relative_to(data.resolve()) or not relative.startswith(split + "/"):
                raise ValueError("Unsafe sample path")
            record = indexed[relative]
            if relative in listed or record["text"] != label or path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
                raise ValueError("Image or label differs from manifest")
            listed.add(relative)
    if listed != set(indexed):
        raise ValueError("Unbound image records")
    return manifest


def comparison(output):
    """Side-by-side raster comparison; no inference that the original font is known."""
    fonts = load_fonts()
    cases_path = HERE / "cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    columns = [("Actual scan", None, 0)]
    for font in fonts:
        columns.extend((f"{font['file']} / {angle} deg", font, angle) for angle in (0, 15))
    width, height = 700, 160
    sheet = Image.new("RGB", (width * len(columns), height * (len(cases) + 1)), "white")
    draw = ImageDraw.Draw(sheet)
    for col, (title, _, _) in enumerate(columns):
        draw.text((col * width + 10, 15), title, fill="black")
    coverage = []
    for row, case in enumerate(cases, 1):
        original = Image.open(cases_path.parent / case["image"]).convert("L")
        if original.height > original.width:
            original = original.transpose(Image.Transpose.ROTATE_270)
        for col, (_, font, angle) in enumerate(columns):
            text = case["expected"]
            missing = sorted(set(text) - font["characters"]) if font else []
            if missing:
                draw.text((col * width + 10, row * height + 40), "Missing glyphs: " + repr(missing), fill="red")
                coverage.append({"case": case["id"], "font": font["file"], "missing": missing})
                continue
            image = original if font is None else render(text, font["path"], 64, angle)
            image = ImageOps.contain(image, (width - 20, height - 45))
            sheet.paste(image, (col * width + 10, row * height + 30))
            draw.text((col * width + 10, row * height + 8), case["id"], fill="black")
    sheet.save(output)
    return coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=5000)
    parser.add_argument("--val-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    result = prepare(args.out, args.train_count, args.val_count, args.seed)
    result["preview_missing_glyphs"] = comparison(args.out / "font-comparison.png")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
