import argparse
import json
from io import BytesIO
from pathlib import Path

from datasets import ClassLabel, Image as HFImage, load_dataset
from PIL import Image, ImageFile

# Tolak gambar terpotong secara diam-diam agar audit kualitas tetap jelas.
ImageFile.LOAD_TRUNCATED_IMAGES = False

DEFAULT_REPO = "muhammadsalmanalfaridzi/Batik-Indonesia"


def normalize_label(raw_label: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in raw_label.strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "unknown"


def resolve_label(row: dict, label_feature) -> str:
    raw_val = row.get("label")
    if raw_val is not None:
        if isinstance(label_feature, ClassLabel) and isinstance(raw_val, int):
            if 0 <= raw_val < label_feature.num_classes:
                return normalize_label(label_feature.int2str(raw_val))
        return normalize_label(str(raw_val))

    if "style" in row and row["style"] is not None:
        return normalize_label(str(row["style"]))

    return "unknown"


def ingest_hf_batik(out_dir: Path, repo_id: str = DEFAULT_REPO, split: str = "train") -> dict:
    ds = load_dataset(repo_id, split=split)
    label_feature = ds.features.get("label")

    if "image" in ds.features and isinstance(ds.features["image"], HFImage):
        ds = ds.cast_column("image", HFImage(decode=False))

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    skipped = []
    class_counts: dict[str, int] = {}

    for i, row in enumerate(ds):
        raw_img = row.get("image")
        label = resolve_label(row, label_feature)

        if not isinstance(raw_img, dict):
            skipped.append({"index": i, "label": label, "reason": "missing_image_dict"})
            continue

        src_path = raw_img.get("path")
        raw_bytes = raw_img.get("bytes")
        dst = out_dir / label / f"hf_{i:06d}.jpg"

        try:
            if raw_bytes is not None:
                data = BytesIO(raw_bytes)
                with Image.open(data) as im:
                    im.verify()
                data.seek(0)
                with Image.open(data) as im:
                    rgb = im.convert("RGB")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    rgb.save(dst, format="JPEG", quality=95)
            elif src_path:
                p = Path(src_path)
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    rgb.save(dst, format="JPEG", quality=95)
            else:
                skipped.append({"index": i, "label": label, "path": src_path, "reason": "no_path_or_bytes"})
                continue

            saved += 1
            class_counts[label] = class_counts.get(label, 0) + 1
        except Exception as exc:
            skipped.append({
                "index": i,
                "label": label,
                "path": src_path,
                "error": f"{type(exc).__name__}: {exc}",
            })

    quarantine_path = out_dir.parent / "hf_corrupt_files.json"
    quarantine_path.write_text(json.dumps(skipped, indent=2), encoding="utf-8")

    report = {
        "source": repo_id,
        "split": split,
        "images_saved": saved,
        "images_skipped": len(skipped),
        "class_counts": dict(sorted(class_counts.items())),
        "quarantine_log": str(quarantine_path),
        "scope": "single_dataset_only",
    }
    report_path = out_dir.parent / "ingest_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("staging/hf_batik_indonesia"))
    ap.add_argument("--repo-id", type=str, default=DEFAULT_REPO)
    ap.add_argument("--split", type=str, default="train")
    args = ap.parse_args()

    report = ingest_hf_batik(args.out_dir, args.repo_id, args.split)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()