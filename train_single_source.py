import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import time

from datasets import Image as HFImage, load_dataset
from PIL import Image, UnidentifiedImageError
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


MODEL_ID = "mobilenetv4_conv_medium.e500_r256_in1k"
DATASET_ID = "muhammadsalmanalfaridzi/Batik-Indonesia"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_pil(img: Image.Image) -> str:
    return hashlib.sha256(img.tobytes()).hexdigest()


class PilSplitDataset(Dataset):
    def __init__(self, rows, label_to_idx, transform):
        self.rows = rows
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        img, label = self.rows[idx]
        return self.transform(img), self.label_to_idx[label]


def prepare_splits(
    dataset_id: str,
    seed: int = 42,
    ratios=(0.8, 0.1, 0.1),
    out_dir: Path | None = None,
    show_progress: bool = True,
):
    ds = load_dataset(dataset_id, split="train")
    if "image" in ds.column_names:
        ds = ds.cast_column("image", HFImage(decode=False))

    seen_hashes = set()
    by_label = defaultdict(list)
    skipped = []

    iterator = tqdm(
        enumerate(ds),
        total=len(ds),
        desc="Scanning dataset",
        unit="img",
        disable=not show_progress,
        dynamic_ncols=True,
        mininterval=1.0,
    )

    for idx, row in iterator:
        img_info = row.get("image")
        label = str(row.get("label", "unknown")).strip().lower().replace(" ", "_")

        try:
            if isinstance(img_info, dict):
                if img_info.get("bytes"):
                    img = Image.open(BytesIO(img_info["bytes"]))
                elif img_info.get("path"):
                    img = Image.open(img_info["path"])
                else:
                    skipped.append({"idx": idx, "label": label, "reason": "missing_path_and_bytes"})
                    continue
            elif isinstance(img_info, Image.Image):
                img = img_info
            else:
                skipped.append({"idx": idx, "label": label, "reason": f"unexpected_type:{type(img_info).__name__}"})
                continue

            rgb = img.convert("RGB")
            rgb.load()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            skipped.append({
                "idx": idx,
                "label": label,
                "path": img_info.get("path") if isinstance(img_info, dict) else None,
                "reason": f"{type(exc).__name__}:{exc}",
            })
            continue

        digest = sha256_pil(rgb)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        by_label[label].append(rgb)

        if show_progress and (idx + 1) % 250 == 0:
            iterator.set_postfix(kept=len(seen_hashes), skipped=len(skipped))

    iterator.close()

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "skipped_images.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")

    print(
        f"Loaded classes={len(by_label)} | Kept={len(seen_hashes)} | Skipped corrupt/unreadable={len(skipped)}",
        flush=True,
    )

    labels = sorted(by_label.keys())
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    rng = random.Random(seed)

    splits = {"train": [], "val": [], "test": []}
    for lbl in labels:
        items = list(by_label[lbl])
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])
        for img in items[:n_train]:
            splits["train"].append((img, lbl))
        for img in items[n_train : n_train + n_val]:
            splits["val"].append((img, lbl))
        for img in items[n_train + n_val :]:
            splits["test"].append((img, lbl))

    return splits, labels, label_to_idx


@torch.no_grad()
def evaluate_loader(model, loader, num_classes, device, amp_dtype, show_progress: bool = False):
    model.eval()
    conf = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    iterator = tqdm(
        loader,
        desc="Evaluating",
        leave=False,
        disable=not show_progress,
        dynamic_ncols=True,
        mininterval=1.0,
    )
    for x, y in iterator:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            preds = model(x).argmax(dim=1).cpu()
        for t, p in zip(y, preds):
            conf[t, p] += 1
    iterator.close()

    tp = conf.diag().float()
    support = conf.sum(dim=1).clamp(min=1).float()
    pred_sum = conf.sum(dim=0).clamp(min=1).float()
    precision = tp / pred_sum
    recall = tp / support
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    acc = conf.diag().sum().float() / conf.sum().clamp(min=1).float()
    return {"acc": float(acc), "macro_f1": float(f1.mean())}


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int, pin_memory: bool):
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = False
    return DataLoader(dataset, **kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    ap.add_argument("--no-progress", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    show_progress = not args.no_progress
    args.out_dir.mkdir(parents=True, exist_ok=True)

    splits, labels, label_to_idx = prepare_splits(
        DATASET_ID,
        seed=args.seed,
        out_dir=args.out_dir,
        show_progress=show_progress,
    )
    (args.out_dir / "label_map.json").write_text(json.dumps(label_to_idx, indent=2), encoding="utf-8")

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(256, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomAffine(degrees=30, translate=(0.05, 0.05), scale=(0.85, 1.15)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

    train_loader = make_loader(
        PilSplitDataset(splits["train"], label_to_idx, train_tf),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = make_loader(
        PilSplitDataset(splits["val"], label_to_idx, eval_tf),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = make_loader(
        PilSplitDataset(splits["test"], label_to_idx, eval_tf),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    print(f"Device={device} | num_workers={args.num_workers} | amp={amp_dtype}", flush=True)
    model = timm.create_model(MODEL_ID, pretrained=True, num_classes=len(labels)).to(device)
    print("Model loaded.", flush=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = -1.0
    best_ckpt = args.out_dir / "model.pt"

    epoch_bar = tqdm(
        range(1, args.epochs + 1),
        desc="Training",
        unit="epoch",
        disable=not show_progress,
        dynamic_ncols=True,
        mininterval=1.0,
    )

    for epoch in epoch_bar:
        t0 = time.time()
        model.train()
        running_loss = 0.0

        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            if args.log_every > 0 and (step == 1 or step % args.log_every == 0 or step == len(train_loader)):
                print(
                    f"[ep {epoch}/{args.epochs} step {step}/{len(train_loader)}] loss={loss.item():.4f}",
                    flush=True,
                )

        scheduler.step()
        val_metrics = evaluate_loader(model, val_loader, len(labels), device, amp_dtype, show_progress=False)
        avg_loss = running_loss / max(len(train_loader), 1)
        elapsed = time.time() - t0

        epoch_bar.set_postfix(loss=f"{avg_loss:.4f}", val_f1=f"{val_metrics['macro_f1']:.4f}")
        print(
            f"Epoch {epoch}/{args.epochs} done in {elapsed:.1f}s | loss={avg_loss:.4f} | "
            f"val_acc={val_metrics['acc']:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f}",
            flush=True,
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            torch.save(
                {
                    "model_id": MODEL_ID,
                    "dataset_id": DATASET_ID,
                    "labels": labels,
                    "state_dict": model.state_dict(),
                },
                best_ckpt,
            )

    epoch_bar.close()

    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    test_metrics = evaluate_loader(model, test_loader, len(labels), device, amp_dtype, show_progress=show_progress)
    test_metrics["model_id"] = MODEL_ID
    test_metrics["dataset_id"] = DATASET_ID
    test_metrics["counts"] = {k: len(v) for k, v in splits.items()}
    test_metrics["best_val_macro_f1"] = best_f1

    (args.out_dir / "id_test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    print(json.dumps(test_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()