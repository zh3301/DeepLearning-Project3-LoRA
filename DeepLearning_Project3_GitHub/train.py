import argparse
import csv
import gc
import json
import math
import platform
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

MODEL = "deit_tiny_patch16_224.fb_in1k"
SPLIT_SEED = 2026
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class LoRALinear(nn.Module):
    def __init__(self, original, rank):
        super().__init__()
        self.base = original
        self.base.requires_grad_(False)
        self.A = nn.Linear(original.in_features, rank, bias=False)
        self.B = nn.Linear(rank, original.out_features, bias=False)
        self.rank = rank
        self.alpha = float(rank)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + (self.alpha / self.rank) * self.B(self.A(x))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_indices(labels, n, rng, excluded=None):
    labels = np.asarray(labels)
    excluded = set() if excluded is None else set(excluded)
    if n % len(CLASSES):
        raise ValueError("Subset size must be divisible by 10.")
    chosen = []
    per_class = n // len(CLASSES)
    for c in range(len(CLASSES)):
        ids = np.flatnonzero(labels == c)
        ids = np.array([i for i in ids if int(i) not in excluded], dtype=int)
        if len(ids) < per_class:
            raise ValueError("Not enough images in class.")
        chosen.extend(rng.permutation(ids)[:per_class].tolist())
    return rng.permutation(chosen).tolist()


def get_datasets(args):
    train_t = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.Resize((args.image_size, args.image_size), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])
    eval_t = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])
    train = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=train_t)
    val = datasets.CIFAR10(args.data_dir, train=True, download=False, transform=eval_t)
    test = datasets.CIFAR10(args.data_dir, train=False, download=True, transform=eval_t)
    return train, val, test


def get_splits(train, test, max_train, val_size, test_size):
    val_ids = stratified_indices(train.targets, val_size, np.random.default_rng(SPLIT_SEED))
    train_ids = stratified_indices(train.targets, max_train, np.random.default_rng(SPLIT_SEED + 1), val_ids)
    test_ids = stratified_indices(test.targets, test_size, np.random.default_rng(SPLIT_SEED + 2))
    assert not set(train_ids).intersection(val_ids)
    per_class = {c: [i for i in train_ids if train.targets[i] == c] for c in range(10)}
    return per_class, val_ids, test_ids


def subset_train(per_class, n):
    ids = [i for c in range(10) for i in per_class[c][:n // 10]]
    return np.random.default_rng(SPLIT_SEED + 3).permutation(ids).tolist()


def model_for(method, rank, image_size, seed):
    set_seed(seed)
    model = timm.create_model(MODEL, pretrained=True, num_classes=0, img_size=image_size)
    set_seed(seed)
    model.reset_classifier(len(CLASSES))
    if method in ("head", "lora"):
        model.requires_grad_(False)
        model.head.requires_grad_(True)
    if method == "lora":
        for block in model.blocks:
            old = block.attn.qkv
            if not isinstance(old, nn.Linear):
                raise TypeError("Unexpected attention qkv module: " + str(type(old)))
            block.attn.qkv = LoRALinear(old, rank)
        assert sum(isinstance(m, LoRALinear) for m in model.modules()) == len(model.blocks)
    if method not in ("full", "head", "lora"):
        raise ValueError(method)
    return model


def loader(dataset, indices, args, shuffle, seed):
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(Subset(dataset, indices), batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.workers, pin_memory=args.device == "cuda", generator=gen,
                      persistent_workers=args.workers > 0)


def run_epoch(model, batches, device, optimizer=None, scaler=None, collect=False):
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss()
    loss_sum, correct, seen = 0.0, 0, 0
    preds, labels, confidences = [], [], []
    with torch.set_grad_enabled(training):
        for x, y in batches:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
                loss = loss_fn(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss encountered.")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            prediction = logits.argmax(dim=1)
            loss_sum += loss.detach().item() * y.numel()
            correct += (prediction == y).sum().item()
            seen += y.numel()
            if collect:
                conf = logits.detach().float().softmax(dim=1).max(dim=1).values
                preds.extend(prediction.detach().cpu().tolist())
                labels.extend(y.detach().cpu().tolist())
                confidences.extend(conf.cpu().tolist())
    return {"loss": loss_sum / seen, "accuracy": correct / seen,
            "preds": preds, "labels": labels, "confidences": confidences}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_failures(path, test, test_ids, outcome):
    errors = [i for i, (y, p) in enumerate(zip(outcome["labels"], outcome["preds"])) if y != p]
    errors.sort(key=lambda i: outcome["confidences"][i], reverse=True)
    if not errors:
        return
    selected = errors[:12]
    fig, axes = plt.subplots(3, 4, figsize=(11, 8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, idx in zip(axes.flat, selected):
        ax.imshow(test.data[test_ids[idx]])
        ax.set_title(f'True: {CLASSES[outcome["labels"][idx]]}\nPred: {CLASSES[outcome["preds"][idx]]} ({outcome["confidences"][idx]:.0%})', fontsize=9)
    fig.suptitle("Highest-confidence misclassifications")
    fig.tight_layout()
    fig.savefig(path / "failure_cases.png", dpi=160)
    plt.close(fig)


def save_confusion(path, outcome):
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (outcome["labels"], outcome["preds"]), 1)
    np.savetxt(path / "confusion_matrix.csv", cm, delimiter=",", fmt="%d",
               header=",".join(CLASSES), comments="")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(path / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_experiment(args, spec, datasets_, splits):
    method, rank, train_size, seed = spec
    train, val, test = datasets_
    per_class, val_ids, test_ids = splits
    train_ids = subset_train(per_class, train_size)
    tag = f"{method}_r{rank}_n{train_size}_seed{seed}_e{args.epochs}_im{args.image_size}_b{args.batch_size}"
    path = Path(args.out) / tag
    path.mkdir(parents=True, exist_ok=True)
    summary_path = path / "summary.json"
    if summary_path.exists() and not args.overwrite:
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        expected = {"lr": args.lr, "weight_decay": args.weight_decay, "val_size": len(val_ids),
                    "test_size": len(test_ids), "device": args.device, "model": MODEL}
        if any(existing.get(k) != v for k, v in expected.items()):
            raise RuntimeError(f"Settings differ for existing result {tag}. Use --overwrite or a new --out.")
        print(f"Skipping completed run: {tag}", flush=True)
        return
    print(f"\n=== {tag} ===", flush=True)
    device = torch.device(args.device)
    model = model_for(method, rank, args.image_size, seed).to(device)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    train_batches = loader(train, train_ids, args, True, seed)
    val_batches = loader(val, val_ids, args, False, seed)
    test_batches = loader(test, test_ids, args, False, seed)
    set_seed(seed)
    best_val = -1.0
    best_state = None
    best_epoch = 0
    history = []
    total_train_seconds = 0.0
    peak_training_mib = 0.0
    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        synchronize(device)
        start = time.perf_counter()
        tr = run_epoch(model, train_batches, device, optimizer, scaler)
        synchronize(device)
        elapsed = time.perf_counter() - start
        total_train_seconds += elapsed
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
        if peak is not None:
            peak_training_mib = max(peak_training_mib, peak)
        va = run_epoch(model, val_batches, device)
        if va["accuracy"] > best_val:
            best_val = va["accuracy"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({"epoch": epoch, "train_loss": tr["loss"], "train_accuracy": tr["accuracy"],
                        "val_loss": va["loss"], "val_accuracy": va["accuracy"],
                        "training_seconds": elapsed, "peak_gpu_mib": peak})
        write_csv(path / "history.csv", history)
        print(f"Epoch {epoch}/{args.epochs} | train {tr['accuracy']:.2%} | val {va['accuracy']:.2%} | loss {tr['loss']:.4f} | {elapsed:.1f}s", flush=True)
    model.load_state_dict(best_state)
    te = run_epoch(model, test_batches, device, collect=True)
    preds_rows = [{"test_index": idx, "true_label": y, "predicted_label": p,
                   "confidence": conf} for idx, y, p, conf in zip(test_ids, te["labels"], te["preds"], te["confidences"])]
    write_csv(path / "test_predictions.csv", preds_rows)
    save_failures(path, test, test_ids, te)
    save_confusion(path, te)
    (path / "split_indices.json").write_text(json.dumps({"train": train_ids, "val": val_ids, "test": test_ids}), encoding="utf-8")
    summary = {"run": tag, "method": method, "rank": rank, "train_size": train_size,
               "val_size": len(val_ids), "test_size": len(test_ids), "seed": seed, "split_seed": SPLIT_SEED,
               "model": MODEL, "epochs": args.epochs, "image_size": args.image_size,
               "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
               "total_parameters": total, "trainable_parameters": trainable, "trainable_percent": 100 * trainable / total,
               "best_epoch": best_epoch, "best_val_accuracy": best_val, "test_accuracy": te["accuracy"],
               "test_loss": te["loss"], "training_seconds": total_train_seconds,
               "peak_gpu_mib": peak_training_mib if device.type == "cuda" else None,
               "device": args.device, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "torch_version": str(torch.__version__), "torchvision_version": torchvision.__version__,
               "timm_version": timm.__version__, "python_version": platform.python_version(),
               "platform": platform.platform(), "amp": device.type == "cuda"}
    temp_summary = path / "summary.tmp"
    temp_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temp_summary.replace(summary_path)
    print(f"Test accuracy: {te['accuracy']:.2%} | total training: {total_train_seconds:.1f}s", flush=True)
    if device.type == "cuda":
        print(f"Peak allocated GPU memory: {peak_training_mib:.1f} MiB", flush=True)
    del model, optimizer, scaler, best_state, train_batches, val_batches, test_batches
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def experiment_specs(profile, seed):
    main = [("head", 0, 5000, seed), ("full", 0, 5000, seed), ("lora", 8, 5000, seed)]
    rank = [("lora", 2, 5000, seed), ("lora", 16, 5000, seed)]
    data = [("head", 0, 1000, seed), ("full", 0, 1000, seed), ("lora", 8, 1000, seed)]
    if profile == "smoke":
        return [("head", 0, 100, seed), ("full", 0, 100, seed), ("lora", 8, 100, seed)]
    if profile in ("main", "repeat"):
        return main
    if profile == "rank":
        return rank
    if profile == "data":
        return data
    return main + rank + data


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=["smoke", "main", "rank", "data", "repeat", "all"], default="smoke")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out")
    p.add_argument("--seed", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.seed is None:
        a.seed = 43 if a.profile == "repeat" else 42
    if a.epochs is None:
        a.epochs = 1 if a.profile == "smoke" else 5
    if a.out is None:
        a.out = "results_smoke" if a.profile == "smoke" else "results"
    if a.epochs <= 0 or a.batch_size <= 0 or a.image_size <= 0 or a.image_size % 16 or a.workers < 0 or a.lr <= 0:
        p.error("Check epochs, batch size, learning rate, workers and image size (multiple of 16).")
    return a


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the PyTorch CUDA installation before running.")
    if args.device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
        torch.backends.cudnn.benchmark = False
    print("PyTorch:", torch.__version__, "| timm:", timm.__version__, flush=True)
    set_seed(args.seed)
    sets = get_datasets(args)
    specs = experiment_specs(args.profile, args.seed)
    sizes = (100, 100) if args.profile == "smoke" else (1000, 2000)
    splits = get_splits(sets[0], sets[2], max(s[2] for s in specs) if args.profile == "smoke" else 5000, *sizes)
    for spec in specs:
        run_experiment(args, spec, sets, splits)
    print("\nFinished. Results saved to", args.out, flush=True)


if __name__ == "__main__":
    main()
