import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = {"head": "Head-only", "full": "Full fine-tuning", "lora": "LoRA"}
COLORS = {"head": "#8e9aa4", "full": "#3e73a8", "lora": "#32916d"}
ORDER = ["head", "full", "lora"]


def read_results(root):
    rows = []
    for p in sorted(root.glob("*/summary.json")):
        row = json.loads(p.read_text(encoding="utf-8"))
        row["path"] = str(p.parent)
        rows.append(row)
    if not rows:
        raise SystemExit(f"No completed runs found in {root}.")
    return rows


def write_table(path, rows):
    if not rows:
        return
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def method_rows(rows, n):
    return [r for m in ORDER for r in rows if r["method"] == m and r["train_size"] == n
            and (m != "lora" or r["rank"] == 8)]


def pct(r):
    return 100 * r["test_accuracy"]


def main_comparison(rows, out):
    if not rows:
        return
    labels = [NAMES[r["method"]] for r in rows]
    colors = [COLORS[r["method"]] for r in rows]
    fields = [("Test accuracy (%)", [pct(r) for r in rows], ".2f"),
              ("Trainable parameters", [r["trainable_parameters"] for r in rows], ",.0f"),
              ("Training time (min)", [r["training_seconds"]/60 for r in rows], ".2f")]
    if all(r["peak_gpu_mib"] is not None for r in rows):
        fields.append(("Peak allocated GPU memory (MiB)", [r["peak_gpu_mib"] for r in rows], ".1f"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (title, values, fmt) in zip(axes.flat, fields):
        bars = ax.bar(labels, values, color=colors, width=.65)
        ax.set_title(title)
        ax.bar_label(bars, labels=[format(v, fmt) for v in values], padding=4, fontsize=9)
        ax.set_ylim(0, max(values) * 1.20 if max(values) > 0 else 1)
        ax.tick_params(axis="x", labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(fields):]:
        ax.axis("off")
    fig.suptitle(f'Fine-tuning comparison — {rows[0]["train_size"]:,} training images')
    save(fig, out / "main_comparison.png")


def curves(rows, out):
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for r in rows:
        with (Path(r["path"]) / "history.csv").open(encoding="utf-8") as f:
            h = list(csv.DictReader(f))
        epochs = [int(x["epoch"]) for x in h]
        label = NAMES[r["method"]]
        c = COLORS[r["method"]]
        axes[0].plot(epochs, [float(x["train_loss"]) for x in h], color=c, marker="o", label=label)
        axes[1].plot(epochs, [100 * float(x["val_accuracy"]) for x in h], color=c, marker="o", label=label)
    for ax, ylabel in zip(axes, ["Training loss", "Validation accuracy (%)"]):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.25)
        ax.legend()
    save(fig, out / "learning_curves.png")


def rank_comparison(rows, out):
    group = sorted([r for r in rows if r["method"] == "lora" and r["train_size"] == 5000], key=lambda r: r["rank"])
    if len(group) < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    xs = [r["rank"] for r in group]
    axes[0].plot(xs, [pct(r) for r in group], marker="o", color=COLORS["lora"])
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].plot(xs, [r["trainable_parameters"] for r in group], marker="o", color=COLORS["lora"])
    axes[1].set_ylabel("Trainable parameters")
    for ax in axes:
        ax.set_xlabel("LoRA rank")
        ax.set_xticks(xs)
        ax.grid(alpha=.25)
    save(fig, out / "rank_comparison.png")


def data_comparison(rows, out):
    fig, ax = plt.subplots(figsize=(7, 5))
    count = 0
    for m in ORDER:
        group = sorted([r for r in rows if r["method"] == m and (m != "lora" or r["rank"] == 8)], key=lambda r: r["train_size"])
        if len(group) >= 2:
            ax.plot([r["train_size"] for r in group], [pct(r) for r in group],
                    marker="o", label=NAMES[m], color=COLORS[m])
            count += 1
    if count:
        ax.set_xlabel("Number of training images")
        ax.set_ylabel("Test accuracy (%)")
        ax.set_xticks(sorted(set(r["train_size"] for r in rows)))
        ax.grid(alpha=.25)
        ax.legend()
        save(fig, out / "data_size_comparison.png")
    else:
        plt.close(fig)


def repeats(rows, out):
    grouped = {}
    for r in rows:
        k = (r["method"], r["rank"], r["train_size"])
        grouped.setdefault(k, []).append(r)
    table = []
    for (method, rank, n), group in grouped.items():
        vals = [pct(r) for r in group]
        if len(vals) < 2:
            continue
        table.append({"method": method, "rank": rank, "train_size": n,
                      "seeds": ",".join(str(r["seed"]) for r in group),
                      "mean_test_accuracy_percent": np.mean(vals),
                      "sample_std_accuracy_percent": np.std(vals, ddof=1)})
    write_table(out / "seed_repeat_summary.csv", table)


def prediction_map(row):
    with (Path(row["path"]) / "test_predictions.csv").open(encoding="utf-8") as f:
        return {int(x["test_index"]): (int(x["true_label"]), int(x["predicted_label"])) for x in csv.DictReader(f)}


def pairwise_errors(rows, out):
    full = next((r for r in rows if r["method"] == "full"), None)
    lora = next((r for r in rows if r["method"] == "lora"), None)
    if not full or not lora:
        return
    a, b = prediction_map(full), prediction_map(lora)
    if set(a) != set(b):
        raise ValueError("Test indices do not match.")
    table = []
    counts = {"both_correct": 0, "full_only_correct": 0, "lora_only_correct": 0, "both_wrong": 0}
    for idx in a:
        y, f = a[idx]
        y2, l = b[idx]
        assert y == y2
        category = "both_correct" if f == y and l == y else "full_only_correct" if f == y else "lora_only_correct" if l == y else "both_wrong"
        counts[category] += 1
        table.append({"test_index": idx, "true_label": y, "full_prediction": f, "lora_prediction": l, "category": category})
    write_table(out / "pairwise_predictions.csv", table)
    (out / "pairwise_accuracy_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    root = Path(args.results)
    rows = read_results(root)
    keys = ("model", "epochs", "image_size", "batch_size", "lr", "weight_decay", "split_seed", "val_size", "test_size", "device", "gpu")
    configs = {tuple(r[k] for k in keys) for r in rows}
    if len(configs) != 1:
        raise SystemExit("Inconsistent experiment settings detected. Keep each configuration in a separate results folder.")
    out = root / "analysis"
    out.mkdir(exist_ok=True)
    write_table(out / "summary.csv", [{k: v for k, v in r.items() if k != "path"} for r in rows])
    primary = [r for r in rows if r["seed"] == args.seed]
    if not primary:
        raise SystemExit(f"No completed runs for seed {args.seed}.")
    max_n = max(r["train_size"] for r in primary)
    main_rows = method_rows(primary, max_n)
    main_comparison(main_rows, out)
    curves(main_rows, out)
    rank_comparison(primary, out)
    data_comparison(primary, out)
    repeats(rows, out)
    pairwise_errors(main_rows, out)
    print(f"Analysis saved to {out}")


if __name__ == "__main__":
    main()
