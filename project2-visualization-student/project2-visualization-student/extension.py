"""Task 4 extension: visualize saved train/validation accuracy by epoch."""

from pathlib import Path
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "axes.titlesize": 15,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    source = Path(__file__).parent / "data" / "learning_history.csv"
    with source.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    epochs = [int(float(row["epoch"])) for row in rows]
    train = [float(row["train_accuracy"]) for row in rows]
    valid = [float(row["val_accuracy"]) for row in rows]

    args.out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.4), layout="constrained")
    ax.plot(epochs, train, color="#2878b5", lw=1.8, label="Training accuracy")
    ax.plot(epochs, valid, color="#e07a24", lw=1.8, label="Validation accuracy")
    ax.set(xlabel="Epoch", ylabel="Accuracy", title="Saved training history",
           xlim=(min(epochs), max(epochs)), ylim=(0, 1.02))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    best = max(range(len(valid)), key=valid.__getitem__)
    ax.scatter([epochs[best]], [valid[best]], s=36, color="#e07a24", zorder=5)
    ax.annotate(f"Best validation: {valid[best]:.3f} (epoch {epochs[best]})",
                xy=(epochs[best], valid[best]), xytext=(0, -46),
                textcoords="offset points", ha="center",
                arrowprops={"arrowstyle": "->"})
    ax.annotate(f"Final validation: {valid[-1]:.3f}",
                xy=(epochs[-1], valid[-1]), xytext=(-10, -66), ha="right",
                textcoords="offset points", arrowprops={"arrowstyle": "->"})
    target = args.out / "training_history.png"
    fig.savefig(target, dpi=180)
    plt.close(fig)
    print(f"SAVED {target}; epochs={len(epochs)}; final train={train[-1]:.3f}; final validation={valid[-1]:.3f}")


if __name__ == "__main__":
    main()
