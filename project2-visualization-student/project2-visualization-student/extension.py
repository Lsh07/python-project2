"""Task 4 extension: visualize saved train/validation accuracy by epoch."""

from pathlib import Path
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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
    ax.annotate(f"Final validation: {valid[-1]:.3f}",
                xy=(epochs[-1], valid[-1]), xytext=(-110, -24),
                textcoords="offset points", arrowprops={"arrowstyle": "->"})
    target = args.out / "training_history.png"
    fig.savefig(target, dpi=180)
    plt.close(fig)
    print(f"SAVED {target}; epochs={len(epochs)}; final train={train[-1]:.3f}; final validation={valid[-1]:.3f}")


if __name__ == "__main__":
    main()
