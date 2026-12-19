"""Plot gpt2/train.py's CSV log. Run from the repo root:

    python gpt2/plot_training.py /path/to/log.csv
    python gpt2/plot_training.py --csv /path/to/log.csv   # equivalent

Writes <log>_loss.png and <log>_tokens_per_sec.png next to the CSV.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_log(path):
    steps, train_loss, tok_per_sec, mfu = [], [], [], []
    val_steps, val_loss = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            step = int(row["step"])
            steps.append(step)
            train_loss.append(float(row["train_loss"]))
            tok_per_sec.append(float(row["tok_per_sec"]))
            mfu.append(float(row["mfu"]) if row["mfu"] else float("nan"))
            if row["val_loss"]:
                val_steps.append(step)
                val_loss.append(float(row["val_loss"]))
    return steps, train_loss, val_steps, val_loss, tok_per_sec, mfu


def plot_loss(steps, train_loss, val_steps, val_loss, out_path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, train_loss, label="train", linewidth=1.2, alpha=0.8)
    if val_steps:
        ax.plot(val_steps, val_loss, label="val", linewidth=1.8, marker="o", markersize=3)
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("Training loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_throughput(steps, tok_per_sec, mfu, out_path):
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(steps, tok_per_sec, color="tab:blue", linewidth=1.2)
    ax1.set_xlabel("step")
    ax1.set_ylabel("tokens/sec", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(steps, [m * 100 for m in mfu], color="tab:orange", linewidth=1.2, alpha=0.7)
    ax2.set_ylabel("MFU (%)", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    fig.suptitle("Throughput and MFU")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv_path", nargs="?", help="path to log.csv")
    p.add_argument("--csv", dest="csv_path_flag", help="same as the positional csv_path")
    args = p.parse_args()

    csv_path_str = args.csv_path_flag or args.csv_path
    if csv_path_str is None:
        p.error("the following arguments are required: csv_path (or --csv)")
    csv_path = Path(csv_path_str)
    steps, train_loss, val_steps, val_loss, tok_per_sec, mfu = read_log(csv_path)

    loss_png = csv_path.with_name(csv_path.stem + "_loss.png")
    tput_png = csv_path.with_name(csv_path.stem + "_tokens_per_sec.png")
    plot_loss(steps, train_loss, val_steps, val_loss, loss_png)
    plot_throughput(steps, tok_per_sec, mfu, tput_png)
    print(f"wrote {loss_png} and {tput_png}")


if __name__ == "__main__":
    main()
