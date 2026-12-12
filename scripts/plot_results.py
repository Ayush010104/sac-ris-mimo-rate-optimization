"""Plot training results saved by `scripts/train.py`, optionally against a
reference rate trace (e.g. a baseline formulation's CSV output).

Usage:
    python scripts/plot_results.py --results artifacts/training_data.pkl
    python scripts/plot_results.py --results artifacts/training_data.pkl --reference-csv baseline_rate.csv
"""

import argparse
import pickle

import matplotlib.pyplot as plt
import numpy as np


def plot_learning_curve(scores, window=100):
    running_avg = np.array(
        [np.mean(scores[max(0, i - window) : i + 1]) for i in range(len(scores))]
    )
    plt.plot(running_avg)
    plt.title(f"Running average of previous {window} scores")
    plt.xlabel("Step")
    plt.ylabel("Score")


def plot_rate_comparison(rate_in_code, rate_reference=None, window=50):
    rate_in_code = np.array(rate_in_code)

    if rate_reference is None:
        plt.figure(figsize=(12, 6))
        plt.plot(rate_in_code, label="Proposed Formulation (SAC)", linewidth=2)
        plt.xlabel("Timesteps")
        plt.ylabel("Achievable Rate (bps/Hz)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        return

    rate_reference = np.array(rate_reference)
    min_len = min(len(rate_reference), len(rate_in_code))
    rate_reference = rate_reference[:min_len]
    rate_in_code = rate_in_code[:min_len]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    ax1.plot(rate_reference, label="Reference (raw)", alpha=0.7, linewidth=1)
    ax1.plot(rate_in_code, label="Proposed Formulation (raw)", alpha=0.7, linewidth=1, linestyle="--")
    ax1.set_ylabel("Rate (bps/Hz)")
    ax1.set_title("Raw Rate Comparison")
    ax1.legend()
    ax1.grid(True)

    ma_reference = np.convolve(rate_reference, np.ones(window) / window, mode="valid")
    ma_code = np.convolve(rate_in_code, np.ones(window) / window, mode="valid")
    ax2.plot(ma_reference, label=f"Reference ({window}-step MA)", linewidth=2)
    ax2.plot(ma_code, label=f"Proposed Formulation ({window}-step MA)", linewidth=2, linestyle="--")
    ax2.set_xlabel("Timestep")
    ax2.set_ylabel("Rate (bps/Hz)")
    ax2.set_title("Moving Average Comparison")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot SAC training results.")
    parser.add_argument("--results", default="artifacts/training_data.pkl")
    parser.add_argument("--reference-csv", default=None, help="optional baseline rate trace to compare against")
    args = parser.parse_args()

    with open(args.results, "rb") as f:
        data = pickle.load(f)

    rate_reference = None
    if args.reference_csv:
        rate_reference = np.loadtxt(args.reference_csv, delimiter=",")[1:]

    plot_rate_comparison(data["rate"], rate_reference)


if __name__ == "__main__":
    main()
