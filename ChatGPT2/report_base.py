"""Aggregate saved forecasts; never retrain or tune using the test results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def paired_interval(root, dataset, candidate, seeds, metric, draws=2000, block=13):
    """Paired moving-block + seed bootstrap. Negative delta favors candidate.

    Resample origins in blocks because adjacent 13-week forecasts overlap.
    CI is exploratory with only a few independent seasons/seeds.
    """
    base_losses, new_losses = [], []
    for seed in seeds:
        folder = root/dataset/f"seed_{seed}"
        with np.load(folder/"baseline"/"predictions.npz") as b, np.load(folder/candidate/"predictions.npz") as c:
            if not np.array_equal(b["target_dates"], c["target_dates"]):
                raise ValueError("Forecast target dates differ")
            if not np.array_equal(b["truth"], c["truth"]):
                raise ValueError("Forecast truths differ")
            eb = b["prediction"]-b["truth"]
            ec = c["prediction"]-c["truth"]
            base_losses.append((np.abs(eb) if metric == "mae" else eb**2).mean(1))
            new_losses.append((np.abs(ec) if metric == "mae" else ec**2).mean(1))
    base, new = np.stack(base_losses), np.stack(new_losses)
    rng = np.random.default_rng(777)
    n_seeds, n_origins = base.shape
    block = min(block, n_origins)
    differences = []
    for _ in range(draws):
        starts = rng.integers(0, n_origins-block+1, math_ceil(n_origins/block))
        indices = np.concatenate([np.arange(s, s+block) for s in starts])[:n_origins]
        seed_ids = rng.integers(0, n_seeds, n_seeds)
        differences.append((new[seed_ids][:, indices]-base[seed_ids][:, indices]).mean())
    lower, upper = np.quantile(differences, [.025, .975])
    return dict(dataset=dataset, arm=candidate, metric=metric,
                delta_candidate_minus_baseline=float((new-base).mean()),
                ci95_low=float(lower), ci95_high=float(upper),
                n_seeds=n_seeds, n_origins=n_origins, block_length=block)


def math_ceil(x):
    return int(np.ceil(x))


def make_report(root):
    root = Path(root)
    rows = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(root.glob("*/seed_*/*/metrics.json"))]
    if not rows:
        raise ValueError(f"No completed runs under {root}")
    runs = pd.DataFrame(rows)
    if runs.duplicated(["dataset", "seed", "arm"]).any():
        raise ValueError("Duplicate experiment arms")
    runs.to_csv(root/"all_runs.csv", index=False)
    columns = ["mae", "mse", "rmse", "smape", "pearson_window", "spearman_window",
               "window_peak_timing_mae", "window_peak_intensity_mae", "training_seconds", "total_steps"]
    columns = [c for c in columns if c in runs]
    summary = runs.groupby(["dataset", "arm"])[columns].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()
    summary["n_seeds"] = [len(runs[(runs.dataset == r.dataset) & (runs.arm == r.arm)])
                          for r in summary.itertuples()]
    for metric in ["mae", "mse"]:
        reference = summary[summary.arm == "baseline"].set_index("dataset")[metric+"_mean"]
        summary[metric+"_improvement_pct"] = [100*(reference[r.dataset]-getattr(r, metric+"_mean"))/reference[r.dataset]
                                                 if reference[r.dataset] else np.nan
                                                 for r in summary.itertuples()]
    summary.to_csv(root/"summary.csv", index=False)
    horizon_paths = sorted(root.glob("*/seed_*/*/horizon_metrics.csv"))
    horizons = pd.concat([pd.read_csv(p) for p in horizon_paths], ignore_index=True)
    horizons.to_csv(root/"all_horizons.csv", index=False)
    intervals = []
    for dataset in runs.dataset.unique():
        subset = runs[runs.dataset == dataset]
        base_seeds = set(subset[subset.arm == "baseline"].seed)
        for arm in subset.arm.unique():
            if arm == "baseline":
                continue
            arm_seeds = set(subset[subset.arm == arm].seed)
            if base_seeds != arm_seeds:
                raise ValueError(f"Unpaired seeds for {dataset}/{arm}; complete all runs first")
            for metric in ["mae", "mse"]:
                intervals.append(paired_interval(root, dataset, arm, sorted(base_seeds), metric))
    pd.DataFrame(intervals).to_csv(root/"paired_intervals.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for dataset in runs.dataset.unique():
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for arm, frame in horizons[horizons.dataset == dataset].groupby("arm"):
                grouped = frame.groupby("horizon")
                for ax, metric in zip(axes, ["mae", "mse"]):
                    mean = grouped[metric].mean()
                    std = grouped[metric].std().fillna(0)
                    ax.plot(mean.index, mean, marker="o", label=arm)
                    ax.fill_between(mean.index, mean-std, mean+std, alpha=.12)
                    ax.set(xlabel="Weeks ahead", ylabel=metric.upper())
                    ax.grid(alpha=.2)
                    ax.legend()
            fig.suptitle(dataset + " | raw scale, mean +/- seed SD")
            fig.tight_layout()
            fig.savefig(root/f"{dataset}_horizons.png", dpi=150)
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(9, 4))
            # Same first seed and one representative, predefined middle origin.
            chosen_seed = min(runs[runs.dataset == dataset].seed)
            for arm in runs[runs.dataset == dataset].arm.unique():
                with np.load(root/dataset/f"seed_{chosen_seed}"/arm/"predictions.npz") as saved:
                    index = len(saved["truth"])//2
                    if arm == "baseline":
                        ax.plot(np.arange(1, saved["truth"].shape[1]+1), saved["truth"][index],
                                color="black", marker="o", label="Observed")
                    ax.plot(np.arange(1, saved["prediction"].shape[1]+1), saved["prediction"][index],
                            marker=".", label=arm)
            ax.set(title=f"{dataset}: predefined middle test window, seed {chosen_seed}",
                   xlabel="Weeks ahead", ylabel="Raw target")
            ax.legend()
            fig.tight_layout()
            fig.savefig(root/f"{dataset}_example.png", dpi=150)
            plt.close(fig)
    except ImportError:
        print("matplotlib unavailable; CSV and forecast artifacts are complete.")
    print("\n", summary[["dataset", "arm", "n_seeds", "mae_mean", "mae_std",
                           "mse_mean", "mse_std", "mae_improvement_pct"]].to_string(index=False))
    print("Artifacts:", root.resolve())
    if runs.smoke.any():
        print("WARNING: RANDOM-BACKBONE SMOKE TEST. These are NOT scientific forecasting results.")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output")
    make_report(p.parse_args().output)
