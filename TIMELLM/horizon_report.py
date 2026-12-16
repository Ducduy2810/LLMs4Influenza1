"""Report component controls and horizon blending with four common metrics."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from report_base import make_report


def pair_interval(root,dataset,seeds,reference,metric,draws=2000):
    delta = []
    for seed in seeds:
        folder = root/dataset/f"seed_{seed}"
        with np.load(folder/reference/"predictions.npz") as b,np.load(folder/"horizon_blend/predictions.npz") as c:
            np.testing.assert_array_equal(b["truth"],c["truth"])
            np.testing.assert_array_equal(b["target_dates"],c["target_dates"])
            be,ce = b["prediction"]-b["truth"],c["prediction"]-c["truth"]
            delta.append(((np.abs(ce)-np.abs(be)) if metric=="mae" else (ce**2-be**2)).mean(1))
    delta = np.stack(delta)
    rng = np.random.default_rng(777)
    n_seeds,n_origins = delta.shape
    block = min(13,n_origins)
    samples = []
    for _ in range(draws):
        starts = rng.integers(0,n_origins-block+1,int(np.ceil(n_origins/block)))
        indices = np.concatenate([np.arange(s,s+block) for s in starts])[:n_origins]
        chosen = rng.integers(0,n_seeds,n_seeds)
        samples.append(delta[chosen][:,indices].mean())
    lo,hi = np.quantile(samples,[.025,.975])
    return dict(dataset=dataset,arm="horizon_blend",reference=reference,metric=metric,
                delta_candidate_minus_baseline=float(delta.mean()),ci95_low=float(lo),ci95_high=float(hi),
                n_seeds=n_seeds,n_origins=n_origins,block_length=block)


def make_horizon_report(root):
    root = Path(root)
    summary = make_report(root)
    runs = pd.read_csv(root/"all_runs.csv")
    summary["model"] = runs["model"].iloc[0]
    summary["target_type"] = summary.dataset.map(lambda name:"ILI counts" if name.startswith("ILI_") else "Flu positivity")
    summary["unit"] = summary.dataset.map(lambda name:"cases" if name.startswith("ILI_") else "percentage points")
    for reference in ["baseline_rawval","direct_raw","equal_blend"]:
        for metric in ["mae","mse"]:
            values = summary[summary.arm==reference].set_index("dataset")[metric+"_mean"]
            summary[metric+"_improvement_vs_"+reference+"_pct"] = [
                100*(values[r.dataset]-getattr(r,metric+"_mean"))/values[r.dataset]
                if values[r.dataset] else np.nan for r in summary.itertuples()]
    summary.to_csv(root/"summary.csv",index=False)
    compact = summary[["model","dataset","unit","arm","n_seeds"]].copy()
    for label,key in [("MAE","mae"),("MSE","mse"),("Pearson","pearson_window"),("Spearman","spearman_window")]:
        compact[label] = [f"{mean:.4f} ± {std:.4f}" if pd.notna(std) else f"{mean:.4f} (1 seed)"
                          for mean,std in zip(summary[key+"_mean"],summary[key+"_std"])]
    compact.to_csv(root/"four_metrics_table.csv",index=False)
    intervals = pd.read_csv(root/"paired_intervals.csv")
    intervals["reference"] = "baseline"
    extra = []
    for dataset in runs.dataset.unique():
        seeds = sorted(runs[(runs.dataset==dataset)&(runs.arm=="horizon_blend")].seed.unique())
        for reference in ["baseline_rawval","direct_raw","equal_blend"]:
            for metric in ["mae","mse"]:
                extra.append(pair_interval(root,dataset,seeds,reference,metric))
    pd.concat([intervals,pd.DataFrame(extra)],ignore_index=True).to_csv(root/"paired_intervals.csv",index=False)
    folds = pd.read_csv(root/"fold_audit.csv")
    if not ((pd.to_datetime(folds.fit_last_label)<pd.to_datetime(folds.outer_first_label)) &
            (pd.to_datetime(folds.inner_last_label)<pd.to_datetime(folds.outer_first_label)) &
            (pd.to_datetime(folds.outer_last_label)<=pd.to_datetime(folds.final_train_last_label))).all():
        raise ValueError("Rolling fold date leakage detected")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        weights = pd.read_csv(root/"horizon_weights.csv")
        fig,axes = plt.subplots(len(weights.dataset.unique()),1,figsize=(8,2.2*len(weights.dataset.unique())),squeeze=False)
        for ax,(dataset,frame) in zip(axes[:,0],weights.groupby("dataset",sort=False)):
            frame = frame.sort_values("group")
            labels = [f"{int(r.horizon_start)}-{int(r.horizon_end)} weeks" for r in frame.itertuples()]
            ax.bar(labels,frame.weight_direct,color="#3b82f6",label="Direct weight")
            ax.set(ylim=(0,1.05),ylabel="Direct weight",title=dataset)
            for i,value in enumerate(frame.weight_direct):
                ax.text(i,value+.025,f"{value:.1f}",ha="center")
        fig.suptitle("Weights learned from rolling OOF inside train; differenced weight = 1 - direct weight")
        fig.tight_layout(rect=(0,0,1,.96))
        fig.savefig(root/"horizon_weights.png",dpi=150)
        plt.close(fig)
    except ImportError:
        pass
    print("\nFOUR METRICS\n",compact.to_string(index=False))
    print("\nHORIZON BLEND COMPARISON\n",summary[summary.arm=="horizon_blend"][[
        "dataset","mae_improvement_pct","mse_improvement_pct",
        "mae_improvement_vs_equal_blend_pct","mse_improvement_vs_equal_blend_pct"]].to_string(index=False))
    if runs.smoke.any():
        print("RANDOM-BACKBONE SMOKE TEST ONLY: these are not scientific forecasting results.")
    return summary


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    make_horizon_report(parser.parse_args().output)
