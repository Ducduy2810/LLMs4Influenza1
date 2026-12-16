"""GPT-2: differenced forecasting versus direct forecasting of raw levels.

All arms use the SAME input dates, target dates, train/val/test origins,
architecture, initial weights and minibatch order. The legacy differenced split
is anchored first; raw data are never split again by percentages.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

from common import (FluGPT, build_audit, invert_forecasts, loader, metrics,
                    read_series, safe_corr, seed_all, state_hash)


ARMS = {
    "baseline": dict(representation="diff", selection="native"),
    "baseline_rawval": dict(representation="diff", selection="raw"),
    "direct_raw": dict(representation="raw", selection="raw"),
}


class AlignedWindows(Dataset):
    def __init__(self, series, split, length=52, horizon=13, representation="diff"):
        if representation not in ("diff", "raw"):
            raise ValueError(representation)
        self.series, self.length, self.horizon = series, length, horizon
        self.representation = representation
        lo, hi = series["bounds"][split]
        self.origins = np.arange(max(lo, length), hi-horizon+1)
        if not len(self.origins):
            raise ValueError(f"No {split} windows")
        self.raw_origins = self.origins + series["offset"]

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        t = int(self.origins[index])
        if self.representation == "diff":
            x = self.series["diff"][t-self.length:t]
            y = self.series["diff"][t:t+self.horizon]
        else:
            r = t + self.series["offset"]
            x = self.series["raw"][r-self.length:r]
            y = self.series["raw"][r:r+self.horizon]
        return (np.asarray(x, dtype=np.float32)[:, None],
                np.asarray(y, dtype=np.float32)[:, None],
                self.series["calendar"][t-self.length:t], t)


def to_raw(native, series, raw_origins, representation):
    native = np.asarray(native, dtype=np.float64)
    if representation == "raw":
        return native.copy()  # NO cumulative reconstruction in the direct arm.
    return invert_forecasts(native, series["raw"], raw_origins, series["lag"])


def validate(model, dataset, batch_size, device):
    model.eval()
    native_total, count, outputs = 0., 0, []
    with torch.no_grad():
        for x, y, calendar, _ in loader(dataset, batch_size, 0, False):
            y = y.to(device)
            pred = model(x.to(device), calendar.to(device))
            native_total += ((pred-y)**2).sum().item()
            count += y.numel()
            outputs.append(pred.cpu().numpy()[..., 0])
    native = np.concatenate(outputs).astype(np.float64)
    raw = to_raw(native, dataset.series, dataset.raw_origins, dataset.representation)
    indices = dataset.raw_origins[:, None] + np.arange(dataset.horizon)[None, :]
    truth = dataset.series["raw"][indices]
    return dict(native_mse=native_total/count, raw_mse=float(((raw-truth)**2).mean()),
                raw_mae=float(np.abs(raw-truth).mean()))


def train(model, train_set, val_set, args, seed, device, folder, selection):
    seed_all(seed+2000)
    batches = loader(train_set, args.batch_size, seed+2000, True)
    params = model.adapter_parameters()
    optimizer = torch.optim.Adam(params, lr=args.lr)
    best, best_state, best_epoch, stale, steps = float("inf"), None, 0, 0, 0
    history = []
    for epoch in range(args.epochs):
        model.train()
        total, count = 0., 0
        for x, y, calendar, _ in batches:
            x, y, calendar = x.to(device), y.to(device), calendar.to(device)
            loss = nn.functional.mse_loss(model(x, calendar), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step()
            total += loss.item()*y.numel()
            count += y.numel()
            steps += 1
        val = validate(model, val_set, args.batch_size, device)
        score = val["native_mse"] if selection == "native" else val["raw_mse"]
        history.append(dict(epoch=epoch+1, steps=steps, train_native_mse=total/count,
                            validation_native_mse=val["native_mse"],
                            validation_raw_mse=val["raw_mse"],
                            validation_raw_mae=val["raw_mae"], selection_score=score))
        print(f"Epoch {epoch+1}/{args.epochs}: train_native={total/count:.6f}, "
              f"val_native={val['native_mse']:.6f}, val_raw={val['raw_mse']:.6f} "
              f"[select={selection}]", flush=True)
        if np.isfinite(score) and score < best:
            best, best_epoch, stale = score, epoch+1, 0
            best_state = model.adapter_state()
        else:
            stale += 1
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_adapter(best_state)
    best_val = history[best_epoch-1]
    torch.save(dict(adapter=best_state, best_epoch=best_epoch, selection=selection,
                    representation=train_set.representation), folder/"best_adapter.pt")
    pd.DataFrame(history).to_csv(folder/"forecast_history.csv", index=False)
    return dict(best_epoch=best_epoch, forecast_steps=steps, total_steps=steps,
                validation_native_mse=best_val["validation_native_mse"],
                validation_raw_mse=best_val["validation_raw_mse"],
                validation_raw_mae=best_val["validation_raw_mae"], selection_metric=selection)


def evaluate(model, dataset, args, device, folder, seed, arm, info):
    model.eval()
    outputs = []
    with torch.no_grad():
        for x, _, calendar, _ in loader(dataset, args.batch_size, 0, False):
            outputs.append(model(x.to(device), calendar.to(device)).cpu().numpy()[..., 0])
    native = np.concatenate(outputs).astype(np.float64)
    raw = to_raw(native, dataset.series, dataset.raw_origins, dataset.representation)
    indices = dataset.raw_origins[:, None] + np.arange(args.horizon)[None, :]
    truth = dataset.series["raw"][indices]
    result = dict(dataset=dataset.series["name"], arm=arm, seed=seed,
                  n_origins=len(dataset), representation=dataset.representation,
                  **metrics(raw, truth), **info)
    rows = []
    for h in range(args.horizon):
        error = raw[:, h]-truth[:, h]
        rows.append(dict(dataset=dataset.series["name"], arm=arm, seed=seed, horizon=h+1,
                         mae=float(np.abs(error).mean()), mse=float((error**2).mean()),
                         pearson_across_origins=safe_corr(raw[:, h], truth[:, h])))
    dates = dataset.series["dates"]
    np.savez_compressed(folder/"predictions.npz", prediction=raw, truth=truth,
                        prediction_native=native, raw_origins=dataset.raw_origins,
                        origin_dates=dates[dataset.raw_origins-1].astype("datetime64[D]").astype(str),
                        target_dates=dates[indices].astype("datetime64[D]").astype(str))
    pd.DataFrame(rows).to_csv(folder/"horizon_metrics.csv", index=False)
    (folder/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


def run(args):
    from transformers import GPT2Config, GPT2Model
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU in Kaggle Session options")
    device = torch.device(args.device)
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}. Use a new output name.")
    out.mkdir(parents=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    names = args.targets.split(",")
    loaded = {name: read_series(Path(args.data_dir)/(name+".csv"), args.length, args.horizon)
              for name in names}
    seed_all(0)
    torch.set_num_threads(args.cpu_threads)
    if args.smoke:
        config = GPT2Config(n_embd=32, n_layer=1, n_head=4, vocab_size=64,
                            n_positions=128, bos_token_id=0, eos_token_id=1,
                            resid_pdrop=0., embd_pdrop=0., attn_pdrop=0.)
        backbone = GPT2Model(config)
    else:
        backbone = GPT2Model.from_pretrained(args.backbone, attn_implementation="eager")
        backbone.h = backbone.h[:args.layers]
        backbone.config.n_layer = len(backbone.h)
    backbone = backbone.to(device).eval()
    config_dump = dict(vars(args), experiment="direct_raw_levels_v1",
                       torch_version=torch.__version__, cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                       versions={name: importlib.metadata.version(name)
                                 for name in ["torch", "transformers", "tokenizers", "numpy", "pandas", "scipy"]},
                       backbone_config=backbone.config.to_dict(),
                       arms=ARMS, clipping=False,
                       data_sha256={name: hashlib.sha256((Path(args.data_dir)/(name+".csv")).read_bytes()).hexdigest()
                                    for name in names},
                       code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in Path(__file__).parent.glob("*.py")})
    (out/"config.json").write_text(json.dumps(config_dump, indent=2, default=str), encoding="utf-8")
    audits = {name: build_audit(s, args.length, args.horizon) for name, s in loaded.items()}
    for audit in audits.values():
        audit.pop("ssl_latest_observation", None)
        audit["alignment_policy"] = "same observation dates/origins in every arm; no extra raw training windows"
        audit["selection_policy"] = ARMS
    (out/"split_audit.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    all_rows = []
    for name, series in loaded.items():
        for seed in seeds:
            initial_reference = None
            for arm, specification in ARMS.items():
                folder = out/name/f"seed_{seed}"/arm
                folder.mkdir(parents=True)
                datasets = {split: AlignedWindows(series, split, args.length, args.horizon,
                                                  specification["representation"])
                            for split in ["train", "val", "test"]}
                if args.smoke:
                    datasets["train"].origins = datasets["train"].origins[:8]
                    datasets["train"].raw_origins = datasets["train"].raw_origins[:8]
                seed_all(seed)
                model = FluGPT(backbone, args.length, args.horizon, args.patch,
                               args.stride, args.fc_dim, calendar=False).to(device)
                initial_hash = state_hash(model.adapter_state())
                if initial_reference is None:
                    initial_reference = initial_hash
                assert initial_hash == initial_reference
                (folder/"initial_sha256.txt").write_text(initial_hash, encoding="utf-8")
                print(f"\n{name} seed={seed} arm={arm}: "
                      f"train={len(datasets['train'])}, val={len(datasets['val'])}, "
                      f"test={len(datasets['test'])}", flush=True)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                info = train(model, datasets["train"], datasets["val"], args, seed, device,
                             folder, specification["selection"])
                info.update(training_seconds=time.perf_counter()-start,
                            peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9 if device.type == "cuda" else 0.,
                            trainable_parameters=sum(p.numel() for p in model.adapter_parameters()),
                            initial_sha256=initial_hash, smoke=args.smoke)
                result = evaluate(model, datasets["test"], args, device, folder, seed, arm, info)
                all_rows.append(result)
                pd.DataFrame(all_rows).to_csv(out/"all_runs.csv", index=False)
                print(f"TEST raw MAE={result['mae']:.6f}, MSE={result['mse']:.6f}", flush=True)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    from direct_report import make_direct_report
    make_direct_report(out)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--targets", default="Flu_in_NorthChina")
    p.add_argument("--seeds", default="2021,2024,42")
    p.add_argument("--backbone", default="openai-community/gpt2")
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--length", type=int, default=52)
    p.add_argument("--horizon", type=int, default=13)
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--fc-dim", type=int, default=512)
    p.add_argument("--epochs", type=int, default=64)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--cpu-threads", type=int, default=2)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--smoke", action="store_true")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    if args.smoke:
        args.epochs, args.fc_dim = 1, 16
    run(args)
