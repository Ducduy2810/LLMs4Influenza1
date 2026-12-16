"""Controlled masked-reconstruction experiment for LLMs4Influenza.

No imports from the legacy training/evaluation pipeline are required.
Use raw weekly CSV files; differencing and causal inversion happen here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from torch import nn
from torch.utils.data import DataLoader, Dataset


SERIES = ["Flu_in_NorthChina", "Flu_in_SouthChina", "Flu_in_USA",
          "ILI_in_NorthChina", "ILI_in_SouthChina"]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def read_series(path, seq_len=52, horizon=13, seasonal_lag=52):
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    if "date" not in frame or len(frame.columns) != 2:
        raise ValueError(f"{path}: expected date and exactly one numeric column")
    dates = pd.to_datetime(frame["date"])
    if dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError(f"{path}: dates must be unique and chronological")
    gaps = dates.diff().dropna()
    if not (gaps % pd.Timedelta(days=7) == pd.Timedelta(0)).all():
        raise ValueError(f"{path}: dates are not aligned to whole weeks")
    gap_records = [{"previous": str(dates.iloc[i-1].date()),
                    "next": str(dates.iloc[i].date()),
                    "days": int((dates.iloc[i]-dates.iloc[i-1]).days)}
                   for i in range(1, len(dates)) if dates.iloc[i]-dates.iloc[i-1] != pd.Timedelta(days=7)]
    if gap_records:
        warnings.warn(f"{path}: {gap_records}. Preserving source rows like the original "
                      "pipeline; no interpolation. Horizons and seasonal lag count observations.")
    raw = frame.iloc[:, 1].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError(f"{path}: non-finite values")
    # d_t = (y_t-y_{t-1}) - (y_{t-s}-y_{t-s-1}).
    first = np.diff(raw)
    diff = first[seasonal_lag:] - first[:-seasonal_lag]
    offset = seasonal_lag + 1
    n = len(diff)
    train_end, test_start = int(.7 * n), n - int(.2 * n)
    bounds = {"train": (0, train_end), "val": (train_end, test_start),
              "test": (test_start, n)}
    if train_end < seq_len + horizon or test_start - train_end < horizon:
        raise ValueError(f"{path}: series too short for these splits")
    week = dates.dt.isocalendar().week.to_numpy(dtype=float)
    season = ((dates.dt.month.to_numpy() % 12) // 3) / 3. - .5
    calendar = np.stack([np.sin(2*np.pi*week/52.),
                         np.cos(2*np.pi*week/52.), season], axis=-1)
    return dict(name=Path(path).stem, raw=raw, diff=diff.astype(np.float32),
                dates=dates.to_numpy(), calendar=calendar[offset:].astype(np.float32),
                offset=offset, bounds=bounds, lag=seasonal_lag, date_gaps=gap_records)


class ForecastWindows(Dataset):
    def __init__(self, series, split, length, horizon):
        self.series, self.length, self.horizon = series, length, horizon
        lo, hi = series["bounds"][split]
        # Context may precede a split; all forecast labels stay inside that split.
        self.origins = np.arange(max(lo, length), hi-horizon+1)
        if not len(self.origins):
            raise ValueError(f"Empty {split} windows")

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        t = int(self.origins[index])
        return (self.series["diff"][t-self.length:t, None],
                self.series["diff"][t:t+self.horizon, None],
                self.series["calendar"][t-self.length:t], t)


class ReconstructionWindows(Dataset):
    def __init__(self, all_series, length):
        self.series, self.length = all_series, length
        self.items = [(j, start) for j, s in enumerate(all_series)
                      for start in range(s["bounds"]["train"][1]-length+1)]
        if not self.items:
            raise ValueError("No SSL training windows")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        j, start = self.items[index]
        s, end = self.series[j], start + self.length
        return s["diff"][start:end, None], s["calendar"][start:end]


def block_mask(batch, length, ratio, block, device):
    """Mask on the time axis BEFORE overlapping patch extraction."""
    if not 0 < ratio < 1 or not 1 <= block <= length:
        raise ValueError("Invalid mask ratio or block length")
    mask = torch.zeros(batch, length, 1, dtype=torch.bool, device=device)
    # Distinct blocks; trim the final block to keep the requested point count.
    for b in range(batch):
        left = min(length-1, max(1, round(length*ratio)))
        for start in torch.randperm(math.ceil(length/block), device=device):
            start = int(start.item()) * block
            count = min(block, length-start, left)
            mask[b, start:start+count] = True
            left -= count
            if left == 0:
                break
    return mask


def normalize_visible(x, mask=None):
    visible = torch.ones_like(x) if mask is None else (~mask).to(x.dtype)
    count = visible.sum(dim=1, keepdim=True).clamp_min(1)
    mean = (x*visible).sum(dim=1, keepdim=True)/count
    var = (((x-mean)**2)*visible).sum(dim=1, keepdim=True)/count
    scale = torch.sqrt(var + 1e-5)
    normalized = (x-mean)/scale
    corrupted = normalized if mask is None else normalized.masked_fill(mask, 0.)
    return corrupted, normalized, mean, scale


class FluGPT(nn.Module):
    """Original-style frozen GPT2 + patch projection + FC512 + forecast head.

    Forecast architecture is identical in all experiment arms. Only the patch
    projection and FC (and optional calendar projection) transfer from SSL.
    """
    def __init__(self, backbone, length=52, horizon=13, patch=16, stride=2,
                 fc_dim=512, calendar=False):
        super().__init__()
        self.backbone = backbone
        self.length, self.horizon = length, horizon
        self.patch, self.stride = patch, stride
        self.calendar = calendar
        dim = backbone.config.n_embd
        self.patch_count = (length + stride - patch)//stride + 1
        self.in_layer = nn.Linear(patch, dim)
        if calendar:
            self.cal_embed = nn.Linear(3, dim)
        self.fc = nn.Linear(dim*self.patch_count, fc_dim)
        self.out_layer = nn.Linear(fc_dim, horizon)
        self.activation = nn.LeakyReLU(.01)
        for p in backbone.parameters():
            p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        # A frozen backbone must also have dropout disabled in both arms.
        self.backbone.eval()
        return self

    def feature(self, normalized, calendar):
        # normalized: B,L,1. Raw masking has already been applied here.
        patches = torch.nn.functional.pad(normalized.transpose(1, 2),
                                          (0, self.stride), mode="replicate")
        patches = patches.unfold(-1, self.patch, self.stride).squeeze(1)
        embedded = self.in_layer(patches)
        if self.calendar:
            # Preserve the existing calendar implementation for a controlled ablation.
            embedded = embedded + self.cal_embed(calendar.mean(1, keepdim=True))
        hidden = self.backbone(inputs_embeds=embedded, use_cache=False,
                               output_attentions=False,
                               output_hidden_states=False).last_hidden_state
        return self.activation(self.fc(hidden.flatten(1)))

    def forward(self, x, calendar):
        normalized, _, mean, scale = normalize_visible(x)
        pred = self.out_layer(self.feature(normalized, calendar)).unsqueeze(-1)
        return pred*scale + mean

    def adapter_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()
                if not k.startswith("backbone.")}

    def load_adapter(self, state):
        own = self.state_dict()
        for k, value in state.items():
            if k.startswith("backbone.") or k not in own:
                raise ValueError(f"Unexpected adapter key {k}")
            own[k].copy_(value.to(own[k].device))

    def adapter_parameters(self, encoder_only=False):
        return [p for name, p in self.named_parameters()
                if p.requires_grad and not (encoder_only and name.startswith("out_layer."))]


def state_hash(state):
    h = hashlib.sha256()
    for key in sorted(state):
        h.update(key.encode())
        h.update(state[key].numpy().tobytes())
    return h.hexdigest()


def loader(dataset, batch_size, seed, shuffle):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=False, num_workers=0, generator=generator)


def pretrain(model, dataset, args, seed, device, run_dir):
    seed_all(seed+1000)
    reconstruction = nn.Linear(model.fc.out_features, args.length).to(device)
    params = model.adapter_parameters(encoder_only=True) + list(reconstruction.parameters())
    optimizer = torch.optim.Adam(params, lr=args.ssl_lr)
    batches = loader(dataset, args.batch_size, seed+1000, True)
    logs, steps = [], 0
    model.train()
    for epoch in range(args.ssl_epochs):
        total, points = 0., 0
        for x, calendar in batches:
            x, calendar = x.to(device), calendar.to(device)
            mask = block_mask(len(x), args.length, args.mask_ratio, args.mask_block, device)
            corrupted, target, _, _ = normalize_visible(x, mask)
            reconstructed = reconstruction(model.feature(corrupted, calendar)).unsqueeze(-1)
            # Visible values are NOT included in the loss.
            loss = ((reconstructed-target)**2)[mask].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step()
            count = int(mask.sum().item())
            total += loss.item()*count
            points += count
            steps += 1
        entry = dict(epoch=epoch+1, masked_mse=total/points)
        logs.append(entry)
        print(f"SSL epoch {epoch+1}/{args.ssl_epochs}: masked MSE={total/points:.6f}", flush=True)
    pd.DataFrame(logs).to_csv(run_dir/"ssl_history.csv", index=False)
    torch.save({"adapter": model.adapter_state(), "steps": steps}, run_dir/"ssl_adapter.pt")
    return steps


def validation_loss(model, dataset, args, device):
    model.eval()
    total, count = 0., 0
    with torch.no_grad():
        for x, y, calendar, _ in loader(dataset, args.batch_size, 0, False):
            x, y, calendar = x.to(device), y.to(device), calendar.to(device)
            error = (model(x, calendar)-y)**2
            total += error.sum().item()
            count += error.numel()
    return total/count


def finetune(model, train_set, val_set, args, seed, device, run_dir, max_steps=None):
    seed_all(seed+2000)
    batches = loader(train_set, args.batch_size, seed+2000, True)
    params = model.adapter_parameters()
    optimizer = torch.optim.Adam(params, lr=args.lr)
    steps, stale, best_loss = 0, 0, float("inf")
    best_state, best_epoch, logs = None, 0, []
    epochs = args.epochs if max_steps is None else math.ceil(max_steps/len(batches))
    for epoch in range(epochs):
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
            if max_steps is not None and steps >= max_steps:
                break
        val_loss = validation_loss(model, val_set, args, device)
        logs.append(dict(epoch=epoch+1, steps=steps, train_mse=total/count,
                         validation_diff_mse=val_loss))
        print(f"FT epoch {epoch+1}/{epochs}: train={total/count:.6f}, val={val_loss:.6f}", flush=True)
        if val_loss < best_loss:
            best_loss, stale, best_epoch = val_loss, 0, epoch+1
            best_state = model.adapter_state()
        else:
            stale += 1
        # Budget control consumes exactly the SSL + fine-tuning update count.
        if max_steps is None and stale >= args.patience:
            break
        if max_steps is not None and steps >= max_steps:
            break
    if best_state is None:
        raise RuntimeError("Non-finite training/validation loss; no usable checkpoint")
    model.load_adapter(best_state)
    torch.save({"adapter": best_state, "best_epoch": best_epoch,
                "validation_diff_mse": best_loss}, run_dir/"best_adapter.pt")
    pd.DataFrame(logs).to_csv(run_dir/"forecast_history.csv", index=False)
    return dict(forecast_steps=steps, best_epoch=best_epoch, validation_diff_mse=best_loss)


def invert_forecasts(predictions, raw, origins, lag=52):
    """All origins are raw indices of the FIRST predicted point."""
    predictions = np.asarray(predictions, dtype=np.float64)
    output = np.empty_like(predictions)
    for j, origin in enumerate(origins):
        for h in range(predictions.shape[1]):
            index = int(origin)+h
            previous = raw[index-1] if h == 0 else output[j, h-1]
            # For horizons > lag, reconstruct seasonal anchors causally too.
            a = raw[index-lag] if h < lag else output[j, h-lag]
            b = raw[index-lag-1] if h <= lag else output[j, h-lag-1]
            output[j, h] = predictions[j, h] + a - b + previous
    return output


def safe_corr(x, y, rank=False):
    if len(x) < 2 or np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return float("nan")
    return float((spearmanr if rank else pearsonr)(x, y)[0])


def finite_mean(values):
    values = np.asarray(values)
    return float(np.mean(values[np.isfinite(values)])) if np.isfinite(values).any() else None


def metrics(pred, true):
    if pred.shape != true.shape or pred.ndim != 2 or not np.isfinite(pred).all():
        raise ValueError("Metrics require finite aligned [origins,horizon] arrays")
    error = pred-true
    pearson = [safe_corr(p, t) for p, t in zip(pred, true)]
    spearman = [safe_corr(p, t, rank=True) for p, t in zip(pred, true)]
    valid = np.abs(true) > 1e-8
    return dict(mae=float(np.abs(error).mean()), mse=float((error**2).mean()),
                rmse=float(np.sqrt((error**2).mean())),
                smape=float(np.mean(200*np.abs(error)/(np.abs(pred)+np.abs(true)+1e-8))),
                mape_nonzero=float(np.mean(100*np.abs(error[valid]/true[valid]))) if valid.any() else None,
                mape_nonzero_fraction=float(valid.mean()),
                pearson_window=finite_mean(pearson), spearman_window=finite_mean(spearman),
                pearson_defined_windows=int(np.isfinite(pearson).sum()),
                spearman_defined_windows=int(np.isfinite(spearman).sum()),
                window_peak_timing_mae=float(np.abs(pred.argmax(1)-true.argmax(1)).mean()),
                window_peak_intensity_mae=float(np.abs(pred.max(1)-true.max(1)).mean()))


def evaluate(model, dataset, args, device, run_dir, seed, arm, training_info):
    model.eval()
    forecasts = []
    with torch.no_grad():
        for x, _, calendar, _ in loader(dataset, args.batch_size, 0, False):
            forecasts.append(model(x.to(device), calendar.to(device)).cpu().numpy()[..., 0])
    pred_diff = np.concatenate(forecasts).astype(np.float64)
    s = dataset.series
    origins = dataset.origins + s["offset"]
    raw_pred = invert_forecasts(pred_diff, s["raw"], origins, s["lag"])
    indices = origins[:, None]+np.arange(args.horizon)[None, :]
    true = s["raw"][indices]
    # No clipping: apply exactly the same transparent evaluation in all arms.
    result = dict(dataset=s["name"], arm=arm, seed=seed,
                  n_origins=len(origins), **metrics(raw_pred, true), **training_info)
    horizon = []
    for h in range(args.horizon):
        error = raw_pred[:, h]-true[:, h]
        horizon.append(dict(dataset=s["name"], arm=arm, seed=seed, horizon=h+1,
                            mae=float(np.abs(error).mean()), mse=float((error**2).mean()),
                            pearson_across_origins=safe_corr(raw_pred[:, h], true[:, h])))
    np.savez_compressed(run_dir/"predictions.npz", prediction=raw_pred, truth=true,
                        prediction_diff=pred_diff, raw_origins=origins,
                        origin_dates=s["dates"][origins-1].astype("datetime64[D]").astype(str),
                        target_dates=s["dates"][indices].astype("datetime64[D]").astype(str))
    pd.DataFrame(horizon).to_csv(run_dir/"horizon_metrics.csv", index=False)
    (run_dir/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


def build_audit(series, length, horizon):
    result = {}
    for split, (lo, hi) in series["bounds"].items():
        first = max(lo, length)
        result[split] = dict(diff_bounds=[lo, hi],
                             first_target=str(series["dates"][first+series["offset"]])[:10],
                             last_target=str(series["dates"][hi-1+series["offset"]])[:10],
                             forecast_windows=max(0, hi-horizon-first+1))
    end = series["bounds"]["train"][1]+series["offset"]
    result["ssl_latest_observation"] = str(series["dates"][end-1])[:10]
    result["raw_points"] = len(series["raw"])
    result["diff_points"] = len(series["diff"])
    result["date_gaps"] = series["date_gaps"]
    result["gap_policy"] = "preserve original observation rows; no interpolation"
    return result


def run(args):
    from transformers import GPT2Config, GPT2Model
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Enable GPU, or use --device cpu for a smoke test.")
    device = torch.device(args.device)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    targets = args.targets.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    arms = args.arms.split(",")
    allowed = {"baseline", "ssl", "supervised_budget"}
    if not set(arms) <= allowed or not {"baseline", "ssl"} <= set(arms):
        raise ValueError("--arms must include baseline,ssl; optional supervised_budget")
    loaded = {name: read_series(Path(args.data_dir)/(name+".csv"), args.length,
                                args.horizon) for name in targets}
    pool_names = targets if args.ssl_pool == "target" else SERIES
    for name in pool_names:
        if name not in loaded:
            loaded[name] = read_series(Path(args.data_dir)/(name+".csv"), args.length, args.horizon)
    # Pooled SSL uses a common global cutoff; no source region extends beyond
    # the target's train cutoff (important when source datasets have unequal spans).
    for target in targets:
        cutoff = loaded[target]["dates"][loaded[target]["offset"] +
                    loaded[target]["bounds"]["train"][1]-1]
        for name in pool_names:
            s = loaded[name]
            own_end = s["bounds"]["train"][1]
            if s["dates"][s["offset"]+own_end-1] > cutoff and args.ssl_pool != "target":
                raise ValueError("Pooled regions have incompatible cutoffs. Align training dates first.")
    torch.set_num_threads(args.cpu_threads)
    seed_all(0)
    if args.smoke:
        # Structural verification only. NEVER use random backbone metrics in a paper.
        config = GPT2Config(n_embd=32, n_layer=1, n_head=4, n_positions=128,
                            vocab_size=64, bos_token_id=0, eos_token_id=1,
                            resid_pdrop=0., embd_pdrop=0., attn_pdrop=0.)
        backbone = GPT2Model(config)
    else:
        backbone = GPT2Model.from_pretrained(args.backbone, attn_implementation="eager")
        backbone.h = backbone.h[:args.layers]
        backbone.config.n_layer = len(backbone.h)
    backbone = backbone.to(device).eval()
    config_dump = vars(args).copy()
    config_dump.update(torch_version=torch.__version__, cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                       backbone_config=backbone.config.to_dict(),
                       code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       data_sha256={name: hashlib.sha256((Path(args.data_dir)/(name+".csv")).read_bytes()).hexdigest()
                                    for name in loaded})
    (out/"config.json").write_text(json.dumps(config_dump, indent=2, default=str), encoding="utf-8")
    (out/"split_audit.json").write_text(json.dumps({name: build_audit(s, args.length, args.horizon)
                                                  for name, s in loaded.items()}, indent=2), encoding="utf-8")
    rows = []
    for target in targets:
        s = loaded[target]
        train_set = ForecastWindows(s, "train", args.length, args.horizon)
        val_set = ForecastWindows(s, "val", args.length, args.horizon)
        test_set = ForecastWindows(s, "test", args.length, args.horizon)
        bank = [s] if args.ssl_pool == "target" else [loaded[name] for name in SERIES]
        ssl_set = ReconstructionWindows(bank, args.length)
        if args.smoke:
            # Keep the actual split and data; shorten only training datasets.
            train_set.origins = train_set.origins[:8]
            ssl_set.items = ssl_set.items[:8]
        for seed in seeds:
            reference_hash, ssl_budget = None, None
            for arm in [x for x in ["baseline", "ssl", "supervised_budget"] if x in arms]:
                run_dir = out/target/f"seed_{seed}"/arm
                run_dir.mkdir(parents=True, exist_ok=True)
                if (run_dir/"metrics.json").exists():
                    raise FileExistsError(f"Completed run exists: {run_dir}. Choose a NEW output folder.")
                seed_all(seed)
                model = FluGPT(backbone, args.length, args.horizon, args.patch,
                               args.stride, args.fc_dim, args.calendar).to(device)
                initial = model.adapter_state()
                initial_hash = state_hash(initial)
                if reference_hash is None:
                    reference_hash = initial_hash
                assert reference_hash == initial_hash, "Initial trainable weights differ between arms"
                (run_dir/"initial_sha256.txt").write_text(initial_hash, encoding="utf-8")
                print(f"\n{target} seed={seed} arm={arm}, train={len(train_set)}, "
                      f"val={len(val_set)}, test={len(test_set)}, ssl={len(ssl_set)}", flush=True)
                start = time.perf_counter()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                ssl_steps = pretrain(model, ssl_set, args, seed, device, run_dir) if arm == "ssl" else 0
                if arm == "ssl":
                    # Forecast head is NOT learned during reconstruction.
                    assert torch.equal(model.out_layer.weight.cpu(), initial["out_layer.weight"])
                info = finetune(model, train_set, val_set, args, seed, device, run_dir,
                                max_steps=ssl_budget if arm == "supervised_budget" else None)
                info.update(ssl_steps=ssl_steps, total_steps=ssl_steps+info["forecast_steps"],
                            training_seconds=time.perf_counter()-start,
                            trainable_parameters=sum(p.numel() for p in model.adapter_parameters()),
                            peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9 if device.type == "cuda" else 0.,
                            initial_sha256=initial_hash, smoke=args.smoke)
                if arm == "ssl":
                    ssl_budget = info["total_steps"]
                if arm == "supervised_budget":
                    assert info["total_steps"] == ssl_budget
                result = evaluate(model, test_set, args, device, run_dir, seed, arm, info)
                rows.append(result)
                pd.DataFrame(rows).to_csv(out/"all_runs.csv", index=False)
                print(f"TEST MAE={result['mae']:.6f}, MSE={result['mse']:.6f}", flush=True)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    from report import make_report
    make_report(out)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--targets", default="Flu_in_NorthChina")
    p.add_argument("--seeds", default="2021,2024,42")
    p.add_argument("--arms", default="baseline,ssl,supervised_budget")
    p.add_argument("--ssl-pool", choices=["target", "all"], default="target")
    p.add_argument("--backbone", default="openai-community/gpt2")
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--length", type=int, default=52)
    p.add_argument("--horizon", type=int, default=13)
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--fc-dim", type=int, default=512)
    p.add_argument("--calendar", action="store_true")
    p.add_argument("--epochs", type=int, default=64)
    p.add_argument("--ssl-epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ssl-lr", type=float, default=1e-4)
    p.add_argument("--mask-ratio", type=float, default=.30)
    p.add_argument("--mask-block", type=int, default=4)
    p.add_argument("--cpu-threads", type=int, default=2)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--smoke", action="store_true", help="RANDOM tiny backbone; structural checks ONLY")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if args.ssl_epochs < 1 or args.epochs < 1:
        raise ValueError("Epoch counts must be positive")
    if args.smoke:
        args.epochs = args.ssl_epochs = 1
        args.fc_dim = 16
    run(args)
