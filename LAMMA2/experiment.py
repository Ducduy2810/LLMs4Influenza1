"""Horizon-wise convex combination calibrated with rolling OOF predictions.

Weights use ONLY out-of-fold predictions inside the original training split.
Final components use the original train/validation/test date boundaries.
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

from common import build_audit, loader, metrics, read_series, safe_corr, seed_all, state_hash
from forecast_models import ModelFactory
from direct_core import AlignedWindows, to_raw, validate


GROUPS = [(0,4), (4,8), (8,13)]
COMPONENTS = {
    "baseline": ("diff", "native"),
    "baseline_rawval": ("diff", "raw"),
    "direct_raw": ("raw", "raw"),
}


def fold_plan(series, folds=3, outer_size=39, inner_size=26, length=52, horizon=13):
    """Every fit, inner validation and outer OOF target stays inside train."""
    train_end = series["bounds"]["train"][1]
    first = train_end-folds*outer_size
    plan = []
    for k in range(folds):
        outer_start = first+k*outer_size
        fit_end = outer_start-inner_size
        outer_end = outer_start+outer_size
        if fit_end < length+horizon or inner_size < horizon or outer_size < horizon:
            raise ValueError("Insufficient history for rolling folds; reduce folds/outer size explicitly")
        plan.append(dict(fold=k, fit_end=fit_end, inner_start=fit_end,
                         inner_end=outer_start, outer_start=outer_start, outer_end=outer_end))
    assert plan[-1]["outer_end"] == train_end
    return plan


def make_fold_series(series, fold):
    result = dict(series)
    result["bounds"] = {"train": (0,fold["fit_end"]),
                        "val": (fold["inner_start"],fold["inner_end"]),
                        "test": (fold["outer_start"],fold["outer_end"])}
    return result


def fit_horizon_weights(diff, direct, truth, block_ids, shrinkage=.01):
    """Train three scalar weights, w=0 means only the differenced branch.

    Equal-weight fold/seed-block relative MSE prevents one large-error fold from
    dominating. A fixed small penalty shrinks weights towards the baseline.
    This function has no access to final validation/test predictions or labels.
    """
    diff, direct, truth = [np.asarray(a,dtype=np.float64) for a in (diff,direct,truth)]
    if diff.shape != direct.shape or diff.shape != truth.shape or diff.shape[1] != 13:
        raise ValueError("Expected aligned [OOF origins,13] calibration arrays")
    if not all(np.isfinite(a).all() for a in (diff,direct,truth)):
        raise ValueError("Non-finite OOF forecasts")
    if len(block_ids) != len(diff) or shrinkage < 0:
        raise ValueError("Invalid calibration metadata")
    weights, search = [], []
    for group, (lo,hi) in enumerate(GROUPS, start=1):
        choices = []
        for weight in np.linspace(0.,1.,11):
            forecast = (1-weight)*diff[:,lo:hi]+weight*direct[:,lo:hi]
            scores = []
            for block in np.unique(block_ids):
                selected = np.asarray(block_ids)==block
                reference = ((diff[selected,lo:hi]-truth[selected,lo:hi])**2).mean()
                scale = max(reference,1e-12)
                scores.append(((forecast[selected]-truth[selected,lo:hi])**2).mean()/scale)
            relative_mse = float(np.mean(scores))
            score = relative_mse+shrinkage*weight**2
            record = dict(group=group,horizon_start=lo+1,horizon_end=hi,
                          weight_direct=float(weight),weight_diff=float(1-weight),
                          relative_oof_mse=relative_mse,penalized_score=float(score))
            search.append(record)
            choices.append(record)
        # Grid is ascending, so an exact tie picks the more conservative weight.
        weights.append(min(choices,key=lambda row:row["penalized_score"]))
    return weights, search


def blend(diff, direct, weights):
    if diff.shape != direct.shape or diff.shape[1] != 13:
        raise ValueError("Expected aligned [origins,13] forecasts on the raw scale")
    result = np.empty_like(diff,dtype=np.float64)
    for row in weights:
        lo,hi = row["horizon_start"]-1,row["horizon_end"]
        w = row["weight_direct"]
        result[:,lo:hi] = (1-w)*diff[:,lo:hi]+w*direct[:,lo:hi]
    return result


def model_for(backbone,args,seed):
    seed_all(seed)
    return backbone.make(args).to(args.device)


def fit(model,train_set,val_set,args,seed,folder,selection,save_checkpoint=False):
    seed_all(seed+2000)
    params = model.adapter_parameters()
    optimizer = torch.optim.Adam(params,lr=args.lr)
    batches = loader(train_set,args.batch_size,seed+2000,True)
    best,best_epoch,stale,steps = float("inf"),0,0,0
    best_state,history = None,[]
    start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        total,count = 0.,0
        for x,y,calendar,_ in batches:
            x,y,calendar = x.to(args.device),y.to(args.device),calendar.to(args.device)
            loss = nn.functional.mse_loss(model(x,calendar),y)
            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite train loss; inspect input/configuration")
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()*y.numel()
            count += y.numel()
            steps += 1
        val = validate(model,val_set,args.batch_size,args.device)
        score = val["native_mse"] if selection=="native" else val["raw_mse"]
        history.append(dict(epoch=epoch+1,steps=steps,train_native_mse=total/count,
                            validation_native_mse=val["native_mse"],
                            validation_raw_mse=val["raw_mse"],validation_raw_mae=val["raw_mae"],
                            selection_score=score))
        print(f"  epoch {epoch+1}: train={total/count:.5f}, val_native={val['native_mse']:.5f}, "
              f"val_raw={val['raw_mse']:.5f}",flush=True)
        if np.isfinite(score) and score<best:
            best,best_epoch,stale = score,epoch+1,0
            best_state = model.adapter_state()
        else:
            stale += 1
        if stale>=args.patience:
            break
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_adapter(best_state)
    folder.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(history).to_csv(folder/"forecast_history.csv",index=False)
    if save_checkpoint:
        torch.save(dict(adapter=best_state,best_epoch=best_epoch,selection=selection),folder/"best_adapter.pt")
    return dict(best_epoch=best_epoch,forecast_steps=steps,total_steps=steps,
                training_seconds=time.perf_counter()-start,selection_metric=selection,
                validation_native_mse=history[best_epoch-1]["validation_native_mse"],
                validation_raw_mse=history[best_epoch-1]["validation_raw_mse"])


def predict(model,dataset,args):
    model.eval()
    output = []
    with torch.no_grad():
        for x,_,calendar,_ in loader(dataset,args.batch_size,0,False):
            output.append(model(x.to(args.device),calendar.to(args.device)).cpu().numpy()[...,0])
    native = np.concatenate(output).astype(np.float64)
    series,origins = dataset.series,dataset.raw_origins
    raw = to_raw(native,series,origins,dataset.representation)
    indices = origins[:,None]+np.arange(args.horizon)[None,:]
    return dict(prediction=raw,prediction_native=native,truth=series["raw"][indices],
                raw_origins=origins.copy(),
                origin_dates=series["dates"][origins-1].astype("datetime64[D]").astype(str),
                target_dates=series["dates"][indices].astype("datetime64[D]").astype(str))


def check_pair(a,b):
    for key in ["raw_origins","target_dates","truth"]:
        np.testing.assert_array_equal(a[key],b[key])


def write_result(folder,saved,dataset,seed,arm,info,args):
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/"predictions.npz",**saved)
    pred,true = saved["prediction"],saved["truth"]
    result = dict(model=args.model,dataset=dataset,seed=seed,arm=arm,n_origins=len(pred),smoke=args.smoke,
                  **metrics(pred,true),**info)
    rows = []
    for h in range(13):
        error = pred[:,h]-true[:,h]
        rows.append(dict(dataset=dataset,seed=seed,arm=arm,horizon=h+1,
                         mae=float(np.abs(error).mean()),mse=float((error**2).mean()),
                         pearson_across_origins=safe_corr(pred[:,h],true[:,h])))
    pd.DataFrame(rows).to_csv(folder/"horizon_metrics.csv",index=False)
    (folder/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    return result


def shrink_smoke(dataset,args):
    if args.smoke:
        dataset.origins = dataset.origins[:8]
        dataset.raw_origins = dataset.raw_origins[:8]
    return dataset


def calibrate(series,backbone,args,seeds,folder):
    plan = fold_plan(series,args.folds,args.outer_size,args.inner_size,args.length,args.horizon)
    records,weights_rows,blocks = [],[],[]
    all_diff,all_raw,all_truth,all_origins,all_seeds = [],[],[],[],[]
    cost = {seed:dict(seconds=0.,steps=0) for seed in seeds}
    audit = []
    for seed_index,seed in enumerate(seeds):
        for fold in plan:
            folded = make_fold_series(series,fold)
            pair,initial = {},[]
            for component,representation,selection in [("diff","diff","native"),("direct","raw","raw")]:
                print(f"CALIBRATION {series['name']} seed={seed} fold={fold['fold']+1}/{len(plan)} component={component}",flush=True)
                train_set = shrink_smoke(AlignedWindows(folded,"train",args.length,13,representation),args)
                inner = AlignedWindows(folded,"val",args.length,13,representation)
                outer = AlignedWindows(folded,"test",args.length,13,representation)
                model = model_for(backbone,args,seed)
                initial.append(state_hash(model.adapter_state()))
                run_dir = folder/f"seed_{seed}"/f"fold_{fold['fold']}"/component
                info = fit(model,train_set,inner,args,seed,run_dir,selection)
                pair[component] = predict(model,outer,args)
                np.savez_compressed(run_dir/"oof_predictions.npz",**pair[component])
                cost[seed]["seconds"] += info["training_seconds"]
                cost[seed]["steps"] += info["total_steps"]
                del model
            assert len(set(initial))==1
            check_pair(pair["diff"],pair["direct"])
            assert pair["diff"]["raw_origins"].min()>=series["offset"]+fold["outer_start"]
            assert pair["diff"]["raw_origins"].max()+12<series["offset"]+fold["outer_end"]
            all_diff.append(pair["diff"]["prediction"])
            all_raw.append(pair["direct"]["prediction"])
            all_truth.append(pair["diff"]["truth"])
            all_origins.append(pair["diff"]["raw_origins"])
            all_seeds.append(np.full(len(pair["diff"]["truth"]),seed))
            blocks.append(np.full(len(pair["diff"]["truth"]),seed_index*len(plan)+fold["fold"]))
            date = lambda t:str(series["dates"][series["offset"]+t])[:10]
            audit.append(dict(dataset=series["name"],seed=seed,**fold,
                              fit_last_label=date(fold["fit_end"]-1),
                              inner_last_label=date(fold["inner_end"]-1),
                              outer_first_label=date(fold["outer_start"]),
                              outer_last_label=date(fold["outer_end"]-1),
                              final_train_last_label=date(series["bounds"]["train"][1]-1),
                              oof_windows=len(pair["diff"]["truth"])))
    diff,raw,truth,block_ids = [np.concatenate(x) for x in [all_diff,all_raw,all_truth,blocks]]
    start = time.perf_counter()
    weights,search = fit_horizon_weights(diff,raw,truth,block_ids,args.weight_shrinkage)
    weight_fit_seconds = time.perf_counter()-start
    # Persist weights BEFORE any final-test prediction is generated.
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/"calibration_predictions.npz",prediction_diff_raw=diff,
                        prediction_direct_raw=raw,truth=truth,block_ids=block_ids,
                        raw_origins=np.concatenate(all_origins),seed=np.concatenate(all_seeds))
    pd.DataFrame(audit).to_csv(folder/"fold_audit.csv",index=False)
    pd.DataFrame(search).to_csv(folder/"weight_search.csv",index=False)
    record = dict(dataset=series["name"],source="rolling OOF inside original train only",
                  seeds=seeds,groups=weights,shrinkage=args.weight_shrinkage,
                  oof_windows=len(truth),weight_fit_seconds=weight_fit_seconds)
    (folder/"weights.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    for row in weights:
        weights_rows.append(dict(dataset=series["name"],**row,oof_windows=len(truth)))
    print("LOCKED WEIGHTS",json.dumps(record),flush=True)
    return weights,cost,weights_rows,audit,weight_fit_seconds


def run(args):
    if args.horizon!=13:
        raise ValueError("This experiment fixes groups to horizon=13")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable GPU in Kaggle Session options")
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(f"Choose a new output folder: {out}")
    out.mkdir(parents=True)
    names,seeds = args.targets.split(","),[int(s) for s in args.seeds.split(",")]
    loaded = {name:read_series(Path(args.data_dir)/(name+".csv"),args.length,13) for name in names}
    seed_all(0)
    torch.set_num_threads(args.cpu_threads)
    backbone = ModelFactory(args)
    config = dict(vars(args),experiment="llm_horizon_blend_v1",groups=GROUPS,
                  components=COMPONENTS,clipping=False,
                  weight_source="rolling OOF strictly inside original training split",
                  weights_shared_across_seeds_per_dataset=True,
                  gpu=torch.cuda.get_device_name(0) if args.device=="cuda" else "cpu",
                  architecture=backbone.specification(args),
                  versions={n:importlib.metadata.version(n) for n in ["torch","numpy","pandas","scipy","transformers","tokenizers"]},
                  data_sha256={n:hashlib.sha256((Path(args.data_dir)/(n+".csv")).read_bytes()).hexdigest() for n in names},
                  code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")})
    (out/"config.json").write_text(json.dumps(config,indent=2,default=str),encoding="utf-8")
    audits = {name:build_audit(series,args.length,13) for name,series in loaded.items()}
    for audit in audits.values():
        audit.pop("ssl_latest_observation",None)
    (out/"split_audit.json").write_text(json.dumps(audits,indent=2),encoding="utf-8")
    all_rows,all_weights,all_folds,alignment = [],[],[],[]
    for name,series in loaded.items():
        weights,calibration_cost,weight_rows,fold_rows,weight_seconds = calibrate(
            series,backbone,args,seeds,out/name/"calibration")
        all_weights.extend(weight_rows)
        all_folds.extend(fold_rows)
        pd.DataFrame(all_weights).to_csv(out/"horizon_weights.csv",index=False)
        pd.DataFrame(all_folds).to_csv(out/"fold_audit.csv",index=False)
        for seed in seeds:
            results,validation,infos,initial = {},{},{},[]
            for arm,(representation,selection) in COMPONENTS.items():
                folder = out/name/f"seed_{seed}"/arm
                train_set = shrink_smoke(AlignedWindows(series,"train",args.length,13,representation),args)
                val_set = AlignedWindows(series,"val",args.length,13,representation)
                test_set = AlignedWindows(series,"test",args.length,13,representation)
                model = model_for(backbone,args,seed)
                initial.append(state_hash(model.adapter_state()))
                print(f"FINAL {name} seed={seed} arm={arm}",flush=True)
                info = fit(model,train_set,val_set,args,seed,folder,selection,args.save_checkpoints)
                info.update(initial_sha256=initial[-1],calibration_steps=0,
                            trainable_parameters=sum(p.numel() for p in model.adapter_parameters()))
                validation[arm] = predict(model,val_set,args)
                np.savez_compressed(folder/"validation_predictions.npz",**validation[arm])
                results[arm] = predict(model,test_set,args)
                infos[arm] = info
                all_rows.append(write_result(folder,results[arm],name,seed,arm,info,args))
                (folder/"initial_sha256.txt").write_text(initial[-1],encoding="utf-8")
                del model
            assert len(set(initial))==1
            for arm in ["baseline_rawval","direct_raw"]:
                check_pair(results["baseline"],results[arm])
            check_pair(validation["baseline"],validation["direct_raw"])
            for arm in ["equal_blend","horizon_blend"]:
                chosen = weights if arm=="horizon_blend" else [dict(horizon_start=lo+1,horizon_end=hi,weight_direct=.5) for lo,hi in GROUPS]
                saved = {key:value.copy() for key,value in results["baseline"].items() if key!="prediction_native"}
                saved["prediction"] = blend(results["baseline"]["prediction"],results["direct_raw"]["prediction"],chosen)
                val_saved = {key:value.copy() for key,value in validation["baseline"].items() if key!="prediction_native"}
                val_saved["prediction"] = blend(validation["baseline"]["prediction"],validation["direct_raw"]["prediction"],chosen)
                used_calibration = calibration_cost[seed] if arm=="horizon_blend" else dict(seconds=0.,steps=0)
                component_steps = infos["baseline"]["total_steps"]+infos["direct_raw"]["total_steps"]
                info = dict(best_epoch=None,selection_metric="train_OOF_weights" if arm=="horizon_blend" else "fixed_0.5",
                            forecast_steps=component_steps,calibration_steps=used_calibration["steps"],
                            total_steps=component_steps+used_calibration["steps"],
                            training_seconds=infos["baseline"]["training_seconds"]+infos["direct_raw"]["training_seconds"]
                                             +used_calibration["seconds"]+(weight_seconds/len(seeds) if arm=="horizon_blend" else 0.),
                            validation_native_mse=None,
                            validation_raw_mse=float(((val_saved["prediction"]-val_saved["truth"])**2).mean()),
                            initial_sha256=initial[0],trainable_parameters=2*infos["baseline"]["trainable_parameters"])
                folder = out/name/f"seed_{seed}"/arm
                all_rows.append(write_result(folder,saved,name,seed,arm,info,args))
                np.savez_compressed(folder/"validation_predictions.npz",**val_saved)
            alignment.append(dict(dataset=name,seed=seed,same_target_dates=True,same_ground_truth=True,
                                  same_initial_weights=True,weights_from_train_only=True))
            pd.DataFrame(all_rows).to_csv(out/"all_runs.csv",index=False)
            pd.DataFrame(alignment).to_csv(out/"alignment_checks.csv",index=False)
    from horizon_report import make_horizon_report
    make_horizon_report(out)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--targets",default="Flu_in_NorthChina,Flu_in_SouthChina,Flu_in_USA,ILI_in_NorthChina,ILI_in_SouthChina")
    p.add_argument("--seeds",default="2021,2024,2022")
    p.add_argument("--model",choices=["llama2","llama3","gemma2","timellm"],required=True)
    p.add_argument("--backbone",default=None)
    p.add_argument("--revision",default=None)
    p.add_argument("--fc-dim",type=int,default=512)
    p.add_argument("--time-dim",type=int,default=32)
    p.add_argument("--time-d-ff",type=int,default=128)
    p.add_argument("--time-heads",type=int,default=8)
    p.add_argument("--source-tokens",type=int,default=1000)
    p.add_argument("--time-dropout",type=float,default=.1)
    p.add_argument("--prompt-limit",type=int,default=256)
    p.add_argument("--layers",type=int,default=6)
    p.add_argument("--length",type=int,default=52)
    p.add_argument("--horizon",type=int,default=13)
    p.add_argument("--patch",type=int,default=16)
    p.add_argument("--stride",type=int,default=2)
    p.add_argument("--epochs",type=int,default=64)
    p.add_argument("--patience",type=int,default=10)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--folds",type=int,default=3)
    p.add_argument("--outer-size",type=int,default=39)
    p.add_argument("--inner-size",type=int,default=26)
    p.add_argument("--weight-shrinkage",type=float,default=.01)
    p.add_argument("--save-checkpoints",action="store_true")
    p.add_argument("--cpu-threads",type=int,default=2)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--smoke",action="store_true")
    return p


if __name__=="__main__":
    args = parser().parse_args()
    if args.epochs<1 or args.folds<1:
        raise ValueError("Positive epoch/fold counts required")
    if args.smoke:
        args.epochs = 1
    run(args)
