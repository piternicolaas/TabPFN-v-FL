"""Run cross-validation and save raw focal-site predictions.

Usage: python run_cv.py <dataset_index>
Indices: 0=thyroid, 1=heart, 2=brca, 3=pima. Settings are in cv_core.py.

Outputs:
  <OUT_ROOT>/<dataset>/config.json
  <OUT_ROOT>/<dataset>/eligibility.csv
  <OUT_ROOT>/<dataset>/predictions/<rarity>_<site>.csv.gz
Pima combines sites and repeats in one prediction file per rarity because its
site partitions change between repeats. Existing files can be skipped on restart.
"""
import json 
import os
import sys

import numpy as np
import pandas as pd

import cv_core as C


def load_inputs(dataset):
    """Load repeat-specific sites, build eligibility, and validate CV inputs."""
    first_sets = C.load_sets(dataset)
    repeat_sets = {
        repeat: (first_sets if repeat == 0 or dataset != "pima"
                 else C.load_sets(dataset, repeat))
        for repeat in range(C.N_REPEATS)
    }
    if dataset == "pima":
        elig = pd.concat([C.eligibility_table(dataset, sets, repeat)
                          for repeat, sets in repeat_sets.items()], ignore_index=True)
        expected_rows = sum(len(y) for _, y in first_sets.values())
    else:
        elig = C.eligibility_table(dataset, first_sets)
        expected_rows = None
    for repeat, sets in repeat_sets.items():
        C.sanity_checks(sets, elig, repeat, expected_rows)
    return repeat_sets, elig, C.detect_cat_cols(first_sets)


def prediction_records(meta, row_ids, y_te, results, n_focal_train):
    """Convert fold predictions into frames with repeated experiment metadata."""
    return [pd.DataFrame(dict(
        **meta, setting=result["setting"], model=result["model"],
        row_idx=row_ids, y_true=np.asarray(y_te, dtype=int), proba=result["proba"],
        n_train=result["n_train"], n_pos_train=result["n_pos_train"],
        n_clients=result["n_clients"], n_focal_train=n_focal_train,
    )) for result in results]


def run_site_repeat(dataset, sets, target, repeat, p, r_idx, cat_cols, device, xgb_device):
    """Run one site's folds for one repeat and rarity, without writing files."""
    X, y = sets[target]
    y = np.asarray(y).ravel()
    t_idx = list(sets).index(target)
    frames = []
    for fold, (tr, te) in enumerate(C.make_splits(t_idx, repeat, y)):
        seed = C.fold_seed(r_idx, t_idx, repeat, fold)
        X_tr, y_tr, partners, X_te, y_te = C.prepare_fold(sets, target, tr, te, p, seed)
        results = C.fit_predict_fold(X_tr, y_tr, partners, X_te, list(X.columns),
                                    cat_cols, seed, device, xgb_device)
        meta = dict(dataset=dataset, rarity=C.rlabel(p), site=target, repeat=repeat, fold=fold)
        frames.extend(prediction_records(meta, X.index.to_numpy()[te], y_te, results, len(y_tr)))
        C.empty_gpu_cache(device)
    return frames


def prediction_groups(dataset, elig):
    """Yield output groups: site/rarity for fixed sites, or rarity for changing sites."""
    eligible = elig[elig.eligible]
    for r_idx, p in enumerate(C.RARITY_LEVELS):
        sites = eligible.loc[eligible.rarity == C.rlabel(p), "site"].unique()
        if dataset == "pima":
            if len(sites):
                yield r_idx, p, None
        else:
            for site in sites:
                yield r_idx, p, site


def run_prediction_group(dataset, repeat_sets, elig, p, r_idx, target, cat_cols, device, xgb_device):
    """Collect an output group's eligible site/repeat predictions."""
    rows = elig[elig.eligible & (elig.rarity == C.rlabel(p))]
    if target is not None:
        rows = rows[rows.site == target]
    frames = []
    for repeat, sets in repeat_sets.items():
        repeat_rows = rows[rows.repeat == repeat] if "repeat" in rows.columns else rows
        for site in repeat_rows.site.unique():
            frames.extend(run_site_repeat(dataset, sets, site, repeat, p, r_idx,
                                          cat_cols, device, xgb_device))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def save_predictions(out, path):
    """Atomically replace a compressed prediction file after its group completes."""
    temporary = path + ".tmp"
    try:
        out.to_csv(temporary, index=False, compression="gzip")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def run_dataset(dataset, device, xgb_device, skip_existing=False):
    """Prepare one dataset, run its output groups, and save configuration and predictions."""
    out_dir = os.path.join(C.OUT_ROOT, dataset)
    pred_dir = os.path.join(out_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    repeat_sets, elig, cat_cols = load_inputs(dataset)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(C.config_snapshot(), handle, indent=2, default=str)
    elig.to_csv(os.path.join(out_dir, "eligibility.csv"), index=False)
    print(f"\n===== Dataset: {dataset} =====")
    for site, (_, y) in repeat_sets[0].items():
        print(f"  {site}: {len(y)} rows, {int(np.sum(y))} positive ({np.mean(y):.1%})")
    print(f"Categorical columns: {cat_cols}")
    print(f"Eligible entries: {int(elig.eligible.sum())} / {len(elig)}")
    print("Sanity checks passed.", flush=True)
    for r_idx, p, target in prediction_groups(dataset, elig):
        path = C.pred_path(pred_dir, C.rlabel(p), target)
        if skip_existing and os.path.exists(path):
            print(f"Exists, skipping: {path}", flush=True)
            continue
        out = run_prediction_group(dataset, repeat_sets, elig, p, r_idx, target,
                                   cat_cols, device, xgb_device)
        if not out.empty:
            save_predictions(out, path)
            print(f"Saved {len(out)} predictions -> {path}", flush=True)
    print(f"\nRaw predictions saved in {pred_dir}/")


def main():
    """Read a dataset index and run its configured CV experiment."""
    if len(sys.argv) != 2 or not sys.argv[1].isdigit() or int(sys.argv[1]) >= len(C.DATASETS):
        raise SystemExit("usage: python run_cv.py <dataset_index>   "
                         + "  ".join(f"{i}={name}" for i, name in enumerate(C.DATASETS)))
    device, xgb_device = C.resolve_devices()
    run_dataset(C.DATASETS[int(sys.argv[1])], device, xgb_device, C.SKIP_EXISTING)


if __name__ == "__main__":
    main()
