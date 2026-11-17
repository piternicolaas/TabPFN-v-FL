#!/usr/bin/env python3
"""Paper tables from cross-validated prediction files.

Reads per-fold test predictions, computes AUC for every site / repeat / fold /
model, and writes LaTeX tables to OUT_DIR:

    table_1_sites.tex                     site sizes, outcome counts and prevalence
    table_2_auc_pooled.tex                pooled AUC, all models
    table_3_auc_all.tex                   per-site AUC, all models
    table_4_tabpfn_fed_pairwise_supp.tex  federated minus TabPFN, partner@natural run
    tabpfn_fed_pairwise.tex               federated minus TabPFN, main run
    lr_fed_pairwise.tex                   federated LR minus local LR, main run

Table 1 is computed from the datasets themselves, using the loaders in ../cv_core.py
(FLamby for Heart and BRCA, OpenML for Thyroid and Pima).

Input layout for the other tables (one directory per dataset under each root):

    <root>/<dataset>/predictions/*.csv.gz
    columns: dataset, rarity, site, repeat, fold, model, setting, row_idx, y_true, proba

Settings: "A" (local, one site) and "FL" (federated). Models: lr, xgb, tabpfn (A)
and fedavg_lr, fed_xgb (FL).

Statistics
- Fixed sites are weighted by their total number of test patients (summed over the
  folds of the first repeat); Pima sites change every repeat, so they are weighted
  by their test-fold size.
- A pooled score is the weighted mean over sites within each (repeat, fold)
  resample. Means, confidence intervals and p-values then use the corrected
  resampled t-test (Nadeau & Bengio) with variance factor 1/J + 1/(k-1), where J
  is the number of resamples and k the number of folds. P-values are two-sided
  and unadjusted.
- Pairwise differences are formed per site, repeat and fold before pooling.
- The pooled AUC table (Table 2) excludes the cells listed in EXCLUDE_POOLED
  (Thyroid at 10%). The per-site and pairwise tables keep every cell.
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
ROOT = "results_CV"                              # main run (local and federated models)
PARTNER_ROOT = "results_CV_partner@natural"      # federated rerun with natural-prevalence partners
OUT_DIR = "tables"
ALPHA = 0.05
EXCLUDE_POOLED = {("thyroid", "10%")}            # (dataset, rarity) cells dropped from the pooled AUC table

SLOT_DATASETS = {"pima"}                         # sites are re-drawn every repeat
CELL = ["dataset", "rarity", "site"]
IDX = CELL + ["repeat", "fold"]
RES = ["repeat", "fold"]
STR = {c: str for c in ["dataset", "rarity", "site", "model", "setting"]}

MODEL_ORDER = ["lr", "fedavg_lr", "xgb", "fed_xgb", "tabpfn"]
SHORT = {"lr": "LR", "fedavg_lr": "LR-Fed", "xgb": "XGB", "fed_xgb": "XGB-Fed", "tabpfn": "TabPFN"}
# Pairwise comparisons, each row (row label, reference model, federated model); difference = federated - reference.
PAIRS_TABPFN = [("LR", "tabpfn", "fedavg_lr"), ("XGB", "tabpfn", "fed_xgb")]
PAIRS_LOCAL_LR = [("LR", "lr", "fedavg_lr")]
ALLOWED = {("A", "lr"), ("A", "xgb"), ("A", "tabpfn"), ("FL", "fedavg_lr"), ("FL", "fed_xgb")}
SETTING_MAP = {"A_TARGET": "A", "FL_TARGET+PARTNERS": "FL", "A": "A", "FL": "FL"}

DATASET_NAMES = {"brca": "BRCA", "heart": "Heart", "thyroid": "Thyroid", "pima": "Pima"}
PAIRWISE_NAMES = {**DATASET_NAMES, "pima": "Pima Diabetes"}
MISSING = "---"

# Table 1 layout: (dataset key, section title) in print order
SITE_SECTIONS = [("heart", "Heart Disease"), ("brca", "TCGA-BRCA"), ("thyroid", "Thyroid")]
SITE_ORDER = {"heart": ["Cleveland", "Hungary", "VA Long Beach", "Switzerland"]}   # else loader order


# ----------------------------------------------------------------------------
# Loading and weighting
# ----------------------------------------------------------------------------
def _fold_auc(g):
    y, p = g["y_true"].to_numpy(), g["proba"].to_numpy()
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Predictions require binary labels and finite probabilities in [0, 1].")
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
    return pd.Series(dict(auc=auc, n_test=len(y)))


def load_predictions(root):
    """Fold-level AUC for every supported (setting, model) under `root`."""
    files = sorted(glob.glob(os.path.join(root, "*", "predictions", "*.csv.gz")))
    if not files:
        raise SystemExit(f"No prediction files under {root}/*/predictions/")
    keys = IDX + ["model", "setting"]
    parts = []
    for f in files:
        df = pd.read_csv(f, dtype=STR, usecols=keys + ["row_idx", "y_true", "proba"])
        if df.duplicated(keys + ["row_idx"]).any():
            raise ValueError(f"Duplicate prediction rows in {f}")
        parts.append(df.groupby(keys, sort=False)[["y_true", "proba"]].apply(_fold_auc).reset_index())
    fm = pd.concat(parts, ignore_index=True)
    fm["setting"] = fm.setting.str.upper().map(SETTING_MAP)
    fm["model"] = fm.model.str.lower()
    fm = fm[[k in ALLOWED for k in zip(fm.setting, fm.model)]].copy()
    if fm.empty:
        raise SystemExit(f"No supported A/FL model predictions found under {root}.")
    if fm.duplicated(keys).any():
        raise ValueError("Duplicate model/fold metrics across prediction files.")
    if (fm.groupby(IDX).n_test.nunique() > 1).any():
        raise ValueError("Models have different test counts in the same site/fold.")
    return fm


def make_weighter(fm):
    """Whole-site sizes for fixed sites, test-fold sizes for Pima's changing sites."""
    sizes = fm.groupby(IDX, as_index=False).n_test.max()
    slot = sizes.dataset.isin(SLOT_DATASETS)
    fixed = sizes[~slot]
    first = fixed.groupby(CELL)["repeat"].transform("min")
    site_w = fixed[fixed.repeat == first].groupby(CELL).n_test.sum()
    slot_w = sizes[slot].set_index(IDX).n_test

    def weigh(df):
        w = np.full(len(df), np.nan)
        is_slot = df.dataset.isin(SLOT_DATASETS).to_numpy()
        if (~is_slot).any():
            w[~is_slot] = site_w.reindex(pd.MultiIndex.from_frame(df.loc[~is_slot, CELL])).to_numpy()
        if is_slot.any():
            w[is_slot] = slot_w.reindex(pd.MultiIndex.from_frame(df.loc[is_slot, IDX])).to_numpy()
        if not np.isfinite(w).all() or (w <= 0).any():
            raise ValueError("Missing or non-positive site weights.")
        return w
    return weigh


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def ctest(d, k):
    """Corrected resampled t-test on resample values `d` from k-fold CV."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    J = len(d)
    m = d.mean() if J else np.nan
    out = dict(mean=m, ci_lo=np.nan, ci_hi=np.nan, p=np.nan)
    if J < 3 or k < 2:
        return out
    se = np.sqrt((1 / J + 1 / (k - 1)) * d.var(ddof=1))
    if se == 0:
        return dict(mean=m, ci_lo=m, ci_hi=m, p=float(m == 0))
    h = stats.t.ppf(1 - ALPHA / 2, J - 1) * se
    return dict(mean=m, ci_lo=m - h, ci_hi=m + h, p=2 * stats.t.sf(abs(m / se), J - 1))


def drop_excluded(df):
    """Remove the (dataset, rarity) cells in EXCLUDE_POOLED."""
    hit = pd.Series([(str(d).lower(), str(r)) in EXCLUDE_POOLED
                     for d, r in zip(df.dataset, df.rarity)], index=df.index, dtype=bool)
    return df[~hit]


def pooled_scores(fm, weigh):
    """Weighted mean AUC per dataset x rarity x model, with corrected t interval."""
    d = fm.dropna(subset=["auc"])[IDX + ["model", "auc"]].copy()
    d["w"] = weigh(d)
    rows = []
    for (dataset, rar, model), g in d.groupby(["dataset", "rarity", "model"]):
        agg = g.assign(ws=g.w * g.auc).groupby(RES)[["ws", "w"]].sum()
        r = ctest(agg.ws / agg.w, int(g.fold.max()) + 1)
        rows.append(dict(dataset=dataset, rarity=rar, model=model,
                         score=r["mean"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"]))
    return drop_excluded(pd.DataFrame(rows))


def site_scores(fm):
    """Mean fold AUC per fixed site and model (Pima sites change every repeat)."""
    d = fm[~fm.dataset.isin(SLOT_DATASETS)].dropna(subset=["auc"])
    rows = []
    for (ds, rar, site, model), g in d.groupby(CELL + ["model"]):
        r = ctest(g["auc"], int(g.fold.max()) + 1)
        rows.append(dict(dataset=ds, rarity=rar, site=site, model=model,
                         auc=r["mean"], half=(r["ci_hi"] - r["ci_lo"]) / 2))
    return pd.DataFrame(rows)


def pairwise_difference(fm_ref, fm_fed, pairs):
    """Pooled AUC difference (federated minus reference) per dataset x rarity x pair.

    Reference models (setting A) come from `fm_ref`, federated models (setting FL) from
    `fm_fed`; the two frames may be the same run or different runs. Differences are
    formed per site/repeat/fold, averaged over sites with test-size weights within each
    (repeat, fold), then tested over resamples with the corrected t-test.
    """
    ref = fm_ref[(fm_ref.setting == "A") & fm_ref.model.isin({r for _, r, _ in pairs})]
    fed = fm_fed[(fm_fed.setting == "FL") & fm_fed.model.isin({c for _, _, c in pairs})].assign(setting="FED")
    fm = pd.concat([ref, fed], ignore_index=True)
    if (fm.groupby(IDX).n_test.nunique() > 1).any():
        raise ValueError("Test counts differ between the reference and federated runs.")
    weigh = make_weighter(fm)
    wide = fm.pivot(index=IDX, columns=["setting", "model"], values="auc")

    rows = []
    for _, ref_model, cmp_model in pairs:
        df = pd.DataFrame({"ref": wide[("A", ref_model)], "cmp": wide[("FED", cmp_model)]}).dropna().reset_index()
        df["d"] = df["cmp"] - df["ref"]
        df["w"] = weigh(df)
        for (dataset, rar), g in df.groupby(["dataset", "rarity"]):
            agg = g.assign(wd=g.w * g.d).groupby(RES)[["wd", "w"]].sum()
            r = ctest(agg.wd / agg.w, int(g.fold.max()) + 1)
            rows.append(dict(dataset=dataset, rarity=rar, model=cmp_model, diff=r["mean"], p=r["p"]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Site descriptives (Table 1)
# ----------------------------------------------------------------------------
def site_descriptives():
    """Size and outcome count per site, from the dataset loaders in ../cv_core.py.

    Returns {dataset: [(site, size, outcome_count), ...]}. Sites follow SITE_ORDER
    where given (Heart), else the loader's order; Thyroid (OpenML referral sources)
    is sorted by name.
    Pima has a single pre-split pool because its sites are drawn anew each repeat.
    """
    # FLamby still uses np.NaN, which NumPy 2 removed; restore the alias before it is imported.
    if not hasattr(np, "NaN"):
        np.NaN = np.nan
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
    import cv_core

    out = {}
    for key, _ in SITE_SECTIONS:
        data = cv_core._LOADERS[key]()
        if key == "thyroid":
            names = sorted(data)
        elif key in SITE_ORDER:
            names = sorted(data, key=lambda n: SITE_ORDER[key].index(n) if n in SITE_ORDER[key] else len(SITE_ORDER[key]))
        else:
            names = list(data)
        out[key] = [(n, len(data[n][1]), int(data[n][1].sum())) for n in names]
    pima = cv_core._pima_full()
    out["pima"] = [("Before split", int(pima["n"]), int(pima["ds"].to_pandas()["label"].sum()))]
    return out


# ----------------------------------------------------------------------------
# LaTeX helpers
# ----------------------------------------------------------------------------
def dataset_label(name, names=DATASET_NAMES):
    return names.get(str(name).lower(), str(name).title())


def rarity_key(label):
    """Numeric rarity levels sort before natural prevalence (non-numeric label)."""
    match = re.search(r"\d+(\.\d+)?", str(label))
    return (0, float(match.group())) if match else (1, 0.0)


def _rarity_order(r):
    """Natural first, then numeric levels from high to low (natural, 10%, 2%)."""
    k = rarity_key(r)
    return (k[0] == 0, -k[1], str(r))


def _nat(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


def _tex(s):
    return (str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_")
            .replace("%", r"\%").replace("&", r"\&").replace("#", r"\#"))


def _score_cell(score, half, bold):
    """Score with the CI half-width stacked below it."""
    top = f"{score:.3f}"
    if bold:
        top = rf"\textbf{{{top}}}"
    if np.isfinite(half):
        return rf"\shortstack[r]{{{top}\\{{\tiny $\pm${half:.3f}}}}}"
    return top


def _model_cells(values, models):
    """Cells for one row; `values` maps model -> (score, half) or None. Best model in bold."""
    ok = {m: round(float(v[0]), 3) for m, v in values.items() if v is not None and np.isfinite(v[0])}
    best = max(ok.values()) if ok else None
    return [_score_cell(*values[m], ok[m] == best) if m in ok else MISSING for m in models]


def _diff_cell(diff, p):
    """Difference only. * = two-sided p < ALPHA (unadjusted); italic = negative."""
    if diff is None or not np.isfinite(diff):
        return MISSING
    x = round(float(diff), 3)
    txt = ("$-$" if x < 0 else "") + f"{abs(x):.3f}"
    if x < 0:
        txt = rf"\textit{{{txt}}}"
    if p < ALPHA:
        txt += "*"
    return txt


# ----------------------------------------------------------------------------
# LaTeX tables
# ----------------------------------------------------------------------------
def table_sites(groups):
    """Site descriptives: size, outcome count and prevalence (%). Requires booktabs."""
    rows = []
    for key, title in SITE_SECTIONS + [("pima", "Pima Diabetes")]:
        rows.append(rf"    \multicolumn{{4}}{{l}}{{\textbf{{{_tex(title)}}}}} \\")
        for site, n, k in groups[key]:
            rows.append(rf"        \quad {_tex(site)} & {n} & {k} & {100 * k / n:.1f} \\")
    return "\n".join([r"    \begin{tabular}{lccc}", r"    \toprule",
                      r"     & Size & Outcome Count & Prevalence (\%) \\", r"    \midrule",
                      *rows, r"    \bottomrule", r"    \end{tabular}"])


def table_auc_pooled(scores):
    """Pooled AUC +- CI half-width; rows = dataset x rarity, columns = models.
    Requires booktabs and multirow."""
    models = [m for m in MODEL_ORDER if m in set(scores.model)]
    ncol = 2 + len(models)
    val = {(r.dataset, r.rarity, r.model): (r.score, (r.ci_hi - r.ci_lo) / 2) for r in scores.itertuples()}
    rows = []
    for i, ds in enumerate(sorted(scores.dataset.unique())):
        rars = sorted(scores[scores.dataset == ds].rarity.unique(), key=_rarity_order)
        if i:
            rows.append(rf"\cmidrule(l){{1-{ncol}}}")
        rows.append(rf"\multirow{{{len(rars)}}}{{*}}{{{_tex(dataset_label(ds))}}}")
        for rar in rars:
            cells = _model_cells({m: val.get((ds, rar, m)) for m in models}, models)
            label = "natural" if rarity_key(rar)[0] == 1 else _tex(rar)
            rows.append(" & " + " & ".join([label] + cells) + r" \\")
    header = " & ".join(["Dataset", "Rarity"] + [SHORT[m] for m in models]) + r" \\"
    return "\n".join([r"\begin{tabular}{ll" + "r" * len(models) + "}",
                      r"\toprule", header, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def table_auc_sites(sites):
    """Per-site AUC +- CI half-width; one block per rarity, rows = dataset x site,
    columns = models. Requires booktabs and multirow."""
    models = [m for m in MODEL_ORDER if m in set(sites.model)]
    ncol = 2 + len(models)
    val = {(r.dataset, r.rarity, r.site, r.model): (r.auc, r.half) for r in sites.itertuples()}
    blocks = []
    for rar in sorted(sites.rarity.unique(), key=_rarity_order):
        title = "natural" if rarity_key(rar)[0] == 1 else _tex(rar)
        sub = sites[sites.rarity == rar]
        rows = [rf"\multicolumn{{{ncol}}}{{c}}{{\textbf{{Rarity: {title}}}}} \\", r"\midrule"]
        for i, ds in enumerate(sorted(sub.dataset.unique())):
            names = sorted(sub[sub.dataset == ds].site.unique(), key=_nat)
            if i:
                rows.append(rf"\cmidrule(l){{1-{ncol}}}")
            rows.append(rf"\multirow{{{len(names)}}}{{*}}{{{_tex(dataset_label(ds))}}}")
            for site in names:
                cells = _model_cells({m: val.get((ds, rar, site, m)) for m in models}, models)
                rows.append(" & " + " & ".join([_tex(site)] + cells) + r" \\")
        blocks.append("\n".join(rows))
    header = " & ".join(["Dataset", "Site"] + [SHORT[m] for m in models]) + r" \\"
    return "\n".join([r"\centering\footnotesize\setlength{\tabcolsep}{6pt}",
                      r"\begin{tabular}{ll" + "r" * len(models) + "}",
                      r"\toprule", header, r"\midrule",
                      "\n\\midrule\n".join(blocks),
                      r"\bottomrule", r"\end{tabular}"])


def table_pairwise(pooled, pairs):
    """Pooled AUC difference, federated model minus reference; rows = dataset x pair,
    columns = rarity. Cells without a result are written as ---."""
    rkeys = sorted({rarity_key(r) for r in pooled.rarity})
    rlabel = {k: "Natural" if k[0] == 1 else _tex(next(r for r in pooled.rarity.unique() if rarity_key(r) == k))
              for k in rkeys}
    cell = {(r.dataset, r.model, rarity_key(r.rarity)): _diff_cell(r.diff, r.p) for r in pooled.itertuples()}
    datasets = sorted(pooled.dataset.unique(), key=lambda d: dataset_label(d, PAIRWISE_NAMES))

    rows = []
    for j, ds in enumerate(datasets):
        if j:
            rows.append(r"\hline")
        for i, (label, _, model) in enumerate(pairs):
            first = _tex(dataset_label(ds, PAIRWISE_NAMES)) if i == 0 else ""
            rows.append(" & ".join([first, label] + [cell.get((ds, model, k), MISSING) for k in rkeys]) + r" \\")
    header = "Dataset & Model & " + " & ".join(rlabel[k] for k in rkeys) + r" \\"
    return "\n".join([r"\begin{tabular}{ll" + "r" * len(rkeys) + "}",
                      r"\hline", header, r"\hline", *rows, r"\hline", r"\end{tabular}"])


# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------
def write_table(name, text):
    path = os.path.join(OUT_DIR, name)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")
    print(f"Wrote {path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    fm = load_predictions(ROOT)
    weigh = make_weighter(fm)

    write_table("table_1_sites.tex", table_sites(site_descriptives()))
    write_table("table_2_auc_pooled.tex", table_auc_pooled(pooled_scores(fm, weigh)))
    write_table("table_3_auc_all.tex", table_auc_sites(site_scores(fm)))

    # Pairwise comparisons
    partner = load_predictions(PARTNER_ROOT)
    write_table("table_4_tabpfn_fed_pairwise_supp.tex",
                table_pairwise(pairwise_difference(fm, partner, PAIRS_TABPFN), PAIRS_TABPFN))
    write_table("tabpfn_fed_pairwise.tex",
                table_pairwise(pairwise_difference(fm, fm, PAIRS_TABPFN), PAIRS_TABPFN))
    write_table("lr_fed_pairwise.tex",
                table_pairwise(pairwise_difference(fm, fm, PAIRS_LOCAL_LR), PAIRS_LOCAL_LR))


if __name__ == "__main__":
    main()