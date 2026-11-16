"""CV configuration, data preparation, preprocessing, and fold-level models.

This module does not write prediction files.

Preprocessing method (identical for every dataset):
  * Stored datasets are "collapsed": each categorical feature is one column
    (thyroid: original string labels; heart/brca: integer codes, 0 = reference).
  * TabPFN: collapsed data, categoricals as ordinal codes.
  * LR / FedAvg LR: one-hot (reference dropped), everything standardized.
  * XGB / federated XGB: one-hot (reference dropped), no scaling.
"""
import multiprocessing as mp
import os
import queue
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
import xgboost as xgb
from xgboost import collective
from xgboost.tracker import RabitTracker

warnings.filterwarnings("ignore", message=".*Series.__getitem__ treating keys as positions.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*mismatched devices.*", category=UserWarning)

# Configuration
DATASETS = ["thyroid", "heart", "brca", "pima"]
N_SPLITS, N_REPEATS = 5, 10
RARITY_LEVELS = [None, 0.10, 0.02]
RARITY_PARTNERS = True      # Reduce prevalence of partner sites in federated settings
SEED = 0
OUT_ROOT = "results_CV"
SKIP_EXISTING = False
REQUIRE_CUDA = False
XGB_ON_GPU = False                 # Focal XGB only; collective workers use CPU.
USE_TABPFN = False
EXCLUDED_FOCAL = {"brca": ["Europe", "Canada"]}
BRCA_HORIZON_DAYS = 3 * 365.25    # death-within-horizon target; assumes times in days
PIMA_N_SITES, PIMA_ALPHA = 4, 1.0
# Integer-valued numeric columns with CAT_MIN_LEVELS..CAT_MAX_LEVELS distinct values are categorical.
# Binary columns (e.g. already one-hot encoded) stay numeric and are not encoded again.
CAT_MIN_LEVELS, CAT_MAX_LEVELS = 3, 10
# One-hot encoding drops the first (sorted) level of each categorical
ONEHOT_DROP_FIRST = True

# Both LR models use L2, an unpenalized intercept, and the same class weighting.
LR_C = 0.05
LR_BALANCED = True
LR_MAX_ITER = 5000
LR_ROUNDS, LR_EPOCHS, LR_BATCH, LR_ETA = 50, 5, 32, 0.05

# Both XGB models use these learning parameters and the same number of trees.
XGB_ROUNDS = 100
XGB_PARAMS = dict(
    objective="binary:logistic", eval_metric="logloss", tree_method="hist",
    max_depth=6, learning_rate=0.3, min_child_weight=1,
    reg_lambda=1.0, reg_alpha=0.0, subsample=1.0,
    colsample_bytree=1.0, max_bin=256, base_score=0.5,
)
FED_XGB_TIMEOUT = 600
A, FL = "A_target", "FL_target+partners"
_PIMA, _PIMA_SETS = {}, {}
_SITE_CACHE = {}

# Dataset schemas
HEART_SITES = ["Cleveland", "Hungary", "Switzerland", "VA Long Beach"]
HEART_COLS = ["age", "sex", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak",
              "cp_2", "cp_3", "cp_4", "restecg_1", "restecg_2"]
# One-hot blocks (reference level dropped) that are collapsed into one column each.
HEART_GROUPS = {"cp": ["cp_2", "cp_3", "cp_4"],
                "restecg": ["restecg_1", "restecg_2"]}
BRCA_SITES = ["USA Northeast", "USA South", "USA West", "USA Midwest", "Europe", "Canada"]
BRCA_COLS = [
    'age_at_index',
    'ethnicity_not hispanic or latino',
    'ethnicity_not reported',
    'race_asian',
    'race_black or african american',
    'race_not reported',
    'race_white',
    'ajcc_pathologic_m_MX',
    'ajcc_pathologic_n_N0 (i-)',
    'ajcc_pathologic_n_N1',
    'ajcc_pathologic_n_N1a',
    'ajcc_pathologic_n_N2',
    'ajcc_pathologic_n_N2a',
    'ajcc_pathologic_stage_Stage IA',
    'ajcc_pathologic_stage_Stage IIA',
    'ajcc_pathologic_stage_Stage IIB',
    'ajcc_pathologic_stage_Stage IIIA',
    'ajcc_pathologic_stage_Stage IIIC',
    'ajcc_pathologic_t_T1c',
    'ajcc_pathologic_t_T2',
    'ajcc_pathologic_t_T3',
    'ajcc_staging_system_edition_5th',
    'ajcc_staging_system_edition_6th',
    'ajcc_staging_system_edition_7th',
    'icd_10_code_C50.9',
    'morphology_8500/3',
    'morphology_8520/3',
    'primary_diagnosis_Infiltrating duct carcinoma, NOS',
    'primary_diagnosis_Lobular carcinoma, NOS',
    'prior_malignancy_yes',
    'synchronous_malignancy_Not Reported',
    'treatment_or_therapy_not reported',
    'treatment_or_therapy_yes',
    'tumor_stage_stage i',
    'tumor_stage_stage ia',
    'tumor_stage_stage iia',
    'tumor_stage_stage iib',
    'tumor_stage_stage iiia',
    'tumor_stage_stage iiic',
]
BRCA_PREFIXES = ["ethnicity", "race", "ajcc_pathologic_m", "ajcc_pathologic_n",
                 "ajcc_pathologic_stage", "ajcc_pathologic_t", "ajcc_staging_system_edition",
                 "icd_10_code", "morphology", "primary_diagnosis",
                 "prior_malignancy", "synchronous_malignancy",
                 "treatment_or_therapy", "tumor_stage"]
BRCA_GROUPS = {p: [c for c in BRCA_COLS if c.startswith(p + "_")] for p in BRCA_PREFIXES}
assert sum(len(v) for v in BRCA_GROUPS.values()) == len(BRCA_COLS) - 1


def config_snapshot():
    """Return the experiment settings saved alongside predictions."""
    keys = [
        "DATASETS", "N_SPLITS", "N_REPEATS", "RARITY_LEVELS", "RARITY_PARTNERS" "SEED",
        "OUT_ROOT", "SKIP_EXISTING", "REQUIRE_CUDA", "XGB_ON_GPU", "USE_TABPFN",
        "EXCLUDED_FOCAL", "BRCA_HORIZON_DAYS", "PIMA_N_SITES",
        "PIMA_ALPHA", "CAT_MIN_LEVELS", "CAT_MAX_LEVELS", "ONEHOT_DROP_FIRST",
        "LR_C", "LR_BALANCED",
        "LR_MAX_ITER", "LR_ROUNDS", "LR_EPOCHS", "LR_BATCH", "LR_ETA",
        "XGB_ROUNDS", "XGB_PARAMS", "FED_XGB_TIMEOUT",
    ]
    return {key: globals()[key] for key in keys}


def resolve_devices():
    """Select the TabPFN and focal XGB devices; enforce REQUIRE_CUDA."""
    import torch
    if torch.cuda.is_available():
        device = "cuda"
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    elif REQUIRE_CUDA:
        raise RuntimeError("CUDA is unavailable. Set REQUIRE_CUDA = False to use CPU.")
    else:
        device = "cpu"
        print("CUDA unavailable; using CPU.")
    return device, device if XGB_ON_GPU else "cpu"


def empty_gpu_cache(device):
    """Release unused PyTorch CUDA allocations after a fold."""
    if device == "cuda":
        import torch
        torch.cuda.empty_cache()


# Data and deterministic sampling

def split_seed(t_idx, repeat):
    """Return a split seed shared across rarities and models."""
    return SEED + 1000 * t_idx + repeat


def fold_seed(r_idx, t_idx, repeat, fold):
    """Return a training seed determined by rarity, site, repeat, and fold."""
    return SEED + 1_000_000 * r_idx + 10_000 * t_idx + 100 * repeat + fold


def rlabel(p):
    """Format a rarity level for metadata and filenames."""
    return "natural" if p is None else f"{p:.0%}"


def pred_path(pred_dir, label, site=None):
    """Return a prediction path, optionally grouped by focal site."""
    name = label if site is None else f"{label}_{site}"
    safe = name.replace("%", "pct").replace("/", "-").replace(" ", "_")
    return os.path.join(pred_dir, f"{safe}.csv.gz")


def _flamby_arrays(ds):
    """Return full (X, y) numpy arrays from a FLamby dataset."""
    X, y = next(iter(DataLoader(ds, batch_size=len(ds))))
    return X.detach().cpu().numpy().astype(np.float32), y.detach().cpu().numpy()


def collapse_onehot(df, groups):
    """Collapse reference-dropped one-hot groups into one integer column each.

    Code 0 = all zeros (the reference level); code j = the j-th column of the group.
    """
    df = df.copy()
    for name, cols in groups.items():
        block = df[cols].to_numpy()
        assert (block.sum(axis=1) <= 1).all(), f"{name}: row with several active levels"
        df[name] = np.where(block.sum(axis=1) == 0, 0, block.argmax(axis=1) + 1).astype(int)
    return df.drop(columns=[c for cols in groups.values() for c in cols])


def collapse_heart(df):
    """Collapse FLamby heart's cp and restecg one-hot groups."""
    return collapse_onehot(df, HEART_GROUPS)


def collapse_brca(df):
    """Collapse FLamby BRCA's 14 one-hot groups."""
    return collapse_onehot(df, BRCA_GROUPS)


def _load_thyroid():
    """Thyroid (OpenML 38), split by referral source.

    Categorical columns stay as string labels (NaN kept)
    """
    X, y = fetch_openml(data_id=38, as_frame=True, return_X_y=True)
    site = X.pop("referral_source")
    # Drop TBG because it's always missing
    X = X.drop(columns=["TBG", "TBG_measured"], errors="ignore")

    categorical = list(X.select_dtypes(exclude="number").columns)
    numeric = [c for c in X.columns if c not in categorical]
    X = X.astype({c: "string" for c in categorical})
    X = X.astype({c: np.float32 for c in numeric})
    y = (y == "sick").astype(int)

    return {name: (X[site == name].reset_index(drop=True),
                   y[site == name].reset_index(drop=True))
            for name in site.unique()}


def _load_heart():
    """FLamby Heart Disease; unnormalized, one-hot groups collapsed."""
    from flamby.datasets.fed_heart_disease import FedHeartDisease
    data = {}
    for c, name in enumerate(HEART_SITES):
        Xs, ys = [], []
        for train in (True, False):
            ds = FedHeartDisease(center=c, train=train, pooled=False, normalize=False)
            X, y = _flamby_arrays(ds)
            Xs.append(X)
            ys.append(y.ravel().astype(int))
        data[name] = (collapse_heart(pd.DataFrame(np.vstack(Xs), columns=HEART_COLS)),
                      pd.Series(np.concatenate(ys), name="target"))
    return data


def _load_brca():
    """FLamby TCGA-BRCA, one-hot groups collapsed; target is death within BRCA_HORIZON_DAYS.

    Patients censored before the horizon are dropped.
    """
    from flamby.datasets.fed_tcga_brca import FedTcgaBrca, NUM_CLIENTS
    assert NUM_CLIENTS == len(BRCA_SITES)
    data = {}
    for c, name in enumerate(BRCA_SITES):
        Xs, ys = [], []
        for train in (True, False):
            X, y = _flamby_arrays(FedTcgaBrca(center=c, train=train, pooled=False))
            Xs.append(X)
            ys.append(y.reshape(len(y), -1))
        X, y = np.vstack(Xs), np.vstack(ys)
        event, t = y[:, 0].astype(int), y[:, 1].astype(float)
        keep = ~((event == 0) & (t < BRCA_HORIZON_DAYS))
        target = ((event == 1) & (t <= BRCA_HORIZON_DAYS)).astype(int)
        data[name] = (collapse_brca(pd.DataFrame(X[keep], columns=BRCA_COLS)),
                      pd.Series(target[keep], name="target"))
    return data


_LOADERS = {"thyroid": _load_thyroid, "heart": _load_heart, "brca": _load_brca}


def _pima_full():
    """Cache Pima with binary labels and original row identifiers."""
    if not _PIMA:
        from datasets import Dataset
        X, y = fetch_openml(data_id=37, as_frame=True, return_X_y=True)
        df = X.reset_index(drop=True).copy()
        df["label"] = (y == "tested_positive").astype(int).to_numpy()
        df["_row"] = np.arange(len(df))
        _PIMA.update(n=len(df), ds=Dataset.from_pandas(df, preserve_index=False))
    return _PIMA


def pima_sets(repeat):
    """Return a repeat's Dirichlet sites with original row IDs as indices."""
    if repeat not in _PIMA_SETS:
        from flwr_datasets.partitioner import DirichletPartitioner
        part = DirichletPartitioner(
            num_partitions=PIMA_N_SITES, partition_by="label", alpha=PIMA_ALPHA,
            min_partition_size=10, self_balancing=False, shuffle=True, seed=SEED + repeat,
        )
        part.dataset = _pima_full()["ds"]
        sets = {}
        for i in range(PIMA_N_SITES):
            frame = part.load_partition(i).to_pandas()
            y = frame.pop("label").to_numpy().astype(int)
            frame.index = frame.pop("_row").to_numpy()
            sets[f"site{i}"] = (frame, y)
        _PIMA_SETS[repeat] = sets
    return _PIMA_SETS[repeat]


def load_sets(dataset, repeat=0):
    """Load site data; only Pima's partition changes between repeats."""
    if dataset == "pima":
        return pima_sets(repeat)
    if dataset not in _LOADERS:
        raise ValueError(f"Unknown dataset: {dataset}")
    if dataset not in _SITE_CACHE:
        _SITE_CACHE[dataset] = {
            site: (X.reset_index(drop=True), np.asarray(y).ravel().astype(int))
            for site, (X, y) in _LOADERS[dataset]().items()}
    return _SITE_CACHE[dataset]


def _is_categorical(columns):
    """Return True for non-numeric columns or integer-valued ones with few distinct levels.

    `columns` holds the same feature from every site, so the decision is shared.
    Binary numeric columns (such as existing one-hot indicators) are not categorical.
    """
    values = pd.concat(columns, ignore_index=True)
    if not (pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)):
        return True
    values = values.dropna().astype(float)
    return bool(np.isfinite(values).all() and (values == values.round()).all()
                and CAT_MIN_LEVELS <= values.nunique() <= CAT_MAX_LEVELS)


def detect_cat_cols(sets):
    """Return the feature columns treated as categorical across all sites."""
    columns = next(iter(sets.values()))[0].columns
    return [c for c in columns if _is_categorical([X[c] for X, _ in sets.values()])]


def category_labels(column):
    """Convert a categorical column to string labels; 1, 1.0 and True all become "1"."""
    if pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
        return column.astype(float).round().astype("Int64").astype("string")
    return column.astype("string")


def make_splits(t_idx, repeat, y):
    """Create reproducible stratified folds before any rarity subsampling."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                        random_state=split_seed(t_idx, repeat))
    return list(cv.split(np.zeros(len(y)), y))


def rarify(X, y, p, rng):
    """Reduce positive rows toward prevalence p; retain all negative rows."""
    y = np.asarray(y).ravel()
    if p is None:
        return X.reset_index(drop=True), y
    if not 0 < p < 1:
        raise ValueError("Rarity must lie strictly between zero and one.")
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(neg) == 0:
        return X.iloc[[]].reset_index(drop=True), y[[]]
    n_keep = max(1, int(round(p * len(neg) / (1 - p))))
    if len(pos) > n_keep:
        pos = rng.choice(pos, size=n_keep, replace=False)
    idx = np.sort(np.concatenate([pos, neg]))
    return X.iloc[idx].reset_index(drop=True), y[idx]




def build_partners(sets, others, columns, p, base_seed):
    """Subsample each eligible partner using its own deterministic RNG stream."""
    site_list, clients = list(sets), []
    for site in others:
        X, y = sets[site]
        y = np.asarray(y).ravel()
        rng = np.random.default_rng([base_seed, site_list.index(site) + 1])
        if RARITY_PARTNERS:
            Xr, yr = rarify(X[columns], y, p, rng)
            if len(yr):
                clients.append((Xr, yr))
        else:
            clients.append((X[columns], y))
    return clients


def prepare_fold(sets, target, tr, te, p, seed):
    """Subsample focal training rows and partners; leave focal test rows unchanged."""
    X, y = sets[target]
    y = np.asarray(y).ravel()
    X_tr, y_tr = rarify(X.iloc[tr], y[tr], p, np.random.default_rng(seed))
    partners = build_partners(sets, [s for s in sets if s != target], list(X.columns), p, seed)
    return X_tr, y_tr, partners, X.iloc[te].reset_index(drop=True), y[te]


# Eligibility and validation

def eligibility_table(dataset, sets, repeat=None):
    """Describe focal-site eligibility at each rarity, optionally for one repeat."""
    excluded = set(EXCLUDED_FOCAL.get(dataset, []))
    missing = excluded.difference(sets)
    if missing:
        raise KeyError(f"Excluded focal sites not found: {sorted(missing)}")
    rows = []
    for site, (_, y) in sets.items():
        y = np.asarray(y).ravel()
        n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
        prev = n_pos / len(y) if len(y) else 0.0
        for p in RARITY_LEVELS:
            reason = ""
            if site in excluded:
                reason = "excluded_from_CV (partner only)"
            elif min(n_pos, n_neg) < N_SPLITS:
                reason = f"fewer than {N_SPLITS} cases in a class"
            elif p is not None and p >= prev:
                reason = "rarity level >= site's natural share"
            row = dict(dataset=dataset, site=site, rarity=rlabel(p), n=len(y),
                       n_pos=n_pos, n_neg=n_neg, prevalence=round(prev, 4),
                       eligible=not reason, reason=reason)
            if repeat is not None:
                row["repeat"] = repeat
            rows.append(row)
    return pd.DataFrame(rows)


def check_site_splits(name, t_idx, repeat, y):
    """Validate reproducibility, disjoint folds, coverage, and both test classes."""
    splits = make_splits(t_idx, repeat, y)
    again = make_splits(t_idx, repeat, y)
    assert len(splits) == N_SPLITS
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(splits, again)), name
    test_ids = np.concatenate([te for _, te in splits])
    assert np.array_equal(np.sort(test_ids), np.arange(len(y))), name
    for tr, te in splits:
        assert not np.intersect1d(tr, te).size, f"{name}: train/test overlap"
        assert len(np.unique(y[tr])) == len(np.unique(y[te])) == 2, f"{name}: missing class"


def sanity_checks(sets, elig, repeat, expected_rows=None):
    """Validate site schemas, labels, folds, and optional whole-dataset row coverage."""
    columns = [tuple(X.columns) for X, _ in sets.values()]
    assert len(set(columns)) == 1, "Sites have different feature columns"
    for site, (X, y) in sets.items():
        assert X.columns.is_unique and len(X) == len(y), f"{site}: invalid feature schema"
        assert np.isin(y, [0, 1]).all(), f"{site}: labels must be zero or one"
    if expected_rows is not None:
        ids = np.concatenate([X.index.to_numpy() for X, _ in sets.values()])
        assert np.array_equal(np.sort(ids), np.arange(expected_rows)), "Invalid partition coverage"
    rows = elig[elig.eligible]
    if "repeat" in rows.columns:
        rows = rows[rows.repeat == repeat]
    site_list = list(sets)
    for site in rows.site.unique():
        check_site_splits(f"{site} repeat {repeat}", site_list.index(site), repeat,
                          np.asarray(sets[site][1]).ravel())


# Training-only preprocessing

class FedPre:
    """Fit shared feature mappings from client statistics, without pooling rows.

    Categorical columns (see detect_cat_cols) are one-hot encoded; the rest are numeric.
    With scale=True, ALL output columns (numeric and one-hot) are standardized with
    training-client statistics; missing values (NaN numerics, missing categoricals)
    are excluded from the statistics and become zero after standardization.
    With scale=False, numeric values remain unchanged (NaNs kept) and one-hot
    columns are plain 0/1; missing and unseen categorical levels produce zeros.
    With drop_first=True, the first (sorted) level of each categorical is not
    encoded, so it is the all-zero reference.

    transform() gives the one-hot layout used by LR and XGB. ordinal() keeps the
    collapsed layout (one column per feature, categoricals as integer codes) for TabPFN.
    """
    def __init__(self, client_Xs, columns, cat_cols=(), scale=True, drop_first=False):
        self.scale = scale
        self.drop_first = drop_first
        self.columns = list(columns)
        self.cat = [c for c in columns if c in cat_cols]
        self.num = [c for c in columns if c not in self.cat]
        levels = {c: set() for c in self.cat}
        for X in client_Xs:                      # round 1: collect levels
            for c in self.cat:
                levels[c].update(category_labels(X[c]).dropna().unique())
        self.levels = {c: np.array(sorted(values)) for c, values in levels.items()}
        if scale:                                # round 2: statistics of the final features
            n = s = ss = 0.0
            for X in client_Xs:
                v = self._features(X, nan_missing=True)
                mask = ~np.isnan(v)
                n = n + mask.sum(axis=0)
                s = s + np.where(mask, v, 0.0).sum(axis=0)
                ss = ss + np.where(mask, v * v, 0.0).sum(axis=0)
            self.mean = s / np.maximum(n, 1)
            self.std = np.sqrt(np.maximum(ss / np.maximum(n, 1) - self.mean ** 2, 0))
            self.std[self.std < 1e-8] = 1.0

    def _features(self, X, nan_missing):
        """Numeric columns followed by one-hot blocks; optionally NaN for missing categoricals."""
        parts = [X[self.num].to_numpy(dtype=float, na_value=np.nan)]
        for c in self.cat:
            levels = self.levels[c][1:] if self.drop_first else self.levels[c]
            col = category_labels(X[c]).to_numpy(na_value=None)
            block = (col[:, None] == levels[None, :]).astype(float)
            if nan_missing:
                block[np.array([v is None for v in col], dtype=bool)] = np.nan
            parts.append(block)
        return np.hstack(parts)

    def transform(self, X):
        """Apply the fitted training mapping without learning from these rows."""
        v = self._features(X, nan_missing=self.scale)
        if self.scale:
            v = (v - self.mean) / self.std
            v = np.where(np.isnan(v), 0.0, v)
        return v

    def ordinal(self, X):
        """Return X in the original column order with categoricals as integer codes.

        Codes are positions in the fitted level list; missing and unseen values
        become NaN. Numeric columns are unchanged.
        """
        out = X[self.columns].copy()
        for c in self.cat:
            codes = {level: i for i, level in enumerate(self.levels[c])}
            labels = category_labels(X[c]).to_numpy(na_value=None)
            out[c] = np.array([codes.get(v, np.nan) for v in labels], dtype=float)
        return out.astype(float)


# Model-specific fitting

def lr_class_weights(y_list):
    """Compute class weights from client label counts using sklearn's balanced rule."""
    counts = sum((np.bincount(np.asarray(y, dtype=int), minlength=2) for y in y_list),
                 np.zeros(2, dtype=int))
    if not LR_BALANCED:
        return np.ones(2)
    present = counts > 0
    weights = np.ones(2)
    weights[present] = counts.sum() / (present.sum() * counts[present])
    return weights


def lr_predict(X_tr, y_tr, X_te, seed):
    """Fit L2 logistic regression on preprocessed focal training data."""
    weights = lr_class_weights([y_tr])
    model = LogisticRegression(C=LR_C, penalty="l2", solver="lbfgs",
                               class_weight=dict(enumerate(weights)),
                               fit_intercept=True, max_iter=LR_MAX_ITER, random_state=seed)
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_te)[:, 1]


def xgb_params(seed, device):
    """Return common booster parameters with an explicit seed and compute device."""
    return dict(XGB_PARAMS, seed=seed, nthread=1, device=device, verbosity=0)


def xgb_predict(X_tr, y_tr, X_te, seed, device):
    """Fit focal XGBoost using the shared booster parameters."""
    model = xgb.XGBClassifier(n_estimators=XGB_ROUNDS, n_jobs=1, **xgb_params(seed, device))
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_te)[:, 1]


def tabpfn_predict(X_tr, y_tr, X_te, cat_cols, seed, device):
    """Fit TabPFN on the collapsed data, without external scaling.

    Categorical columns are passed as integer codes (levels from the focal training
    rows; missing and unseen values are NaN) and flagged via categorical_features_indices.
    """
    from tabpfn import TabPFNClassifier
    columns = list(X_tr.columns)
    pre = FedPre([X_tr], columns, cat_cols, scale=False)
    cat_indices = [i for i, c in enumerate(columns) if c in pre.cat]
    model = TabPFNClassifier(device=device, random_state=seed,
                            categorical_features_indices=cat_indices)
    model.fit(pre.ordinal(X_tr), y_tr)
    return model.predict_proba(pre.ordinal(X_te))[:, 1]


def local_sgd(X, y, w, b, lam, class_weights, rng):
    """Run minibatch logistic SGD with L2 on coefficients, not the intercept."""
    w = w.copy()
    batch_size = len(y) if LR_BATCH is None else LR_BATCH
    sample_weights = class_weights[np.asarray(y, dtype=int)]
    for _ in range(LR_EPOCHS):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            idx = order[start:start + batch_size]
            error = sample_weights[idx] * (expit(X[idx] @ w + b) - y[idx])
            w -= LR_ETA * (X[idx].T @ error / len(idx) + lam * w)
            b -= LR_ETA * error.mean()
    return w, b


def fedavg_lr(X_list, y_list, X_te, seed):
    """Average client LR updates by sample count using a shared regularized objective."""
    sizes = np.array([len(y) for y in y_list], dtype=float)
    lam = 1.0 / (LR_C * sizes.sum())
    weights = lr_class_weights(y_list)
    w, b = np.zeros(X_list[0].shape[1]), 0.0
    for rnd in range(LR_ROUNDS):
        local = [local_sgd(X, y, w, b, lam, weights,
                           np.random.default_rng([seed, 777, rnd, k]))
                 for k, (X, y) in enumerate(zip(X_list, y_list))]
        w = np.average([value[0] for value in local], axis=0, weights=sizes)
        b = float(np.average([value[1] for value in local], weights=sizes))
    return expit(X_te @ w + b)


def _collective_worker(client_id, X, y, params, num_rounds, tracker_args, timeout, result_queue):
    """Train one local DMatrix in the collective group and report the shared booster."""
    try:
        args = dict(tracker_args, dmlc_task_id=f"{client_id:08d}",
                    dmlc_timeout=timeout)
        with collective.CommunicatorContext(**args):
            data = xgb.DMatrix(X, label=y, nthread=1)
            booster = xgb.train(params, data, num_boost_round=num_rounds)
        raw = bytes(booster.save_raw(raw_format="ubj")) if client_id == 0 else None
        result_queue.put((client_id, raw, None))
    except BaseException:
        result_queue.put((client_id, None, traceback.format_exc()))


def federated_xgb(X_list, y_list, X_te, seed):
    """Train one histogram booster across separate client processes using collectives.

    Clients share histogram statistics rather than concatenated training matrices.
    CPU workers avoid assigning several processes to the same CUDA device. The
    parent loads the shared model and predicts outside the collective context.
    Worker failures and timeouts terminate the remaining processes.
    """
    if tuple(int(v) for v in xgb.__version__.split(".")[:2]) < (3, 0):
        raise RuntimeError("Collective XGBoost requires xgboost >= 3.0.")
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    tracker = RabitTracker(n_workers=len(X_list), host_ip="127.0.0.1",
                           sortby="task", timeout=FED_XGB_TIMEOUT)
    processes, raw = [], None
    deadline = time.monotonic() + FED_XGB_TIMEOUT
    try:
        tracker.start()
        args = tracker.worker_args()
        for client_id, (X, y) in enumerate(zip(X_list, y_list)):
            process = ctx.Process(target=_collective_worker,
                                  args=(client_id, X, y, xgb_params(seed, "cpu"),
                                        XGB_ROUNDS, args, FED_XGB_TIMEOUT, result_queue))
            process.start()
            processes.append(process)
        for _ in processes:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                client_id, model_bytes, error = result_queue.get(timeout=remaining)
            except queue.Empty as exc:
                raise TimeoutError("Collective XGBoost timed out; check worker logs.") from exc
            if error:
                raise RuntimeError(f"Collective XGBoost client {client_id} failed:\n{error}")
            if model_bytes is not None:
                raw = model_bytes
        for process in processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
            if process.is_alive():
                raise TimeoutError("Collective XGBoost worker did not exit.")
            if process.exitcode != 0:
                raise RuntimeError(f"Collective XGBoost worker exit code: {process.exitcode}")
        tracker.wait_for(timeout=max(1, int(deadline - time.monotonic())))
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join()
        result_queue.close()
    if raw is None:
        raise RuntimeError("Collective XGBoost returned no model.")
    booster = xgb.Booster()
    booster.load_model(bytearray(raw))
    return booster.predict(xgb.DMatrix(X_te, nthread=1))


def prediction_result(setting, model, proba, clients):
    """Attach training-population metadata to one model's predictions."""
    return dict(setting=setting, model=model, proba=np.asarray(proba, dtype="float64"),
                n_train=sum(len(y) for _, y in clients),
                n_pos_train=sum(int(np.sum(y)) for _, y in clients), n_clients=len(clients))


def fit_predict_fold(X_tr, y_tr, partners, X_te, columns, cat_cols, base_seed, device, xgb_device):
    """Predict one focal test fold with focal-only and partner-assisted models.

    Focal-only models are LR, XGB, and optionally TabPFN. If partners are available,
    FedAvg LR and collective XGB use the focal training data plus those partners.
    All datasets are stored collapsed. TabPFN uses the collapsed columns with ordinal
    categorical codes, LR uses one-hot with everything standardized, and XGB uses
    one-hot without scaling. Each preprocessing mapping is fitted only on its model's
    training clients.
    """
    focal = [(X_tr, y_tr)]
    results = []
    pre_lr = FedPre([X_tr], columns, cat_cols, scale=True, drop_first=ONEHOT_DROP_FIRST)
    results.append(prediction_result(A, "lr", lr_predict(
        pre_lr.transform(X_tr), y_tr, pre_lr.transform(X_te), base_seed), focal))
    pre_xgb = FedPre([X_tr], columns, cat_cols, scale=False, drop_first=ONEHOT_DROP_FIRST)
    results.append(prediction_result(A, "xgb", xgb_predict(
        pre_xgb.transform(X_tr), y_tr, pre_xgb.transform(X_te), base_seed, xgb_device), focal))
    if USE_TABPFN:
        results.append(prediction_result(A, "tabpfn", tabpfn_predict(
            X_tr[columns], y_tr, X_te[columns], cat_cols, base_seed, device), focal))
    if partners:
        clients = focal + partners
        Xs, ys = zip(*clients)
        pre_lr = FedPre(Xs, columns, cat_cols, scale=True, drop_first=ONEHOT_DROP_FIRST)
        results.append(prediction_result(FL, "fedavg_lr", fedavg_lr(
            [pre_lr.transform(X) for X in Xs], ys, pre_lr.transform(X_te), base_seed), clients))
        pre_xgb = FedPre(Xs, columns, cat_cols, scale=False, drop_first=ONEHOT_DROP_FIRST)
        results.append(prediction_result(FL, "fed_xgb", federated_xgb(
            [pre_xgb.transform(X) for X in Xs], ys, pre_xgb.transform(X_te), base_seed), clients))
    return results