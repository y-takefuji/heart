import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.cluster import FeatureAgglomeration
from scipy.stats import spearmanr, t
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings('ignore')

# ------------------------------------------------------------
# Configuration
# NOTE: no scaling, normalization, or transformation is applied anywhere.
# All models use DEFAULT hyperparameters (RF: 100 trees; XGB: library defaults).
# Only random_state is set, for reproducibility.
# ------------------------------------------------------------
BASE_SEED = 42
N_SAMPLE = 7000              # randomly selected instances (original data: 70,000)
N_SEEDS = 5                  # repeated seeds / CV splits
N_SPLITS = 5                 # 5-fold CV
TOP_K = 7                    # main cut-off (top 7 -> top 6)
ALT_K = [5, 7, 9]            # alternative cut-offs for the ranking analysis
N_SHAP = 100                 # randomly selected held-out instances explained per fold
                             # (same 100 instances before and after top-feature removal)
CLEAN_DATA = False           # optional data-quality analysis (off by default: raw data used as is)
METHODS = ['RF', 'RF-SHAP', 'XGB', 'XGB-SHAP', 'FA', 'HVGS', 'Spearman']

# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------
def sig3(x):
    """Format a number to 3 significant digits."""
    return float(f"{x:.3g}")

def mean_ci95(values):
    """Mean and 95% CI (t-distribution) of a list of values."""
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    if len(values) < 2:
        return mean, mean, mean
    sem = values.std(ddof=1) / np.sqrt(len(values))
    h = sem * t.ppf(0.975, df=len(values) - 1)
    return mean, mean - h, mean + h

def exact_position_rate(topk, topk_minus1):
    """
    Exact position rate: compare ranks 2..k of the original list
    with ranks 1..k-1 of the list re-derived after removing the top feature.
    """
    original = topk[1:]
    n = len(topk_minus1)
    matches = sum(a == b for a, b in zip(original, topk_minus1))
    return matches / n

def rank_correlation(full_rank, reduced_rank):
    """
    Spearman rank correlation among variables retained in both rankings.
    full_rank: ordered best->worst with the top feature already excluded.
    reduced_rank: ordered best->worst after re-fit.
    """
    common = [f for f in full_rank if f in reduced_rank]
    if len(common) < 3:
        return np.nan
    r1 = [full_rank.index(f) for f in common]
    r2 = [reduced_rank.index(f) for f in common]
    return spearmanr(r1, r2)[0]

def shap_importance_from_values(shap_values):
    """Handle different SHAP output formats and return mean |SHAP|."""
    if isinstance(shap_values, list):
        return np.abs(shap_values[1]).mean(axis=0)
    elif len(np.shape(shap_values)) == 3:
        return np.abs(shap_values[:, :, 1]).mean(axis=0)
    else:
        return np.abs(shap_values).mean(axis=0)

# ------------------------------------------------------------
# Importance functions: each returns a Series of scores (higher = more important)
# computed on TRAINING data only, on the raw values, with default hyperparameters
# ------------------------------------------------------------
def importance_rf(X_tr, y_tr, X_ev, seed):
    m = RandomForestClassifier(random_state=seed)
    m.fit(X_tr, y_tr)
    return pd.Series(m.feature_importances_, index=X_tr.columns)

def importance_rf_shap(X_tr, y_tr, X_ev, seed):
    m = RandomForestClassifier(random_state=seed)
    m.fit(X_tr, y_tr)
    explainer = shap.TreeExplainer(m)
    sv = explainer.shap_values(X_ev)           # same 100 held-out instances before/after removal
    return pd.Series(shap_importance_from_values(sv), index=X_tr.columns)

def importance_xgb(X_tr, y_tr, X_ev, seed):
    m = xgb.XGBClassifier(random_state=seed)
    m.fit(X_tr, y_tr)
    return pd.Series(m.feature_importances_, index=X_tr.columns)

def importance_xgb_shap(X_tr, y_tr, X_ev, seed):
    m = xgb.XGBClassifier(random_state=seed)
    m.fit(X_tr, y_tr)
    explainer = shap.TreeExplainer(m)
    sv = explainer.shap_values(X_ev)
    return pd.Series(shap_importance_from_values(sv), index=X_tr.columns)

def importance_fa(X_tr, y_tr, X_ev, seed, variance_weight=0.8, distance_weight=0.2):
    """
    Feature agglomeration used as a variable-ranking method (raw values, no scaling):
    cluster the variables, take the highest-variance variable of each cluster
    as its representative, and order by variance.
    Representatives rank above non-representatives so a full ranking exists.
    """
    Xf = X_tr
    n_feat = Xf.shape[1]
    variances = Xf.var()
    orig_var = variances.sum()

    best_score, best_n = -np.inf, n_feat
    for n_clusters in range(2, n_feat + 1):
        fa = FeatureAgglomeration(n_clusters=n_clusters, linkage='average')
        Xt = fa.fit_transform(Xf)
        var_score = pd.DataFrame(Xt).var().sum() / orig_var
        dist_score = n_clusters / n_feat
        combined = variance_weight * var_score + distance_weight * dist_score
        if combined > best_score:
            best_score, best_n = combined, n_clusters

    fa = FeatureAgglomeration(n_clusters=best_n, linkage='average')
    fa.fit(Xf)
    labels = fa.labels_
    reps = []
    for cid in range(best_n):
        members = Xf.columns[labels == cid]
        if len(members) > 0:
            reps.append(variances[members].idxmax())

    scores = pd.Series(0.0, index=Xf.columns)
    rest = [c for c in Xf.columns if c not in reps]
    scores[reps] = variances[reps] + variances.max() + 1.0
    scores[rest] = variances[rest]
    return scores

def importance_hvgs(X_tr, y_tr, X_ev, seed):
    """Variance-based (dispersion) screen on raw values."""
    return X_tr.var()

def importance_spearman(X_tr, y_tr, X_ev, seed):
    scores = {}
    for col in X_tr.columns:
        corr, _ = spearmanr(X_tr[col], y_tr)
        scores[col] = abs(corr) if not np.isnan(corr) else 0.0
    return pd.Series(scores)

IMPORTANCE_FUNCS = {
    'RF': importance_rf,
    'RF-SHAP': importance_rf_shap,
    'XGB': importance_xgb,
    'XGB-SHAP': importance_xgb_shap,
    'FA': importance_fa,
    'HVGS': importance_hvgs,
    'Spearman': importance_spearman,
}

# ------------------------------------------------------------
# One LTFO run on a single training/test split
# ------------------------------------------------------------
def ltfo_one_split(method, X_tr, y_tr, X_te, y_te, seed, k=TOP_K):
    """
    All ranking/selection uses TRAINING data only.
    SHAP is computed on 100 randomly selected held-out instances,
    and the SAME 100 instances are used before and after removal.
    """
    func = IMPORTANCE_FUNCS[method]

    # randomly select 100 held-out instances (same instances before and after removal)
    rng = np.random.RandomState(seed)
    n_ev = min(N_SHAP, X_te.shape[0])
    ev_idx = rng.choice(X_te.shape[0], n_ev, replace=False)
    X_ev = X_te.iloc[ev_idx]

    # ---- full ranking on training data
    imp_full = func(X_tr, y_tr, X_ev, seed).sort_values(ascending=False)
    topk = imp_full.index[:k].tolist()
    top_feature = topk[0]

    # ---- remove top feature, re-derive ranking on training data
    cols_red = [c for c in X_tr.columns if c != top_feature]
    X_tr_red = X_tr[cols_red]
    X_ev_red = X_ev[cols_red]
    imp_red = func(X_tr_red, y_tr, X_ev_red, seed).sort_values(ascending=False)
    topk_minus1 = imp_red.index[:k - 1].tolist()

    # ---- consistency metrics
    epr = exact_position_rate(topk, topk_minus1)
    full_rank_wo_top = [f for f in imp_full.index if f != top_feature]
    rho = rank_correlation(full_rank_wo_top, imp_red.index.tolist())

    # ---- accuracy with ONE common classifier (default settings) on selected subsets
    clf = RandomForestClassifier(random_state=seed)
    clf.fit(X_tr[topk], y_tr)
    acc_topk = clf.score(X_te[topk], y_te)

    clf2 = RandomForestClassifier(random_state=seed)
    clf2.fit(X_tr[topk_minus1], y_tr)
    acc_topk_minus1 = clf2.score(X_te[topk_minus1], y_te)

    return {
        'topk': topk,
        'topk_minus1': topk_minus1,
        'epr': epr,
        'spearman_rho': rho,
        'acc_topk': acc_topk,
        'acc_topk_minus1': acc_topk_minus1,
        'imp_full': imp_full,
        'imp_red': imp_red,
        'removed': top_feature,
    }

# ------------------------------------------------------------
# Full evaluation over seeds x folds
# ------------------------------------------------------------
def evaluate_method(method, X, y, k=TOP_K, n_seeds=N_SEEDS, n_splits=N_SPLITS, verbose=True):
    rows, rank_log, imp_accum_full = [], [], []
    for s in range(n_seeds):
        seed = BASE_SEED + s
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            X_tr, X_te = X.iloc[tr], X.iloc[te]
            y_tr, y_te = y.iloc[tr], y.iloc[te]
            out = ltfo_one_split(method, X_tr, y_tr, X_te, y_te, seed, k=k)
            rows.append({
                'method': method, 'seed': seed, 'fold': fold,
                'epr': out['epr'], 'spearman_rho': out['spearman_rho'],
                'acc_topk': out['acc_topk'],
                'acc_topk_minus1': out['acc_topk_minus1'],
            })
            rank_log.append({
                'method': method, 'seed': seed, 'fold': fold,
                'removed': out['removed'],
                'topk': ', '.join(out['topk']),
                'topk_minus1': ', '.join(out['topk_minus1']),
            })
            imp_accum_full.append(out['imp_full'])
    res = pd.DataFrame(rows)
    ranks = pd.DataFrame(rank_log)
    imp_mean = pd.concat(imp_accum_full, axis=1).mean(axis=1).sort_values(ascending=False)
    if verbose:
        acc_m, acc_lo, acc_hi = mean_ci95(res['acc_topk'])
        print(f"[{method}] k={k}: acc(top-{k})={sig3(acc_m)} ({sig3(acc_lo)}-{sig3(acc_hi)}), "
              f"EPR mean={sig3(res['epr'].mean())}, "
              f"rho={sig3(np.nanmean(res['spearman_rho']))}")
    return res, ranks, imp_mean

def summarize(res_by_method, k):
    """Summary table with 3 significant digits."""
    out = []
    for method, res in res_by_method.items():
        acc_m, acc_lo, acc_hi = mean_ci95(res['acc_topk'])
        accr_m, _, _ = mean_ci95(res['acc_topk_minus1'])
        diff = res['acc_topk'] - res['acc_topk_minus1']     # paired difference (same split)
        d_m, d_lo, d_hi = mean_ci95(diff)
        epr_m, epr_lo, epr_hi = mean_ci95(res['epr'])
        out.append({
            'method': method, 'k': k,
            'acc_topk_mean': sig3(acc_m), 'acc_topk_CI_lo': sig3(acc_lo), 'acc_topk_CI_hi': sig3(acc_hi),
            'acc_topk_minus1_mean': sig3(accr_m),
            'acc_diff_mean': sig3(d_m), 'acc_diff_CI_lo': sig3(d_lo), 'acc_diff_CI_hi': sig3(d_hi),
            'EPR_mean': sig3(epr_m), 'EPR_CI_lo': sig3(epr_lo), 'EPR_CI_hi': sig3(epr_hi),
            'EPR_sd_across_splits': sig3(res['epr'].std(ddof=1)),
            'spearman_rho_mean': sig3(np.nanmean(res['spearman_rho'])),
        })
    return pd.DataFrame(out)

# ------------------------------------------------------------
# Data loading (raw values; no scaling or transformation)
# Randomly selects N_SAMPLE instances once (fixed seed, stratified by 'cardio').
# ------------------------------------------------------------
def load_data(clean=CLEAN_DATA, n_sample=N_SAMPLE):
    print("Loading dataset...")
    df = pd.read_csv('cardio_train.csv', sep=';')
    print(f"Original dataset shape: {df.shape}")

    if clean:   # optional data-quality analysis only; removes records, does not alter values
        n0 = len(df)
        df = df[(df['ap_hi'].between(70, 250)) &
                (df['ap_lo'].between(40, 200)) &
                (df['ap_hi'] > df['ap_lo']) &
                (df['height'].between(120, 220)) &
                (df['weight'].between(30, 200))]
        print(f"Data-quality filter applied: {n0} -> {len(df)} records")

    # random selection of instances to speed up the analysis
    if n_sample is not None and n_sample < len(df):
        df, _ = train_test_split(df, train_size=n_sample,
                                 stratify=df['cardio'], random_state=BASE_SEED)
        print(f"Randomly selected {n_sample} instances (stratified by 'cardio')")

    print(f"Analysis dataset shape: {df.shape}")
    print(df['cardio'].value_counts().sort_index())

    drop_cols = [c for c in ['id', 'cardio'] if c in df.columns]
    X = df.drop(columns=drop_cols).reset_index(drop=True)
    y = df['cardio'].reset_index(drop=True)
    print(f"Predictors ({X.shape[1]}): {list(X.columns)}")
    return X, y

# ------------------------------------------------------------
# Simulation with known truth (synthetic data; does not touch the cardiovascular dataset)
# ------------------------------------------------------------
def run_simulation(rhos=(0.0, 0.5, 0.9), n=5000, n_reps=10, k=4):
    """
    Known truth: outcome depends on x1 (strong) and x3 (moderate);
    x2 is correlated with x1 (rho) but has NO independent effect; n1-n3 are noise.
    """
    print("\n" + "=" * 60)
    print("Simulation with known truth")
    print("=" * 60)
    rows = []
    for rho in rhos:
        for rep in range(n_reps):
            rng = np.random.RandomState(BASE_SEED + rep)
            x1 = rng.randn(n)
            x2 = rho * x1 + np.sqrt(1 - rho ** 2) * rng.randn(n)
            x3 = rng.randn(n)
            noise = rng.randn(n, 3)
            logit = 1.5 * x1 + 0.8 * x3
            p = 1 / (1 + np.exp(-logit))
            y_s = pd.Series(rng.binomial(1, p))
            X_s = pd.DataFrame(np.column_stack([x1, x2, x3, noise]),
                               columns=['x1', 'x2', 'x3', 'n1', 'n2', 'n3'])
            for method in ['RF', 'XGB', 'Spearman']:
                skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=rep)
                tr, te = next(skf.split(X_s, y_s))
                out = ltfo_one_split(method, X_s.iloc[tr], y_s.iloc[tr],
                                     X_s.iloc[te], y_s.iloc[te], BASE_SEED + rep, k=k)
                rows.append({
                    'rho': rho, 'method': method, 'rep': rep,
                    'removed': out['removed'], 'epr': out['epr'],
                    'spearman_rho': out['spearman_rho'],
                    'x2_in_top2_before': 'x2' in out['topk'][:2],
                })
    sim = pd.DataFrame(rows)
    summary = sim.groupby(['rho', 'method']).agg(
        EPR_mean=('epr', 'mean'),
        rank_corr_mean=('spearman_rho', 'mean'),
        x2_in_top2_rate=('x2_in_top2_before', 'mean')).round(3).reset_index()
    print(summary.to_string(index=False))
    sim.to_csv('simulation_raw.csv', index=False)
    summary.to_csv('simulation_summary.csv', index=False)
    return summary

# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    X, y = load_data(CLEAN_DATA, N_SAMPLE)

    all_summaries, rank_tables, full_importance, main_results = [], [], {}, {}

    for k in sorted(set(ALT_K + [TOP_K])):
        print("\n" + "=" * 60)
        print(f"LTFO ranking analysis: top-{k} -> top-{k-1}")
        print("=" * 60)
        res_by_method = {}
        for method in METHODS:
            res, ranks, imp_mean = evaluate_method(method, X, y, k=k)
            res_by_method[method] = res
            if k == TOP_K:
                rank_tables.append(ranks)
                full_importance[method] = imp_mean
        all_summaries.append(summarize(res_by_method, k))
        if k == TOP_K:
            main_results = res_by_method

    summary_df = pd.concat(all_summaries, ignore_index=True)
    print("\n" + "=" * 60)
    print("Summary (3 significant digits)")
    print("=" * 60)
    print(summary_df.to_string(index=False))

    summary_df.to_csv('result.csv', index=False)
    pd.concat(rank_tables, ignore_index=True).to_csv('rankings_per_split.csv', index=False)
    pd.DataFrame(full_importance).to_csv('full_importance_magnitudes.csv')
    for method, res in main_results.items():
        res.to_csv(f"raw_{method}.csv", index=False)
    print("\nSaved: result.csv, rankings_per_split.csv, full_importance_magnitudes.csv, raw_*.csv")

    run_simulation()