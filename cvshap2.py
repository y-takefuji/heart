import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.cluster import FeatureAgglomeration
from scipy.stats import spearmanr, t
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
SEED = 42
np.random.seed(SEED)

# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------
def sig3(x):
    """Format a number to 3 significant digits."""
    return float(f"{x:.3g}")

def mean_ci95(scores):
    """Mean and 95% CI (t-distribution) of fold scores."""
    scores = np.asarray(scores, dtype=float)
    mean = scores.mean()
    sem = scores.std(ddof=1) / np.sqrt(len(scores))
    h = sem * t.ppf(0.975, df=len(scores) - 1)
    return mean, mean - h, mean + h

def exact_position_rate(top7, top6):
    """
    Exact position rate:
    compare bottom 6 of top 7 features (ranks 2-7) with top 6 features
    after removing the highest feature (ranks 1-6), position by position.
    """
    bottom6_of_top7 = top7[1:7]
    matches = sum(a == b for a, b in zip(bottom6_of_top7, top6))
    return matches / 6

def shap_importance_from_values(shap_values):
    """Handle different SHAP output formats and return mean |SHAP|."""
    if isinstance(shap_values, list):
        return np.abs(shap_values[1]).mean(axis=0)
    elif len(shap_values.shape) == 3:
        return np.abs(shap_values[:, :, 1]).mean(axis=0)
    else:
        return np.abs(shap_values).mean(axis=0)

# ------------------------------------------------------------
# Feature-ranking functions
# Each takes ONLY training data (X_tr, y_tr) and returns a list of all
# features ordered from most to least important.
# ------------------------------------------------------------
def rank_rf(X_tr, y_tr):
    m = RandomForestClassifier(random_state=SEED)
    m.fit(X_tr, y_tr)
    imp = pd.Series(m.feature_importances_, index=X_tr.columns)
    return imp.sort_values(ascending=False).index.tolist()

def rank_rf_shap(X_tr, y_tr):
    m = RandomForestClassifier(random_state=SEED)
    m.fit(X_tr, y_tr)
    rng = np.random.RandomState(SEED)
    idx = rng.choice(X_tr.shape[0], min(100, X_tr.shape[0]), replace=False)
    explainer = shap.TreeExplainer(m)
    sv = explainer.shap_values(X_tr.iloc[idx])
    imp = pd.Series(shap_importance_from_values(sv), index=X_tr.columns)
    return imp.sort_values(ascending=False).index.tolist()

def rank_xgb(X_tr, y_tr):
    m = xgb.XGBClassifier(random_state=SEED, eval_metric='logloss')
    m.fit(X_tr, y_tr)
    imp = pd.Series(m.feature_importances_, index=X_tr.columns)
    return imp.sort_values(ascending=False).index.tolist()

def rank_xgb_shap(X_tr, y_tr):
    m = xgb.XGBClassifier(random_state=SEED, eval_metric='logloss')
    m.fit(X_tr, y_tr)
    rng = np.random.RandomState(SEED)
    idx = rng.choice(X_tr.shape[0], min(100, X_tr.shape[0]), replace=False)
    explainer = shap.TreeExplainer(m)
    sv = explainer.shap_values(X_tr.iloc[idx])
    imp = pd.Series(shap_importance_from_values(sv), index=X_tr.columns)
    return imp.sort_values(ascending=False).index.tolist()

def rank_fa(X_tr, y_tr, variance_weight=0.8, distance_weight=0.2, verbose=False):
    """
    Pure sklearn FeatureAgglomeration for feature ranking.
    Uses weighted combination of variance preservation and cluster distance
    to choose the number of clusters, then picks the highest-variance
    feature in each cluster (cluster representatives), ordered by variance.
    Remaining features follow, ordered by variance.
    """
    n_feat = X_tr.shape[1]
    variances = X_tr.var()
    original_variance = variances.sum()
    best_score, best_n = -np.inf, n_feat

    for n_clusters in range(min(7, n_feat), n_feat + 1):
        fa = FeatureAgglomeration(n_clusters=n_clusters, linkage='average')
        Xt = fa.fit_transform(X_tr)
        variance_score = pd.DataFrame(Xt).var().sum() / original_variance
        distance_score = n_clusters / n_feat
        combined = variance_weight * variance_score + distance_weight * distance_score
        if combined > best_score:
            best_score, best_n = combined, n_clusters

    if verbose:
        print(f"Optimal number of clusters: {best_n}")

    fa = FeatureAgglomeration(n_clusters=best_n, linkage='average')
    fa.fit(X_tr)
    labels = fa.labels_

    reps = []
    for cid in range(best_n):
        members = X_tr.columns[labels == cid]
        if len(members) > 0:
            reps.append(variances[members].idxmax())
    reps = sorted(reps, key=lambda c: variances[c], reverse=True)
    rest = sorted([c for c in X_tr.columns if c not in reps],
                  key=lambda c: variances[c], reverse=True)
    return reps + rest

def rank_hvgs(X_tr, y_tr):
    return X_tr.var().sort_values(ascending=False).index.tolist()

def rank_spearman(X_tr, y_tr):
    scores = {}
    for col in X_tr.columns:
        corr, _ = spearmanr(X_tr[col], y_tr)
        scores[col] = abs(corr) if not np.isnan(corr) else 0.0
    return pd.Series(scores).sort_values(ascending=False).index.tolist()

RANKERS = {
    'RF': rank_rf,
    'RF-SHAP': rank_rf_shap,
    'XGB': rank_xgb,
    'XGB-SHAP': rank_xgb_shap,
    'FA': rank_fa,
    'HVGS': rank_hvgs,
    'Spearman': rank_spearman,
}

# ------------------------------------------------------------
# Leakage-free evaluation for one method
# ------------------------------------------------------------
def evaluate_method(method, ranker, X, y, n_splits=5):
    """
    For each CV fold:
      1. Rank features using the TRAINING fold only.
      2. Take the top 7, remove the top feature, re-rank on the TRAINING fold,
         take the top 6 (LTFO).
      3. Train a classifier on the top 7 of the TRAINING fold, score on the
         TEST fold (test data never used for ranking or selection).
    Accuracy comes from the test folds; the exact position rate is computed
    on the training-fold rankings.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    accs, eprs = [], []

    for fold, (tr, te) in enumerate(skf.split(X, y)):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        y_tr, y_te = y.iloc[tr], y.iloc[te]

        # ranking and selection: training fold only
        rank_full = ranker(X_tr, y_tr)
        top7 = rank_full[:7]
        rank_reduced = ranker(X_tr.drop(columns=[top7[0]]), y_tr)
        top6 = rank_reduced[:6]
        eprs.append(exact_position_rate(top7, top6))

        # accuracy: train on selected features of training fold, test on test fold
        clf = RandomForestClassifier(random_state=SEED)
        clf.fit(X_tr[top7], y_tr)
        accs.append(clf.score(X_te[top7], y_te))

    mean, lo, hi = mean_ci95(accs)
    epr_mean = float(np.mean(eprs))

    # Final reported rankings: fitted once on the full data (interpretation only;
    # NOT used for any accuracy estimate)
    full_rank = ranker(X, y)
    final_top7 = full_rank[:7]
    final_top6 = ranker(X.drop(columns=[final_top7[0]]), y)[:6]
    final_epr = exact_position_rate(final_top7, final_top6)

    print(f"CV Accuracy (7 features, leakage-free): {sig3(mean)} "
          f"(95% CI: {sig3(lo)} - {sig3(hi)})")
    print(f"Exact position rate (mean over folds): {sig3(epr_mean)}")
    print(f"Exact position rate (full-data ranking): {sig3(final_epr)}")
    print(f"Top 7 (full data): {final_top7}")
    print(f"Top 6 (full data, after removal): {final_top6}")

    return {
        'method': method,
        'CV7_mean': sig3(mean),
        'CV7_CI95_lower': sig3(lo),
        'CV7_CI95_upper': sig3(hi),
        'exact_position_rate_foldmean': sig3(epr_mean),
        'exact_position_rate_fulldata': sig3(final_epr),
        'top_7_features': ', '.join(final_top7),
        'top_6_features': ', '.join(final_top6),
    }

# ------------------------------------------------------------
# Load dataset
# ------------------------------------------------------------
print("Loading dataset...")
df = pd.read_csv('cardio_train.csv', sep=';')

print(f"\nDataset Shape: {df.shape}")
print(f"\nTarget Distribution:")
print(df['cardio'].value_counts().sort_index())
print(f"\nTarget Proportion:")
print(df['cardio'].value_counts(normalize=True).sort_index())

if 'id' in df.columns:
    X = df.drop(['id', 'cardio'], axis=1)
    print("\n'id' column dropped")
else:
    X = df.drop('cardio', axis=1)

y = df['cardio']

print(f"\nFeatures: {list(X.columns)}")
print(f"Number of features: {X.shape[1]}")

# ============================================================
# Run all methods
# ============================================================
results = []
for i, (name, ranker) in enumerate(RANKERS.items(), start=1):
    print("\n" + "=" * 60)
    print(f"{i}. {name}")
    print("=" * 60)
    results.append(evaluate_method(name, ranker, X, y))

# ============================================================
# Create Summary Table and Save Results
# ============================================================
print("\n" + "=" * 60)
print("Summary Results")
print("=" * 60)

results_df = pd.DataFrame(results)

# Format metrics to 3 significant digits (as strings to preserve trailing zeros)
metric_cols = ['CV7_mean', 'CV7_CI95_lower', 'CV7_CI95_upper',
               'exact_position_rate_foldmean', 'exact_position_rate_fulldata']
for col in metric_cols:
    results_df[col] = results_df[col].apply(lambda v: f"{v:.3g}")

results_df['CV7_95CI'] = results_df.apply(
    lambda r: f"{r['CV7_mean']} ({r['CV7_CI95_lower']}-{r['CV7_CI95_upper']})", axis=1)

results_df = results_df[['method', 'CV7_mean', 'CV7_CI95_lower', 'CV7_CI95_upper',
                         'CV7_95CI', 'exact_position_rate_foldmean',
                         'exact_position_rate_fulldata',
                         'top_7_features', 'top_6_features']]

print("\n", results_df.to_string(index=False))
results_df.to_csv('result.csv', index=False)
print("\nResults saved to 'result.csv'")