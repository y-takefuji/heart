import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.cluster import FeatureAgglomeration
from scipy.stats import spearmanr, t
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------
def sig3(x):
    """Format a number to 3 significant digits."""
    return float(f"{x:.3g}")

def cv_mean_ci95(model, X_in, y_in, cv=5):
    """5-fold CV accuracy: mean and 95% CI (t-distribution)."""
    scores = cross_val_score(model, X_in, y_in, cv=cv, scoring='accuracy')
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

def record_result(method, model, X_in, y_in, top7, top6):
    """Compute CV mean + 95% CI and exact position rate, print and store."""
    mean, lo, hi = cv_mean_ci95(model, X_in[top7], y_in)
    epr = exact_position_rate(top7, top6)
    print(f"CV Accuracy (7 features): {sig3(mean)} (95% CI: {sig3(lo)} - {sig3(hi)})")
    print(f"Exact position rate (bottom 6 of top 7 vs top 6): {sig3(epr)}")
    results.append({
        'method': method,
        'CV7_mean': sig3(mean),
        'CV7_CI95_lower': sig3(lo),
        'CV7_CI95_upper': sig3(hi),
        'exact_position_rate': sig3(epr),
        'top_7_features': ', '.join(top7),
        'top_6_features': ', '.join(top6)
    })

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

results = []

# ============================================================
# 1. Random Forest (RF)
# ============================================================
print("\n" + "="*60)
print("1. Random Forest Feature Selection")
print("="*60)

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X, y)
rf_importances = pd.Series(rf_model.feature_importances_, index=X.columns)
rf_top7 = rf_importances.nlargest(7).index.tolist()
print(f"Top 7 features: {rf_top7}")

highest_feature = rf_top7[0]
X_reduced_rf = X.drop(columns=[highest_feature])
print(f"Removed feature: '{highest_feature}'")

rf_model_reduced = RandomForestClassifier(random_state=42)
rf_model_reduced.fit(X_reduced_rf, y)
rf_importances_reduced = pd.Series(rf_model_reduced.feature_importances_, index=X_reduced_rf.columns)
rf_top6 = rf_importances_reduced.nlargest(6).index.tolist()
print(f"Top 6 features (after re-fitting): {rf_top6}")

record_result('RF', rf_model, X, y, rf_top7, rf_top6)

# ============================================================
# 2. Random Forest with SHAP (RF-SHAP)
# ============================================================
print("\n" + "="*60)
print("2. Random Forest with SHAP Feature Selection")
print("="*60)

rf_shap_model = RandomForestClassifier(random_state=42)
rf_shap_model.fit(X, y)

sample_indices = np.random.choice(X.shape[0], 100, replace=False)
X_sample = X.iloc[sample_indices]

explainer = shap.TreeExplainer(rf_shap_model)
shap_values = explainer.shap_values(X_sample)
rf_shap_importances = pd.Series(shap_importance_from_values(shap_values), index=X.columns)
rf_shap_top7 = rf_shap_importances.nlargest(7).index.tolist()
print(f"Top 7 features: {rf_shap_top7}")

highest_feature = rf_shap_top7[0]
X_reduced_rf_shap = X.drop(columns=[highest_feature])
print(f"Removed feature: '{highest_feature}'")

rf_shap_model_reduced = RandomForestClassifier(random_state=42)
rf_shap_model_reduced.fit(X_reduced_rf_shap, y)

sample_indices_reduced = np.random.choice(X_reduced_rf_shap.shape[0], 100, replace=False)
X_sample_reduced = X_reduced_rf_shap.iloc[sample_indices_reduced]
explainer_reduced = shap.TreeExplainer(rf_shap_model_reduced)
shap_values_reduced = explainer_reduced.shap_values(X_sample_reduced)

rf_shap_importances_reduced = pd.Series(
    shap_importance_from_values(shap_values_reduced), index=X_reduced_rf_shap.columns)
rf_shap_top6 = rf_shap_importances_reduced.nlargest(6).index.tolist()
print(f"Top 6 features (after re-fitting): {rf_shap_top6}")

record_result('RF-SHAP', rf_shap_model, X, y, rf_shap_top7, rf_shap_top6)

# ============================================================
# 3. XGBoost (XGB)
# ============================================================
print("\n" + "="*60)
print("3. XGBoost Feature Selection")
print("="*60)

xgb_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
xgb_model.fit(X, y)
xgb_importances = pd.Series(xgb_model.feature_importances_, index=X.columns)
xgb_top7 = xgb_importances.nlargest(7).index.tolist()
print(f"Top 7 features: {xgb_top7}")

highest_feature = xgb_top7[0]
X_reduced_xgb = X.drop(columns=[highest_feature])
print(f"Removed feature: '{highest_feature}'")

xgb_model_reduced = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
xgb_model_reduced.fit(X_reduced_xgb, y)
xgb_importances_reduced = pd.Series(xgb_model_reduced.feature_importances_, index=X_reduced_xgb.columns)
xgb_top6 = xgb_importances_reduced.nlargest(6).index.tolist()
print(f"Top 6 features (after re-fitting): {xgb_top6}")

record_result('XGB', xgb_model, X, y, xgb_top7, xgb_top6)

# ============================================================
# 4. XGBoost with SHAP (XGB-SHAP)
# ============================================================
print("\n" + "="*60)
print("4. XGBoost with SHAP Feature Selection")
print("="*60)

xgb_shap_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
xgb_shap_model.fit(X, y)

sample_indices = np.random.choice(X.shape[0], 100, replace=False)
X_sample = X.iloc[sample_indices]

explainer = shap.TreeExplainer(xgb_shap_model)
shap_values = explainer.shap_values(X_sample)
xgb_shap_importances = pd.Series(shap_importance_from_values(shap_values), index=X.columns)
xgb_shap_top7 = xgb_shap_importances.nlargest(7).index.tolist()
print(f"Top 7 features: {xgb_shap_top7}")

highest_feature = xgb_shap_top7[0]
X_reduced_xgb_shap = X.drop(columns=[highest_feature])
print(f"Removed feature: '{highest_feature}'")

xgb_shap_model_reduced = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
xgb_shap_model_reduced.fit(X_reduced_xgb_shap, y)

sample_indices_reduced = np.random.choice(X_reduced_xgb_shap.shape[0], 100, replace=False)
X_sample_reduced = X_reduced_xgb_shap.iloc[sample_indices_reduced]
explainer_reduced = shap.TreeExplainer(xgb_shap_model_reduced)
shap_values_reduced = explainer_reduced.shap_values(X_sample_reduced)

xgb_shap_importances_reduced = pd.Series(
    shap_importance_from_values(shap_values_reduced), index=X_reduced_xgb_shap.columns)
xgb_shap_top6 = xgb_shap_importances_reduced.nlargest(6).index.tolist()
print(f"Top 6 features (after re-fitting): {xgb_shap_top6}")

record_result('XGB-SHAP', xgb_shap_model, X, y, xgb_shap_top7, xgb_shap_top6)

# ============================================================
# 5. Feature Agglomeration (FA) - Pure sklearn implementation
# ============================================================
print("\n" + "="*60)
print("5. Feature Agglomeration (Pure sklearn)")
print("="*60)

def select_features_fa_pure(X_input, n_features, variance_weight=0.8, distance_weight=0.2):
    """
    Pure sklearn FeatureAgglomeration for feature selection.
    Uses weighted combination of variance preservation and cluster distance.
    """
    best_score = -np.inf
    best_n_clusters = n_features

    for n_clusters in range(n_features, X_input.shape[1] + 1):
        fa = FeatureAgglomeration(n_clusters=n_clusters, linkage='average')
        X_transformed = fa.fit_transform(X_input)

        original_variance = X_input.var().sum()
        transformed_variance = pd.DataFrame(X_transformed).var().sum()
        variance_score = transformed_variance / original_variance
        distance_score = n_clusters / X_input.shape[1]

        combined_score = variance_weight * variance_score + distance_weight * distance_score

        if combined_score > best_score:
            best_score = combined_score
            best_n_clusters = n_clusters

    print(f"Optimal number of clusters: {best_n_clusters}")

    fa = FeatureAgglomeration(n_clusters=best_n_clusters, linkage='average')
    fa.fit(X_input)
    labels = fa.labels_

    selected_features = []
    feature_variances = X_input.var()

    for cluster_id in range(best_n_clusters):
        cluster_mask = labels == cluster_id
        cluster_features = X_input.columns[cluster_mask]
        if len(cluster_features) > 0:
            best_feature = feature_variances[cluster_features].idxmax()
            selected_features.append(best_feature)

    selected_features = sorted(selected_features, key=lambda x: feature_variances[x], reverse=True)
    return selected_features[:n_features]

fa_top7 = select_features_fa_pure(X, 7, variance_weight=0.8, distance_weight=0.2)
print(f"Top 7 features: {fa_top7}")

highest_feature = fa_top7[0]
X_reduced_fa = X.drop(columns=[highest_feature])
print(f"Removed feature: '{highest_feature}'")

fa_top6 = select_features_fa_pure(X_reduced_fa, 6, variance_weight=0.8, distance_weight=0.2)
print(f"Top 6 features (after re-processing): {fa_top6}")

rf_fa = RandomForestClassifier(random_state=42)
record_result('FA', rf_fa, X, y, fa_top7, fa_top6)

# ============================================================
# 6. Highly Variable Gene Selection (HVGS)
# ============================================================
print("\n" + "="*60)
print("6. Highly Variable Gene Selection (HVGS)")
print("="*60)

feature_variances = X.var().sort_values(ascending=False)
hvgs_top7 = feature_variances.nlargest(7).index.tolist()
print(f"Top 7 features: {hvgs_top7}")

highest_feature = hvgs_top7[0]
X_reduced_hvgs = X.drop(columns=[highest_feature])
print(f"Removed feature: '{highest_feature}'")

feature_variances_reduced = X_reduced_hvgs.var().sort_values(ascending=False)
hvgs_top6 = feature_variances_reduced.nlargest(6).index.tolist()
print(f"Top 6 features (after re-calculation): {hvgs_top6}")

rf_hvgs = RandomForestClassifier(random_state=42)
record_result('HVGS', rf_hvgs, X, y, hvgs_top7, hvgs_top6)

# ============================================================
# 7. Spearman Correlation
# ============================================================
print("\n" + "="*60)
print("7. Spearman Correlation Feature Selection")
print("="*60)

spearman_scores = {}
for col in X.columns:
    corr, _ = spearmanr(X[col], y)
    spearman_scores[col] = abs(corr)

spearman_importances = pd.Series(spearman_scores).sort_values(ascending=False)
spearman_top7 = spearman_importances.nlargest(7).index.tolist()
print(f"Top 7 features: {spearman_top7}")

highest_feature = spearman_top7[0]
X_reduced_spearman = X.drop(columns=[highest_feature])
print(f"Removed feature: '{highest_feature}'")

spearman_scores_reduced = {}
for col in X_reduced_spearman.columns:
    corr, _ = spearmanr(X_reduced_spearman[col], y)
    spearman_scores_reduced[col] = abs(corr)

spearman_importances_reduced = pd.Series(spearman_scores_reduced).sort_values(ascending=False)
spearman_top6 = spearman_importances_reduced.nlargest(6).index.tolist()
print(f"Top 6 features (after re-calculation): {spearman_top6}")

rf_spearman = RandomForestClassifier(random_state=42)
record_result('Spearman', rf_spearman, X, y, spearman_top7, spearman_top6)

# ============================================================
# Create Summary Table and Save Results
# ============================================================
print("\n" + "="*60)
print("Summary Results")
print("="*60)

results_df = pd.DataFrame(results)

# Format all metric scores to 3 significant digits (as strings to preserve trailing zeros)
metric_cols = ['CV7_mean', 'CV7_CI95_lower', 'CV7_CI95_upper', 'exact_position_rate']
for col in metric_cols:
    results_df[col] = results_df[col].apply(lambda v: f"{v:.3g}")

# Combined CI column for readability
results_df['CV7_95CI'] = results_df.apply(
    lambda r: f"{r['CV7_mean']} ({r['CV7_CI95_lower']}-{r['CV7_CI95_upper']})", axis=1)

results_df = results_df[['method', 'CV7_mean', 'CV7_CI95_lower', 'CV7_CI95_upper',
                         'CV7_95CI', 'exact_position_rate',
                         'top_7_features', 'top_6_features']]

print("\n", results_df.to_string(index=False))

results_df.to_csv('result.csv', index=False)
print("\nResults saved to 'result.csv'")