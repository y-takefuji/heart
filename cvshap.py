import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.cluster import FeatureAgglomeration
from scipy.stats import spearmanr
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# Load dataset
print("Loading dataset...")
df = pd.read_csv('cardio_train.csv', sep=';')

# Display shape and target distribution
print(f"\nDataset Shape: {df.shape}")
print(f"\nTarget Distribution:")
print(df['cardio'].value_counts().sort_index())
print(f"\nTarget Proportion:")
print(df['cardio'].value_counts(normalize=True).sort_index())

# Prepare features and target (drop 'id' and 'cardio')
if 'id' in df.columns:
    X = df.drop(['id', 'cardio'], axis=1)
    print("\n'id' column dropped")
else:
    X = df.drop('cardio', axis=1)
    
y = df['cardio']

print(f"\nFeatures: {list(X.columns)}")
print(f"Number of features: {X.shape[1]}")

# Results storage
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

# Cross-validation with top 7 features
cv_score_7 = cross_val_score(rf_model, X[rf_top7], y, cv=5, scoring='accuracy').mean()
print(f"CV Score (7 features): {cv_score_7:.4f}")

# Remove highest feature and re-fit on reduced dataset
highest_feature = rf_top7[0]
X_reduced_rf = X.drop(columns=[highest_feature])
print(f"Removed feature: '{highest_feature}'")

# Re-fit model on reduced dataset
rf_model_reduced = RandomForestClassifier(random_state=42)
rf_model_reduced.fit(X_reduced_rf, y)

# Re-select top 6 features from reduced dataset
rf_importances_reduced = pd.Series(rf_model_reduced.feature_importances_, index=X_reduced_rf.columns)
rf_top6 = rf_importances_reduced.nlargest(6).index.tolist()
print(f"Top 6 features (after re-fitting): {rf_top6}")

results.append({
    'method': 'RF',
    'CV7': cv_score_7,
    'top_7_features': ', '.join(rf_top7),
    'top_6_features': ', '.join(rf_top6)
})

# ============================================================
# 2. Random Forest with SHAP (RF-SHAP)
# ============================================================
print("\n" + "="*60)
print("2. Random Forest with SHAP Feature Selection")
print("="*60)

rf_shap_model = RandomForestClassifier(random_state=42)
rf_shap_model.fit(X, y)

# Select 100 random instances for SHAP
sample_indices = np.random.choice(X.shape[0], 100, replace=False)
X_sample = X.iloc[sample_indices]

explainer = shap.TreeExplainer(rf_shap_model)
shap_values = explainer.shap_values(X_sample)

# For SHAP 0.48.0 with binary classification, shap_values is a list with 2 arrays
# or could be 3D array (samples, features, classes)
if isinstance(shap_values, list):
    # Use class 1 (positive class) SHAP values
    shap_values_class1 = shap_values[1]
    shap_importance = np.abs(shap_values_class1).mean(axis=0)
elif len(shap_values.shape) == 3:
    # 3D array: (samples, features, classes)
    shap_values_class1 = shap_values[:, :, 1]
    shap_importance = np.abs(shap_values_class1).mean(axis=0)
else:
    # 2D array: (samples, features)
    shap_importance = np.abs(shap_values).mean(axis=0)

rf_shap_importances = pd.Series(shap_importance, index=X.columns)
rf_shap_top7 = rf_shap_importances.nlargest(7).index.tolist()
print(f"Top 7 features: {rf_shap_top7}")

# Cross-validation with top 7 features
cv_score_7 = cross_val_score(rf_shap_model, X[rf_shap_top7], y, cv=5, scoring='accuracy').mean()
print(f"CV Score (7 features): {cv_score_7:.4f}")

# Remove highest feature and re-fit on reduced dataset
highest_feature = rf_shap_top7[0]
X_reduced_rf_shap = X.drop(columns=[highest_feature])
print(f"Removed feature: '{highest_feature}'")

# Re-fit model on reduced dataset
rf_shap_model_reduced = RandomForestClassifier(random_state=42)
rf_shap_model_reduced.fit(X_reduced_rf_shap, y)

# Re-calculate SHAP values on reduced dataset
sample_indices_reduced = np.random.choice(X_reduced_rf_shap.shape[0], 100, replace=False)
X_sample_reduced = X_reduced_rf_shap.iloc[sample_indices_reduced]
explainer_reduced = shap.TreeExplainer(rf_shap_model_reduced)
shap_values_reduced = explainer_reduced.shap_values(X_sample_reduced)

if isinstance(shap_values_reduced, list):
    shap_values_class1_reduced = shap_values_reduced[1]
    shap_importance_reduced = np.abs(shap_values_class1_reduced).mean(axis=0)
elif len(shap_values_reduced.shape) == 3:
    shap_values_class1_reduced = shap_values_reduced[:, :, 1]
    shap_importance_reduced = np.abs(shap_values_class1_reduced).mean(axis=0)
else:
    shap_importance_reduced = np.abs(shap_values_reduced).mean(axis=0)

# Re-select top 6 features from reduced dataset
rf_shap_importances_reduced = pd.Series(shap_importance_reduced, index=X_reduced_rf_shap.columns)
rf_shap_top6 = rf_shap_importances_reduced.nlargest(6).index.tolist()
print(f"Top 6 features (after re-fitting): {rf_shap_top6}")

results.append({
    'method': 'RF-SHAP',
    'CV7': cv_score_7,
    'top_7_features': ', '.join(rf_shap_top7),
    'top_6_features': ', '.join(rf_shap_top6)
})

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

# Cross-validation with top 7 features
cv_score_7 = cross_val_score(xgb_model, X[xgb_top7], y, cv=5, scoring='accuracy').mean()
print(f"CV Score (7 features): {cv_score_7:.4f}")

# Remove highest feature and re-fit on reduced dataset
highest_feature = xgb_top7[0]
X_reduced_xgb = X.drop(columns=[highest_feature])
print(f"Removed feature: '{highest_feature}'")

# Re-fit model on reduced dataset
xgb_model_reduced = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
xgb_model_reduced.fit(X_reduced_xgb, y)

# Re-select top 6 features from reduced dataset
xgb_importances_reduced = pd.Series(xgb_model_reduced.feature_importances_, index=X_reduced_xgb.columns)
xgb_top6 = xgb_importances_reduced.nlargest(6).index.tolist()
print(f"Top 6 features (after re-fitting): {xgb_top6}")

results.append({
    'method': 'XGB',
    'CV7': cv_score_7,
    'top_7_features': ', '.join(xgb_top7),
    'top_6_features': ', '.join(xgb_top6)
})

# ============================================================
# 4. XGBoost with SHAP (XGB-SHAP)
# ============================================================
print("\n" + "="*60)
print("4. XGBoost with SHAP Feature Selection")
print("="*60)

xgb_shap_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
xgb_shap_model.fit(X, y)

# Select 100 random instances for SHAP
sample_indices = np.random.choice(X.shape[0], 100, replace=False)
X_sample = X.iloc[sample_indices]

explainer = shap.TreeExplainer(xgb_shap_model)
shap_values = explainer.shap_values(X_sample)

# Handle different SHAP value formats
if isinstance(shap_values, list):
    shap_values_use = shap_values[1]
    shap_importance = np.abs(shap_values_use).mean(axis=0)
elif len(shap_values.shape) == 3:
    shap_values_use = shap_values[:, :, 1]
    shap_importance = np.abs(shap_values_use).mean(axis=0)
else:
    shap_importance = np.abs(shap_values).mean(axis=0)

xgb_shap_importances = pd.Series(shap_importance, index=X.columns)
xgb_shap_top7 = xgb_shap_importances.nlargest(7).index.tolist()
print(f"Top 7 features: {xgb_shap_top7}")

# Cross-validation with top 7 features
cv_score_7 = cross_val_score(xgb_shap_model, X[xgb_shap_top7], y, cv=5, scoring='accuracy').mean()
print(f"CV Score (7 features): {cv_score_7:.4f}")

# Remove highest feature and re-fit on reduced dataset
highest_feature = xgb_shap_top7[0]
X_reduced_xgb_shap = X.drop(columns=[highest_feature])
print(f"Removed feature: '{highest_feature}'")

# Re-fit model on reduced dataset
xgb_shap_model_reduced = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
xgb_shap_model_reduced.fit(X_reduced_xgb_shap, y)

# Re-calculate SHAP values on reduced dataset
sample_indices_reduced = np.random.choice(X_reduced_xgb_shap.shape[0], 100, replace=False)
X_sample_reduced = X_reduced_xgb_shap.iloc[sample_indices_reduced]
explainer_reduced = shap.TreeExplainer(xgb_shap_model_reduced)
shap_values_reduced = explainer_reduced.shap_values(X_sample_reduced)

# Handle different SHAP value formats
if isinstance(shap_values_reduced, list):
    shap_values_use_reduced = shap_values_reduced[1]
    shap_importance_reduced = np.abs(shap_values_use_reduced).mean(axis=0)
elif len(shap_values_reduced.shape) == 3:
    shap_values_use_reduced = shap_values_reduced[:, :, 1]
    shap_importance_reduced = np.abs(shap_values_use_reduced).mean(axis=0)
else:
    shap_importance_reduced = np.abs(shap_values_reduced).mean(axis=0)

# Re-select top 6 features from reduced dataset
xgb_shap_importances_reduced = pd.Series(shap_importance_reduced, index=X_reduced_xgb_shap.columns)
xgb_shap_top6 = xgb_shap_importances_reduced.nlargest(6).index.tolist()
print(f"Top 6 features (after re-fitting): {xgb_shap_top6}")

results.append({
    'method': 'XGB-SHAP',
    'CV7': cv_score_7,
    'top_7_features': ', '.join(xgb_shap_top7),
    'top_6_features': ', '.join(xgb_shap_top6)
})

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
    from sklearn.cluster import FeatureAgglomeration
    from scipy.cluster.hierarchy import dendrogram, linkage
    
    # Determine optimal number of clusters based on variance and distance tradeoff
    best_score = -np.inf
    best_n_clusters = n_features
    
    # Test different numbers of clusters
    for n_clusters in range(n_features, X_input.shape[1] + 1):
        # Fit FeatureAgglomeration
        fa = FeatureAgglomeration(n_clusters=n_clusters, linkage='average')
        X_transformed = fa.fit_transform(X_input)
        
        # Calculate variance preserved (how much variance is retained after clustering)
        original_variance = X_input.var().sum()
        transformed_variance = pd.DataFrame(X_transformed).var().sum()
        variance_score = transformed_variance / original_variance
        
        # Distance score (more clusters = higher distance score)
        distance_score = n_clusters / X_input.shape[1]
        
        # Combined score: 0.8 variance + 0.2 distance
        combined_score = variance_weight * variance_score + distance_weight * distance_score
        
        if combined_score > best_score:
            best_score = combined_score
            best_n_clusters = n_clusters
    
    print(f"Optimal number of clusters: {best_n_clusters}")
    
    # Fit with optimal number of clusters
    fa = FeatureAgglomeration(n_clusters=best_n_clusters, linkage='average')
    fa.fit(X_input)
    
    # Get cluster labels for each feature
    labels = fa.labels_
    
    # For each cluster, select the feature with highest variance
    selected_features = []
    feature_variances = X_input.var()
    
    for cluster_id in range(best_n_clusters):
        # Get features in this cluster
        cluster_mask = labels == cluster_id
        cluster_features = X_input.columns[cluster_mask]
        
        if len(cluster_features) > 0:
            # Select feature with highest variance in this cluster
            best_feature = feature_variances[cluster_features].idxmax()
            selected_features.append(best_feature)
    
    # Sort by variance and return top n_features
    selected_features = sorted(selected_features, key=lambda x: feature_variances[x], reverse=True)
    
    return selected_features[:n_features]

# Select top 7 features
fa_top7 = select_features_fa_pure(X, 7, variance_weight=0.8, distance_weight=0.2)
print(f"Top 7 features: {fa_top7}")

# Cross-validation with top 7 features
rf_fa = RandomForestClassifier(random_state=42)
cv_score_7 = cross_val_score(rf_fa, X[fa_top7], y, cv=5, scoring='accuracy').mean()
print(f"CV Score (7 features): {cv_score_7:.4f}")

# Remove highest feature and re-process reduced dataset
highest_feature = fa_top7[0]
X_reduced_fa = X.drop(columns=[highest_feature])
print(f"Removed feature: '{highest_feature}'")

# Re-select top 6 features from reduced dataset
fa_top6 = select_features_fa_pure(X_reduced_fa, 6, variance_weight=0.8, distance_weight=0.2)
print(f"Top 6 features (after re-processing): {fa_top6}")

results.append({
    'method': 'FA',
    'CV7': cv_score_7,
    'top_7_features': ', '.join(fa_top7),
    'top_6_features': ', '.join(fa_top6)
})

# ============================================================
# 6. Highly Variable Gene Selection (HVGS)
# ============================================================
print("\n" + "="*60)
print("6. Highly Variable Gene Selection (HVGS)")
print("="*60)

# HVGS is based on variance
feature_variances = X.var().sort_values(ascending=False)
hvgs_top7 = feature_variances.nlargest(7).index.tolist()
print(f"Top 7 features: {hvgs_top7}")

# Cross-validation with top 7 features using RF
rf_hvgs = RandomForestClassifier(random_state=42)
cv_score_7 = cross_val_score(rf_hvgs, X[hvgs_top7], y, cv=5, scoring='accuracy').mean()
print(f"CV Score (7 features): {cv_score_7:.4f}")

# Remove highest feature and re-calculate on reduced dataset
highest_feature = hvgs_top7[0]
X_reduced_hvgs = X.drop(columns=[highest_feature])
print(f"Removed feature: '{highest_feature}'")

# Re-calculate variance on reduced dataset and re-select top 6
feature_variances_reduced = X_reduced_hvgs.var().sort_values(ascending=False)
hvgs_top6 = feature_variances_reduced.nlargest(6).index.tolist()
print(f"Top 6 features (after re-calculation): {hvgs_top6}")

results.append({
    'method': 'HVGS',
    'CV7': cv_score_7,
    'top_7_features': ', '.join(hvgs_top7),
    'top_6_features': ', '.join(hvgs_top6)
})

# ============================================================
# 7. Spearman Correlation
# ============================================================
print("\n" + "="*60)
print("7. Spearman Correlation Feature Selection")
print("="*60)

# Calculate Spearman correlation between each feature and target
spearman_scores = {}
for col in X.columns:
    corr, _ = spearmanr(X[col], y)
    spearman_scores[col] = abs(corr)

spearman_importances = pd.Series(spearman_scores).sort_values(ascending=False)
spearman_top7 = spearman_importances.nlargest(7).index.tolist()
print(f"Top 7 features: {spearman_top7}")

# Cross-validation with top 7 features using RF
rf_spearman = RandomForestClassifier(random_state=42)
cv_score_7 = cross_val_score(rf_spearman, X[spearman_top7], y, cv=5, scoring='accuracy').mean()
print(f"CV Score (7 features): {cv_score_7:.4f}")

# Remove highest feature and re-calculate on reduced dataset
highest_feature = spearman_top7[0]
X_reduced_spearman = X.drop(columns=[highest_feature])
print(f"Removed feature: '{highest_feature}'")

# Re-calculate Spearman correlation on reduced dataset
spearman_scores_reduced = {}
for col in X_reduced_spearman.columns:
    corr, _ = spearmanr(X_reduced_spearman[col], y)
    spearman_scores_reduced[col] = abs(corr)

spearman_importances_reduced = pd.Series(spearman_scores_reduced).sort_values(ascending=False)
spearman_top6 = spearman_importances_reduced.nlargest(6).index.tolist()
print(f"Top 6 features (after re-calculation): {spearman_top6}")

results.append({
    'method': 'Spearman',
    'CV7': cv_score_7,
    'top_7_features': ', '.join(spearman_top7),
    'top_6_features': ', '.join(spearman_top6)
})

# ============================================================
# Create Summary Table and Save Results
# ============================================================
print("\n" + "="*60)
print("Summary Results")
print("="*60)

results_df = pd.DataFrame(results)
results_df['CV7'] = results_df['CV7'].round(4)

print("\n", results_df.to_string(index=False))

# Save to CSV
results_df.to_csv('result.csv', index=False)
print("\nResults saved to 'result.csv'")