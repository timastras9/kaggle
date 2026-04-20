"""
Playground Series S6E2 — Predicting Heart Disease
==================================================
Binary classification: predict probability of heart disease presence.
Metric: ROC AUC Score
Deadline: February 28, 2026

Usage:
    python3 main.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

DATA = Path("/Users/tim/kaggle/playground-s6e2")
SEED = 42
N_FOLDS = 10
N_SEEDS = 3  # multi-seed averaging

# ============================================================================
# STEP 1: Load Data
# ============================================================================
print("=" * 70)
print("STEP 1: Loading data")
print("=" * 70)

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
sample_sub = pd.read_csv(DATA / "sample_submission.csv")

# Encode target: Presence=1, Absence=0
target_map = {"Presence": 1, "Absence": 0}
train["target"] = train["Heart Disease"].map(target_map)

print(f"  Train: {train.shape}")
print(f"  Test: {test.shape}")
print(f"  Target distribution: {train['target'].value_counts().to_dict()}")

# ============================================================================
# STEP 2: Feature Engineering
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2: Feature engineering")
print("=" * 70)

feature_cols = [c for c in train.columns if c not in ["id", "Heart Disease", "target"]]
cat_cols = ["Chest pain type", "EKG results", "Slope of ST", "Thallium"]
binary_cols = ["Sex", "FBS over 120", "Exercise angina"]
numeric_cols = [c for c in feature_cols if c not in cat_cols and c not in binary_cols]


def add_features(df):
    """Add engineered features."""
    df = df.copy()

    # Interaction features (top correlated pairs)
    df["Age_x_MaxHR"] = df["Age"] * df["Max HR"]
    df["Age_x_Chol"] = df["Age"] * df["Cholesterol"]
    df["Age_x_BP"] = df["Age"] * df["BP"]
    df["ST_x_Slope"] = df["ST depression"] * df["Slope of ST"]
    df["Vessels_x_Thal"] = df["Number of vessels fluro"] * df["Thallium"]
    df["Angina_x_ST"] = df["Exercise angina"] * df["ST depression"]
    df["Age_x_Vessels"] = df["Age"] * df["Number of vessels fluro"]
    df["Sex_x_Age"] = df["Sex"] * df["Age"]
    df["Angina_x_Slope"] = df["Exercise angina"] * df["Slope of ST"]
    df["ChestPain_x_Thal"] = df["Chest pain type"] * df["Thallium"]
    df["Vessels_x_Angina"] = df["Number of vessels fluro"] * df["Exercise angina"]
    df["Sex_x_Thal"] = df["Sex"] * df["Thallium"]

    # Ratio features
    df["HR_per_Age"] = df["Max HR"] / (df["Age"] + 1)
    df["BP_per_Chol"] = df["BP"] / (df["Cholesterol"] + 1)
    df["ST_per_HR"] = df["ST depression"] / (df["Max HR"] + 1)

    # Polynomial features for top predictors
    df["Thal_sq"] = df["Thallium"] ** 2
    df["Vessels_sq"] = df["Number of vessels fluro"] ** 2
    df["ST_sq"] = df["ST depression"] ** 2

    # Risk score combining top correlated features
    df["RiskScore"] = (
        df["Thallium"] / 7.0
        + df["Chest pain type"] / 4.0
        + df["Exercise angina"]
        + (1 - df["Max HR"] / 202.0)
        + df["Number of vessels fluro"] / 3.0
        + df["ST depression"] / 6.2
    )

    # Cardiac risk factors composite
    df["CardiacRisk"] = (
        df["Sex"]
        + (df["Age"] > 55).astype(int)
        + (df["BP"] > 140).astype(int)
        + (df["Cholesterol"] > 240).astype(int)
        + df["FBS over 120"]
    )

    return df


def add_target_encoding(train_df, test_df, cat_columns, target_col, n_folds=5):
    """Add target-encoded features using OOF to prevent leakage."""
    train_df = train_df.copy()
    test_df = test_df.copy()

    global_mean = train_df[target_col].mean()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)

    for col in cat_columns:
        te_col = f"{col}_TE"
        train_df[te_col] = global_mean
        test_means = train_df.groupby(col)[target_col].mean()

        # OOF target encoding for train
        for tr_idx, va_idx in skf.split(train_df, train_df[target_col]):
            means = train_df.iloc[tr_idx].groupby(col)[target_col].mean()
            train_df.loc[train_df.index[va_idx], te_col] = (
                train_df.iloc[va_idx][col].map(means).fillna(global_mean)
            )

        # Full target encoding for test
        test_df[te_col] = test_df[col].map(test_means).fillna(global_mean)

    return train_df, test_df


train = add_features(train)
test = add_features(test)

# Target encoding on categorical columns
te_cols = ["Chest pain type", "EKG results", "Slope of ST", "Thallium",
           "Number of vessels fluro", "Sex"]
train, test = add_target_encoding(train, test, te_cols, "target")

all_feature_cols = [c for c in train.columns if c not in ["id", "Heart Disease", "target"]]
print(f"  Total features after engineering: {len(all_feature_cols)}")

X = train[all_feature_cols].values
y = train["target"].values
X_test = test[all_feature_cols].values

# ============================================================================
# STEP 3: Multi-Seed K-Fold Training
# ============================================================================
print("\n" + "=" * 70)
print(f"STEP 3: Training with {N_FOLDS}-fold CV x {N_SEEDS} seeds")
print("=" * 70)

# Accumulators across seeds
oof_xgb = np.zeros(len(X))
oof_lgb = np.zeros(len(X))
oof_cb = np.zeros(len(X))
oof_lr = np.zeros(len(X))
test_xgb = np.zeros(len(X_test))
test_lgb = np.zeros(len(X_test))
test_cb = np.zeros(len(X_test))
test_lr = np.zeros(len(X_test))

for seed_idx in range(N_SEEDS):
    cur_seed = SEED + seed_idx * 100
    print(f"\n  --- Seed {seed_idx+1}/{N_SEEDS} (random_state={cur_seed}) ---")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=cur_seed)

    seed_oof_xgb = np.zeros(len(X))
    seed_oof_lgb = np.zeros(len(X))
    seed_oof_cb = np.zeros(len(X))
    seed_oof_lr = np.zeros(len(X))
    seed_test_xgb = np.zeros(len(X_test))
    seed_test_lgb = np.zeros(len(X_test))
    seed_test_cb = np.zeros(len(X_test))
    seed_test_lr = np.zeros(len(X_test))

    xgb_aucs, lgb_aucs, cb_aucs, lr_aucs = [], [], [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        # --- XGBoost ---
        xgb_model = xgb.XGBClassifier(
            n_estimators=2000,
            max_depth=5,
            learning_rate=0.02,
            subsample=0.8,
            colsample_bytree=0.5,
            min_child_weight=5,
            reg_lambda=3.0,
            reg_alpha=0.1,
            eval_metric="auc",
            early_stopping_rounds=150,
            verbosity=0,
            random_state=cur_seed + fold,
            tree_method="hist",
        )
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        seed_oof_xgb[va_idx] = xgb_model.predict_proba(X_va)[:, 1]
        seed_test_xgb += xgb_model.predict_proba(X_test)[:, 1] / N_FOLDS

        # --- LightGBM ---
        lgb_model = lgb.LGBMClassifier(
            n_estimators=2000,
            max_depth=6,
            learning_rate=0.02,
            subsample=0.8,
            colsample_bytree=0.5,
            min_child_samples=20,
            reg_lambda=3.0,
            reg_alpha=0.1,
            num_leaves=40,
            verbosity=-1,
            random_state=cur_seed + fold,
        )
        lgb_model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        seed_oof_lgb[va_idx] = lgb_model.predict_proba(X_va)[:, 1]
        seed_test_lgb += lgb_model.predict_proba(X_test)[:, 1] / N_FOLDS

        # --- CatBoost ---
        cb_model = CatBoostClassifier(
            iterations=2000,
            depth=6,
            learning_rate=0.03,
            l2_leaf_reg=3.0,
            subsample=0.8,
            eval_metric="AUC",
            early_stopping_rounds=150,
            verbose=0,
            random_seed=cur_seed + fold,
        )
        cb_model.fit(X_tr, y_tr, eval_set=(X_va, y_va), verbose=False)
        seed_oof_cb[va_idx] = cb_model.predict_proba(X_va)[:, 1]
        seed_test_cb += cb_model.predict_proba(X_test)[:, 1] / N_FOLDS

        # --- Logistic Regression ---
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        X_test_s = scaler.transform(X_test)
        lr_model = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
        lr_model.fit(X_tr_s, y_tr)
        seed_oof_lr[va_idx] = lr_model.predict_proba(X_va_s)[:, 1]
        seed_test_lr += lr_model.predict_proba(X_test_s)[:, 1] / N_FOLDS

        xgb_aucs.append(roc_auc_score(y_va, seed_oof_xgb[va_idx]))
        lgb_aucs.append(roc_auc_score(y_va, seed_oof_lgb[va_idx]))
        cb_aucs.append(roc_auc_score(y_va, seed_oof_cb[va_idx]))
        lr_aucs.append(roc_auc_score(y_va, seed_oof_lr[va_idx]))

    print(f"    XGB:  {np.mean(xgb_aucs):.5f}  LGB: {np.mean(lgb_aucs):.5f}  "
          f"CB: {np.mean(cb_aucs):.5f}  LR: {np.mean(lr_aucs):.5f}")

    # Average across seeds
    oof_xgb += seed_oof_xgb / N_SEEDS
    oof_lgb += seed_oof_lgb / N_SEEDS
    oof_cb += seed_oof_cb / N_SEEDS
    oof_lr += seed_oof_lr / N_SEEDS
    test_xgb += seed_test_xgb / N_SEEDS
    test_lgb += seed_test_lgb / N_SEEDS
    test_cb += seed_test_cb / N_SEEDS
    test_lr += seed_test_lr / N_SEEDS

print(f"\n  Multi-seed averaged OOF AUC:")
print(f"    XGB:  {roc_auc_score(y, oof_xgb):.5f}")
print(f"    LGB:  {roc_auc_score(y, oof_lgb):.5f}")
print(f"    CB:   {roc_auc_score(y, oof_cb):.5f}")
print(f"    LR:   {roc_auc_score(y, oof_lr):.5f}")

# ============================================================================
# STEP 4: Ensemble
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4: Ensemble optimization")
print("=" * 70)

# Stacking meta-learner
meta_X = np.column_stack([oof_xgb, oof_lgb, oof_cb, oof_lr])
meta_X_test = np.column_stack([test_xgb, test_lgb, test_cb, test_lr])

meta_model = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
meta_model.fit(meta_X, y)
meta_oof = meta_model.predict_proba(meta_X)[:, 1]
meta_test = meta_model.predict_proba(meta_X_test)[:, 1]
meta_auc = roc_auc_score(y, meta_oof)
print(f"  Stacking meta-learner AUC: {meta_auc:.5f}")
print(f"  Coefficients: {meta_model.coef_[0].round(4)} (XGB, LGB, CB, LR)")

# Grid search for best weighted blend
best_auc = 0
best_w = None
for w1 in np.arange(0.05, 0.6, 0.05):
    for w2 in np.arange(0.05, 0.6, 0.05):
        for w3 in np.arange(0.05, 0.6, 0.05):
            w4 = 1 - w1 - w2 - w3
            if w4 < 0.01:
                continue
            blend = w1 * oof_xgb + w2 * oof_lgb + w3 * oof_cb + w4 * oof_lr
            auc = roc_auc_score(y, blend)
            if auc > best_auc:
                best_auc = auc
                best_w = (w1, w2, w3, w4)

print(f"  Best weighted blend AUC: {best_auc:.5f}")
print(f"    XGB={best_w[0]:.2f}, LGB={best_w[1]:.2f}, CB={best_w[2]:.2f}, LR={best_w[3]:.2f}")

# Simple average
avg_oof = (oof_xgb + oof_lgb + oof_cb + oof_lr) / 4
avg_auc = roc_auc_score(y, avg_oof)
print(f"  Simple average AUC: {avg_auc:.5f}")

# Pick the best method
results = {
    "stacking": (meta_auc, meta_test),
    "weighted": (best_auc, best_w[0]*test_xgb + best_w[1]*test_lgb + best_w[2]*test_cb + best_w[3]*test_lr),
    "average": (avg_auc, (test_xgb + test_lgb + test_cb + test_lr) / 4),
}
best_method = max(results, key=lambda k: results[k][0])
final_auc, final_pred = results[best_method]
print(f"\n  Best method: {best_method} (AUC={final_auc:.5f})")

# ============================================================================
# STEP 5: Feature Importance
# ============================================================================
print("\n" + "=" * 70)
print("STEP 5: Feature importance (last XGB model)")
print("=" * 70)

importances = xgb_model.feature_importances_
top_idx = np.argsort(importances)[::-1][:15]
for rank, i in enumerate(top_idx):
    print(f"  {rank+1:>2}. {all_feature_cols[i]:<25} {importances[i]:.4f}")

# ============================================================================
# STEP 6: Generate Submission
# ============================================================================
print("\n" + "=" * 70)
print("STEP 6: Generating submission")
print("=" * 70)

submission = pd.DataFrame({
    "id": test["id"],
    "Heart Disease": final_pred,
})

output_path = DATA / "submission.csv"
submission.to_csv(output_path, index=False)

print(f"  Written to: {output_path}")
print(f"  Shape: {submission.shape}")
print(f"  Prediction stats:")
print(f"    Mean:   {final_pred.mean():.4f}")
print(f"    Std:    {final_pred.std():.4f}")
print(f"    Min:    {final_pred.min():.4f}")
print(f"    Max:    {final_pred.max():.4f}")

assert len(submission) == len(sample_sub), f"Expected {len(sample_sub)} rows, got {len(submission)}"
assert submission["Heart Disease"].isna().sum() == 0, "Found NaN predictions!"

print("\n" + "=" * 70)
print("DONE! Ready for Kaggle upload.")
print("=" * 70)
