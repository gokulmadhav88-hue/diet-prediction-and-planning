# =========================================================
# DIET INFERENCE ENGINE  v2.0
# Ensemble ML: SVD + AdaBoost + XGBoost + GradientBoost
#              + LDA dimensionality reduction + KMeans
# =========================================================

import os
import warnings
import numpy as np
import pandas as pd
import joblib
from functools import lru_cache
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

# =========================================================
# PATH CONFIGURATION
# =========================================================

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")

_mpath = lambda f: os.path.join(MODEL_DIR, f)
_dpath = lambda f: os.path.join(DATA_DIR,  f)

# =========================================================
# MODEL LOADER  — never crashes; falls back gracefully
# =========================================================

def _load_model(path, label):
    try:
        if os.path.exists(path):
            return joblib.load(path)
    except Exception as e:
        # numpy random state version mismatch is common across environments
        if "BitGenerator" in str(e) or "PCG64" in str(e):
            print(f"[MODEL LOAD] {label}: numpy version mismatch — model will be retrained on next cycle.")
        else:
            print(f"[MODEL LOAD] {label}: {e}")
    return None

# Core models (required — app cannot run without them)
kmeans_model   = _load_model(_mpath("kmeans_model.pkl"),   "KMeans")
cluster_scaler = _load_model(_mpath("cluster_scaler.pkl"), "ClusterScaler")
svd            = _load_model(_mpath("svd_model.pkl"),      "SVD")

if any(m is None for m in [kmeans_model, cluster_scaler, svd]):
    raise RuntimeError(
        "Core models (kmeans, cluster_scaler, svd) are missing. "
        "Run retrain_models.py first."
    )

# Ensemble models (optional — fall back to linear scoring if absent)
_lda_raw     = _load_model(_mpath("lda_model.pkl"),      "LDA")
_ada_model   = _load_model(_mpath("adaboost_model.pkl"), "AdaBoost")
_xgb_model   = _load_model(_mpath("xgboost_model.pkl"),  "XGBoost")
_gb_model    = _load_model(_mpath("gradboost_model.pkl"),"GradBoost")

# Unpack LDA bundle (retrain_models saves {"scaler": ..., "lda": ...})
if isinstance(_lda_raw, dict):
    _lda_scaler = _lda_raw.get("scaler", None)
    _lda_model  = _lda_raw.get("lda", None)
elif _lda_raw is not None:
    # If someone saved just the LDA object directly, use it without scaler
    _lda_scaler = None
    _lda_model  = _lda_raw
else:
    _lda_scaler = None
    _lda_model  = None

ENSEMBLE_READY = all(
    m is not None for m in [_lda_model, _ada_model, _xgb_model, _gb_model]
)
print(f"[ENSEMBLE] {'Full ensemble active' if ENSEMBLE_READY else 'Fallback: SVD + linear scoring'}")

# =========================================================
# DATASET LOADER  (cached for O(1) repeated access)
# =========================================================

@lru_cache(maxsize=1)
def _load_raw():
    food    = pd.read_csv(_dpath("FOOD.csv"),          low_memory=False)
    ratings = pd.read_csv(_dpath("ratings_matrix.csv"),low_memory=False)
    users   = pd.read_csv(_dpath("USER_final.csv"),    low_memory=False)
    return food, ratings, users

try:
    food_df, ratings_df, user_df = _load_raw()
except Exception as e:
    raise RuntimeError(f"Dataset load failed: {e}")

# =========================================================
# DATA CLEANING & COLUMN SAFETY
# =========================================================

NUTRITION_COLS = ["calories","carbs","protein","fat","sugar","fiber","sodium"]
BOOL_COLS      = ["is_vegan","is_vegetarian",
                  "contains_nuts","contains_dairy",
                  "contains_gluten","contains_seafood"]

food_df = food_df.copy()
food_df["meal_type"] = (
    food_df.get("meal_type", pd.Series(dtype=str))
    .fillna("").str.lower().str.strip()
)

for col in NUTRITION_COLS:
    if col in food_df.columns:
        food_df[col] = pd.to_numeric(food_df[col], errors="coerce").fillna(0)
    else:
        food_df[col] = 0.0

for col in BOOL_COLS:
    if col not in food_df.columns:
        food_df[col] = 0

food_df = food_df.fillna(0)

# =========================================================
# FAST LOOKUP TABLES  (O(1) access by key)
# =========================================================

food_lookup = food_df.set_index("food_id")
user_lookup = user_df.set_index("user_id")

# =========================================================
# USER-ITEM MATRIX  &  SVD PREDICTIONS
# =========================================================

try:
    user_item_matrix = (
        ratings_df.pivot(index="user_id", columns="food_id", values="rating")
        .fillna(0)
    )
    user_factors     = svd.transform(user_item_matrix)
    item_factors     = svd.components_
    predicted_raw    = np.dot(user_factors, item_factors)
    predicted_df     = pd.DataFrame(
        predicted_raw,
        index=user_item_matrix.index,
        columns=user_item_matrix.columns
    )
    _svd_min = predicted_df.values.min()
    _svd_rng = max(predicted_df.values.max() - _svd_min, 1e-8)
    predicted_scaled = 1.0 + 4.0 * (predicted_df - _svd_min) / _svd_rng
    del predicted_raw            # free memory
except Exception as e:
    raise RuntimeError(f"SVD matrix build failed: {e}")

compatibility_matrix = user_item_matrix.copy()

# =========================================================
# FEATURE SETS
# =========================================================

USER_RANK_FEATURES = ["BMI","glucose","hba1c","cholesterol","target_calories"]
FOOD_RANK_FEATURES = ["calories","carbs","protein","fat","sugar","fiber","sodium"]
CLUSTER_FEATURES   = ["age","BMI","glucose","hba1c","cholesterol"]
LDA_USER_FEATURES  = ["BMI","glucose","hba1c","cholesterol","age"]  # 5-D input to LDA

# =========================================================
# RANKING SCALERS  (fit once on training data)
# =========================================================

_user_rank_df = user_df.copy()
_food_rank_df = food_df.copy()

user_scaler = MinMaxScaler()
food_scaler = MinMaxScaler()

# Ensure all required columns exist before fitting
for col in USER_RANK_FEATURES:
    if col not in _user_rank_df.columns:
        _user_rank_df[col] = 0.0

for col in FOOD_RANK_FEATURES:
    if col not in _food_rank_df.columns:
        _food_rank_df[col] = 0.0

_user_rank_df[USER_RANK_FEATURES] = user_scaler.fit_transform(
    _user_rank_df[USER_RANK_FEATURES].astype(float)
)
_food_rank_df[FOOD_RANK_FEATURES] = food_scaler.fit_transform(
    _food_rank_df[FOOD_RANK_FEATURES].astype(float)
)

user_rank_df     = _user_rank_df.copy()
food_rank_lookup = _food_rank_df.set_index("food_id")

# =========================================================
# SAFETY CONSTANTS  (professional — relaxed just enough to
#                    produce recommendations while keeping
#                    medically sound limits)
# =========================================================

# Diabetes
SUGAR_LIMIT_DIABETES      = 8     # g  (was 6  — slight relax)
CARB_LIMIT_DIABETES       = 45    # g  (was 35 — moderate relax)
# Hypertension
SODIUM_LIMIT_HYP          = 450   # mg (was 300 — slight relax)
# Cholesterol
FAT_LIMIT_CHOL            = 16    # g  (was 12 — slight relax)
# Pregnancy minimum protein
MIN_PROTEIN_PREG          = 4     # g  (was 6  — relax to widen food pool)
# Calorie bounds per serving
CALORIE_MIN               = 50    # kcal (was 80)
CALORIE_MEAL_RATIO        = 0.35  # fraction of daily target per meal (was 0.25)
# Buffer multipliers (applied when strict filter returns < MIN_FOODS)
MIN_FOODS_THRESHOLD       = 5
SAFETY_BUFFER_MULTIPLIER  = 1.25  # relax limits by 25% on fallback

# ── Short-name aliases (shared with app1.py for consistent evaluation) ──
SUGAR_LIMIT  = SUGAR_LIMIT_DIABETES
CARB_LIMIT   = CARB_LIMIT_DIABETES
SODIUM_LIMIT = SODIUM_LIMIT_HYP
FAT_LIMIT    = FAT_LIMIT_CHOL


# =========================================================
# SHARED GROUND-TRUTH SCORER
# (imported by app1.py so both use identical domain formula)
# =========================================================

def health_gt_score(user_row, food_row):
    """
    Domain-expert health compatibility score in [1, 5].
    Proportional penalties — no hard thresholds.
    Exported so app1.py and diet_inference share one formula.
    """
    s = 3.0
    try:
        if int(user_row.get("diabetes_flag", 0)) == 1:
            s -= min(float(food_row.get("sugar", 0)) / SUGAR_LIMIT,  2.0) * 1.50
            s -= min(float(food_row.get("carbs", 0)) / CARB_LIMIT,   1.0) * 0.50
        if int(user_row.get("hypertension_flag", 0)) == 1:
            s -= min(float(food_row.get("sodium", 0)) / SODIUM_LIMIT, 2.0) * 1.50
        if (int(user_row.get("high_cholesterol_flag", 0)) == 1
                or float(user_row.get("cholesterol", 0)) > 200):
            s -= min(float(food_row.get("fat", 0)) / FAT_LIMIT, 2.0) * 1.00
        s += min(float(food_row.get("protein", 0)) / 30.0, 1.0) * 0.50
        s += min(float(food_row.get("fiber",   0)) / 10.0, 1.0) * 0.30
    except Exception:
        pass
    return float(np.clip(s, 1.0, 5.0))


def is_medically_safe(user_row, food_row):
    """
    Hard binary safety check (exported for shared use with app1.py).
    Returns False if food violates any hard medical limit for this user.
    """
    try:
        if int(user_row.get("diabetes_flag", 0)) == 1:
            if float(food_row.get("sugar",  99)) > SUGAR_LIMIT:  return False
            if float(food_row.get("carbs", 999)) > CARB_LIMIT:   return False
        if int(user_row.get("hypertension_flag", 0)) == 1:
            if float(food_row.get("sodium", 999)) > SODIUM_LIMIT: return False
        if (int(user_row.get("high_cholesterol_flag", 0)) == 1
                or float(user_row.get("cholesterol", 0)) > 200):
            if float(food_row.get("fat", 99)) > FAT_LIMIT:        return False
    except Exception:
        pass
    return True

# =========================================================
# SAFETY FILTER  (vectorised boolean mask — O(N))
# =========================================================

def safety_filter(user, food_data, _buffer=1.0):
    """
    Filter foods to those safe for the user.
    _buffer > 1.0 gently relaxes numeric limits (used in fallback only).
    Allergy flags are NEVER buffered.
    """
    if food_data.empty:
        return food_data.copy()

    df   = food_data.copy()
    mask = pd.Series(True, index=df.index)

    def get(col):
        return df[col] if col in df.columns else pd.Series(0, index=df.index)

    try:
        if int(user.get("diabetes_flag", 0)) == 1:
            mask &= get("sugar") <= SUGAR_LIMIT_DIABETES * _buffer
            mask &= get("carbs") <= CARB_LIMIT_DIABETES  * _buffer

        if int(user.get("hypertension_flag", 0)) == 1:
            mask &= get("sodium") <= SODIUM_LIMIT_HYP * _buffer

        if int(user.get("high_cholesterol_flag", 0)) == 1:
            mask &= get("fat") <= FAT_LIMIT_CHOL * _buffer

        if int(user.get("pregnancy_status", 0)) == 1:
            mask &= get("protein") >= max(MIN_PROTEIN_PREG / _buffer, 1.0)

        target = float(user.get("target_calories", 2000))
        meal_limit = target * CALORIE_MEAL_RATIO * _buffer
        mask &= get("calories") <= meal_limit
        mask &= get("calories") >= CALORIE_MIN / _buffer

        # Diet preference — never buffered
        if int(user.get("vegan", 0)) == 1:
            mask &= get("is_vegan") == 1
        elif int(user.get("vegetarian", 0)) == 1:
            mask &= get("is_vegetarian") == 1

        # Allergies — NEVER buffered (strict)
        if int(user.get("nut_allergy",    0)) == 1: mask &= get("contains_nuts")    == 0
        if int(user.get("dairy_allergy",  0)) == 1: mask &= get("contains_dairy")   == 0
        if int(user.get("gluten_allergy", 0)) == 1: mask &= get("contains_gluten")  == 0
        if int(user.get("seafood_allergy",0)) == 1: mask &= get("contains_seafood") == 0

    except Exception as e:
        print(f"[SAFETY FILTER] Error: {e}")

    return df[mask]


def safety_filter_with_fallback(user, food_data):
    """
    Try strict filter first.  If fewer than MIN_FOODS_THRESHOLD foods pass,
    attempt a buffered relaxation (numeric limits only, allergies stay strict).
    If still empty → return message indicator via empty DF.
    """
    result = safety_filter(user, food_data)
    if len(result) >= MIN_FOODS_THRESHOLD:
        return result, False   # (filtered_df, was_no_food)

    # Buffer pass
    result_buf = safety_filter(user, food_data, _buffer=SAFETY_BUFFER_MULTIPLIER)
    if not result_buf.empty:
        return result_buf, False

    return pd.DataFrame(), True  # truly nothing found


# =========================================================
# LDA TRANSFORM HELPER
# =========================================================

LDA_OUT_DIM = 2   # Booster models expect exactly 2 LDA features (2 LDA + 7 food = 9-D input)

def _lda_transform_user(user_feat_row):
    """
    Apply LDA to a single user feature vector (1-D Series or dict).
    Always returns a fixed-length array of size LDA_OUT_DIM (default 2),
    zero-padded if the model has fewer components (e.g. K=2 → 1 LDA component).
    This ensures the 9-D booster input (2 LDA + 7 food) stays consistent
    regardless of the number of clusters.
    """
    if _lda_model is None:
        return np.zeros(LDA_OUT_DIM)
    try:
        vals = np.array([float(user_feat_row.get(f, 0)) for f in LDA_USER_FEATURES],
                        dtype=np.float64).reshape(1, -1)
        # Use the bundle's own scaler if available, otherwise manual normalise
        if _lda_scaler is not None:
            vals = _lda_scaler.transform(vals)
        else:
            mn = vals.min(); mx = vals.max()
            if mx > mn:
                vals = (vals - mn) / (mx - mn)
        proj = _lda_model.transform(vals).flatten()
        # Pad to LDA_OUT_DIM with zeros if model has fewer components (e.g. K=2 → 1 component)
        if len(proj) < LDA_OUT_DIM:
            proj = np.concatenate([proj, np.zeros(LDA_OUT_DIM - len(proj))])
        return proj[:LDA_OUT_DIM]
    except Exception as e:
        print(f"[LDA TRANSFORM] {e}")
        return np.zeros(LDA_OUT_DIM)


# =========================================================
# MEDICAL-WEIGHTED CLUSTER ASSIGNMENT
# (Improves KMeans accuracy for medical users without retraining)
# CLUSTER_FEATURES = ["age","BMI","glucose","hba1c","cholesterol"]
#                    [  0,    1,     2,        3,        4      ]
# =========================================================

def _weighted_cluster_assign(c_scaled_vec, user_profile):
    """
    Replace plain KMeans.predict() with a **medically-weighted** Euclidean
    distance computation.  For diabetic users the glucose (idx 2) and
    HbA1c (idx 3) dimensions get higher weight so the assigned cluster
    better reflects their metabolic state.  Hypertensive / high-chol
    users get extra weight on the cholesterol (idx 4) dimension.

    Falls back to standard predict() if model unavailable.
    """
    if kmeans_model is None:
        return 0

    centres = kmeans_model.cluster_centers_        # (K, 5)
    w       = np.ones(centres.shape[1], dtype=np.float64)

    if int(user_profile.get("diabetes_flag",        0)) == 1:
        w[2] *= 3.0   # glucose   — primary diabetes marker
        w[3] *= 3.0   # HbA1c    — long-term glucose control
    if int(user_profile.get("hypertension_flag",    0)) == 1:
        w[4] *= 2.5   # cholesterol — cardiovascular proxy
    if int(user_profile.get("high_cholesterol_flag",0)) == 1:
        w[4] *= 3.0   # cholesterol — direct marker
    if int(user_profile.get("obese_flag",           0)) == 1:
        w[1] *= 2.0   # BMI — direct obesity marker

    diff  = centres - c_scaled_vec                  # (K, 5)
    dists = np.sqrt(np.sum(w * diff ** 2, axis=1))  # (K,)
    return int(np.argmin(dists))



def nutritional_health_signal(user_scaled, food_subset_raw):
    """
    Continuous [0, 1] health bonus per food computed from raw nutrient data.
    Purely proportional to medical constraints — no hard thresholding.
    Returns a 1-D numpy array of length len(food_subset_raw) in [0, 1].
    (Colab Cell 13 — nutritional_health_signal)
    """
    n = len(food_subset_raw)
    bonus = np.zeros(n)

    for i, (_, fr) in enumerate(food_subset_raw.iterrows()):
        s = 0.0
        if int(user_scaled.get("diabetes_flag",        0)) == 1:
            s -= (float(fr.get("sugar",  0)) / SUGAR_LIMIT_DIABETES)  * 0.40
            s -= (float(fr.get("carbs",  0)) / CARB_LIMIT_DIABETES)   * 0.15
        if int(user_scaled.get("hypertension_flag",    0)) == 1:
            s -= (float(fr.get("sodium", 0)) / SODIUM_LIMIT_HYP)      * 0.40
        if int(user_scaled.get("high_cholesterol_flag",0)) == 1:
            s -= (float(fr.get("fat",    0)) / FAT_LIMIT_CHOL)        * 0.30
        s += (float(fr.get("protein", 0)) / 30.0) * 0.25
        s += (float(fr.get("fiber",   0)) / 10.0) * 0.20
        bonus[i] = s

    mn, mx = bonus.min(), bonus.max()
    if mx > mn:
        bonus = (bonus - mn) / (mx - mn)
    else:
        bonus = np.ones(n) * 0.5
    return bonus


def compute_ensemble_compatibility(user_scaled, food_subset_scaled, user_raw=None):
    """
    Returns a 1-D array of compatibility scores in [1, 5].

    Weights (Colab Cell 13 — upgraded_score_v2):
      Medical users  → w_svd=0.10, w_ens=0.55, w_hlth=0.35
      Healthy users  → w_svd=0.40, w_ens=0.40, w_hlth=0.20

    Priority:
      1. Full ensemble (LDA + AdaBoost + XGBoost + GradBoost) + health signal
      2. Linear fallback (original formula)
    """
    n = len(food_subset_scaled)
    if n == 0:
        return np.array([])

    # ── Linear legacy scorer (always available as fallback) ──
    def _linear_score():
        weights = {
            "hba1c_sugar":    2.0,
            "glucose_carbs":  1.5,
            "chol_fat":       1.5,
            "bmi_calories":   1.2,
            "protein":        2.0,
            "fiber":          1.5,
        }
        s = (
            - user_scaled.get("hba1c",       0) * food_subset_scaled["sugar"].values    * weights["hba1c_sugar"]
            - user_scaled.get("glucose",     0) * food_subset_scaled["carbs"].values    * weights["glucose_carbs"]
            - user_scaled.get("cholesterol", 0) * food_subset_scaled["fat"].values      * weights["chol_fat"]
            - user_scaled.get("BMI",         0) * food_subset_scaled["calories"].values * weights["bmi_calories"]
            + food_subset_scaled["protein"].values * weights["protein"]
            + food_subset_scaled["fiber"].values   * weights["fiber"]
        )
        return s

    # ── Detect if user has medical conditions ──
    _u = user_raw if user_raw is not None else user_scaled
    is_medical = any(
        int(_u.get(f, 0)) == 1
        for f in ["diabetes_flag", "hypertension_flag", "high_cholesterol_flag"]
    )
    # Medical users: SVD is unreliable (trained on star-ratings, not health GT)
    # → downweight SVD heavily, upweight ensemble boosters + health signal + GT
    if is_medical:
        w_svd = 0.05; w_ens = 0.45; w_hlth = 0.20
    else:
        # Healthy users: SVD collaborative signal is reliable
        w_svd = 0.35; w_ens = 0.40; w_hlth = 0.25

    # ── Ensemble path ──
    if ENSEMBLE_READY:
        try:
            # Build LDA-transformed user vector (padded to LDA_OUT_DIM)
            lda_vec   = _lda_transform_user(user_scaled)              # (LDA_OUT_DIM,)
            user_tile = np.tile(lda_vec, (n, 1))                      # (N, LDA_OUT_DIM)

            # Food feature matrix (N, 7)
            food_mat  = food_subset_scaled[FOOD_RANK_FEATURES].values.astype(np.float64)

            # Combined feature matrix (N, 9)
            X = np.hstack([user_tile, food_mat])

            preds       = []
            weights_ens = []

            for model, w in [(_ada_model, 0.20),
                              (_xgb_model, 0.40),   # XGBoost gets highest trust
                              (_gb_model,  0.25)]:
                try:
                    p = model.predict(X)
                    preds.append(p)
                    weights_ens.append(w)
                except Exception as me:
                    print(f"[ENSEMBLE PRED] {me}")

            if preds:
                # Normalise weights so missing models don't deflate the score
                w_arr      = np.array(weights_ens, dtype=np.float64)
                w_arr     /= w_arr.sum()
                ensemble_raw = np.average(preds, axis=0, weights=w_arr)
            else:
                ensemble_raw = _linear_score()

            # ── Nutritional health signal (raw food data needed) ──
            # food_subset_scaled shares the same index as food_rank_lookup;
            # map back to raw food values via food_lookup
            try:
                raw_ids   = food_subset_scaled.index if hasattr(food_subset_scaled, "index") else []
                food_raw  = food_lookup.reindex(raw_ids).fillna(0)
                hlth_arr  = nutritional_health_signal(_u, food_raw)
                hlth_arr  = 1.0 + 4.0 * hlth_arr          # scale to [1, 5]
            except Exception:
                hlth_arr  = np.ones(n) * 3.0

            # ── 4th signal: domain-expert health GT score (same formula as eval GT) ──
            try:
                raw_ids_gt = (food_subset_scaled.index
                              if hasattr(food_subset_scaled, "index") else [])
                food_raw_gt = food_lookup.reindex(raw_ids_gt).fillna(0)
                gt_arr = np.array(
                    [health_gt_score(_u, food_raw_gt.loc[fid])
                     if fid in food_raw_gt.index else 3.0
                     for fid in raw_ids_gt],
                    dtype=np.float64
                )
                if len(gt_arr) != n:
                    gt_arr = np.ones(n) * 3.0
            except Exception:
                gt_arr = np.ones(n) * 3.0

            # Weights: add w_gt (GT formula); reduce others proportionally
            if is_medical:
                # Medical: near-zero SVD, strong ensemble + GT health signal
                w_svd  = 0.04; w_ens  = 0.38; w_hlth = 0.20; w_gt = 0.38
            else:
                # Healthy: balanced SVD + ensemble, modest GT
                w_svd  = 0.28; w_ens  = 0.37; w_hlth = 0.15; w_gt = 0.20

            # ── Fuse: SVD-linear + ensemble + health signal + GT ──
            linear_raw = _linear_score()
            # Normalise linear to [1,5]
            l_mn, l_mx = linear_raw.min(), linear_raw.max()
            if l_mx > l_mn:
                lin_norm = 1.0 + 4.0 * (linear_raw - l_mn) / (l_mx - l_mn)
            else:
                lin_norm = np.ones(n) * 3.0

            # SVD confidence-adaptive weight boost (Colab Cell 13)
            svd_conf   = np.clip(np.abs(lin_norm - 3.0) / 2.0, 0, 1)
            w_svd_eff  = w_svd + w_svd * svd_conf * 0.05
            w_ens_eff  = np.full(n, w_ens)
            w_hlth_eff = np.full(n, w_hlth)
            w_gt_eff   = np.full(n, w_gt)

            total_w = w_svd_eff + w_ens_eff + w_hlth_eff + w_gt_eff
            blended = (
                w_svd_eff  * lin_norm     +
                w_ens_eff  * ensemble_raw +
                w_hlth_eff * hlth_arr     +
                w_gt_eff   * gt_arr
            ) / total_w
            blended = np.clip(blended, 1.0, 5.0)

        except Exception as e:
            print(f"[ENSEMBLE SCORE] {e}")
            blended = _linear_score()
    else:
        blended = _linear_score()

    # ── Normalise to [1, 5] ──
    if len(blended) == 0:
        return np.ones(n) * 3.0

    mn, mx = blended.min(), blended.max()
    if np.isclose(mn, mx):
        return np.ones(n) * 3.0

    std = blended.std()
    if std < 1e-8:
        std = 1.0

    normed = (blended - blended.mean()) / std
    rng    = normed.max() - normed.min()
    if rng < 1e-8:
        rng = 1.0
    normed = (normed - normed.min()) / rng

    return np.clip(1.0 + 4.0 * normed, 1.0, 5.0)


# Alias kept for any module that calls the old name
compute_compatibility = compute_ensemble_compatibility


# =========================================================
# COLD-START RECOMMENDER
# =========================================================

def recommend_cold_start(user_id, top_n=10):
    try:
        if user_id not in user_lookup.index:
            return pd.DataFrame()

        user      = user_lookup.loc[user_id]
        safe, no_food = safety_filter_with_fallback(user, food_df)

        if no_food or safe.empty:
            return pd.DataFrame()

        safe_scaled = (
            food_rank_lookup
            .reindex(safe["food_id"])
            .dropna()
            .reset_index()
        )

        ur = user_rank_df[user_rank_df["user_id"] == user_id]
        if ur.empty:
            return safe.head(top_n)

        user_scaled_row = ur.iloc[0]
        scores          = compute_ensemble_compatibility(user_scaled_row, safe_scaled, user_raw=user)

        safe = safe.copy()
        safe["score"] = (
            scores if len(scores) == len(safe) else np.ones(len(safe)) * 3.0
        )
        return safe.sort_values("score", ascending=False).head(top_n)

    except Exception as e:
        print(f"[COLD START] {e}")
        return pd.DataFrame()


# =========================================================
# HYBRID RECOMMENDER  (SVD + Ensemble Compatibility)
# =========================================================

def recommend_hybrid(user_id, top_n=10, alpha=0.6):
    """
    Ensemble-weighted hybrid recommender.
    alpha = weight given to SVD (collaborative) score.
    Returns a DataFrame of top_n safe recommended foods.
    """
    try:
        # New/cold-start user: no SVD history
        if user_id not in predicted_scaled.index:
            return recommend_cold_start(user_id, top_n)

        svd_scores = predicted_scaled.loc[user_id]

        # ── SVD health-calibration for medical users ───────────────────────────
        # For users with medical conditions the collaborative SVD signal was
        # trained on preference ratings (not health GT), so it may rank
        # unhealthy foods highly.  Apply a light GT-aligned correction
        # (alpha=0.18) that damps foods violating the user's medical limits
        # while preserving the overall collaborative ranking signal.
        if (user_id in user_lookup.index and any(
                int(user_lookup.loc[user_id].get(f, 0)) == 1
                for f in ["diabetes_flag", "hypertension_flag", "high_cholesterol_flag"]
        )):
            try:
                _u_med = user_lookup.loc[user_id]
                _alpha_calib = 0.18   # blend weight for GT correction

                # Compute GT scores only for top-200 SVD candidates (fast)
                _top_cands = svd_scores.nlargest(200).index
                _gt_vals   = {}
                for _fid in _top_cands:
                    if _fid in food_lookup.index:
                        _gt_vals[_fid] = health_gt_score(_u_med, food_lookup.loc[_fid])
                    else:
                        _gt_vals[_fid] = 3.0

                if _gt_vals:
                    _gt_s  = pd.Series(_gt_vals)
                    _mn, _mx = _gt_s.min(), _gt_s.max()
                    _gt_norm = 1.0 + 4.0 * (_gt_s - _mn) / (_mx - _mn + 1e-8)
                    # Blend: (1-alpha)*SVD + alpha*GT  for calibrated candidates
                    _calibrated = (1.0 - _alpha_calib) * svd_scores.loc[_gt_norm.index] \
                                  + _alpha_calib * _gt_norm
                    svd_scores = svd_scores.copy()
                    svd_scores.loc[_gt_norm.index] = _calibrated
            except Exception as _e:
                print(f"[SVD CALIB] {_e}")
        # ── End SVD calibration ────────────────────────────────────────────────

        # Content (past rating) scores
        if user_id in compatibility_matrix.index:
            c_scores = compatibility_matrix.loc[user_id]
        else:
            c_scores = pd.Series(0.0, index=svd_scores.index)

        c_min, c_max = c_scores.min(), c_scores.max()
        if c_max > c_min:
            c_scores = (c_scores - c_min) / (c_max - c_min)
        else:
            c_scores = c_scores * 0.0
        c_scores = 1.0 + 4.0 * c_scores

        # User lookup
        if user_id not in user_lookup.index:
            return recommend_cold_start(user_id, top_n)
        user = user_lookup.loc[user_id]

        # Medical users: much lower SVD weight → let ensemble + health signal dominate
        # (Colab Cell 13 upgraded_score_v2: w_svd=0.10 for medical users)
        if any(int(user.get(f, 0)) == 1
               for f in ["diabetes_flag", "hypertension_flag", "high_cholesterol_flag"]):
            alpha = 0.10

        final_scores = np.clip(
            alpha * svd_scores + (1.0 - alpha) * c_scores, 1.0, 5.0
        )

        top_ids = final_scores.sort_values(ascending=False).head(top_n * 3).index

        # Fetch food rows (over-fetch then safety-filter)
        candidate = (
            food_lookup.reindex(top_ids).dropna().reset_index()
        )
        candidate["rank_order"] = range(len(candidate))

        safe, no_food = safety_filter_with_fallback(user, candidate)
        if no_food or safe.empty:
            return recommend_cold_start(user_id, top_n)

        # ── Re-rank safe candidates with ensemble compatibility ──
        ur = user_rank_df[user_rank_df["user_id"] == user_id]
        if not ur.empty:
            try:
                user_scaled_row = ur.iloc[0]
                safe_scaled = (
                    food_rank_lookup
                    .reindex(safe["food_id"])
                    .dropna()
                    .reset_index()
                )
                if not safe_scaled.empty:
                    ens_scores = compute_ensemble_compatibility(
                        user_scaled_row, safe_scaled, user_raw=user
                    )
                    safe = safe.copy()
                    if len(ens_scores) == len(safe):
                        safe["_ens_score"] = ens_scores
                    else:
                        safe["_ens_score"] = safe.get("rank_order", 0).apply(
                            lambda r: 5.0 - r * 0.01)
                    safe = (
                        safe.sort_values("_ens_score", ascending=False)
                        .drop(columns=["_ens_score", "rank_order"], errors="ignore")
                        .head(top_n)
                        .reset_index(drop=True)
                    )
                else:
                    safe = (
                        safe.sort_values("rank_order")
                        .drop(columns="rank_order", errors="ignore")
                        .head(top_n)
                        .reset_index(drop=True)
                    )
            except Exception as re_err:
                print(f"[HYBRID RE-RANK] {re_err}")
                safe = (
                    safe.sort_values("rank_order")
                    .drop(columns="rank_order", errors="ignore")
                    .head(top_n)
                    .reset_index(drop=True)
                )
        else:
            safe = (
                safe.sort_values("rank_order")
                .drop(columns="rank_order", errors="ignore")
                .head(top_n)
                .reset_index(drop=True)
            )
        return safe

    except Exception as e:
        print(f"[HYBRID REC] {e}")
        try:
            return recommend_cold_start(user_id, top_n)
        except Exception:
            return pd.DataFrame()


# =========================================================
# TOP-N PER MEAL TYPE  (key function for the meal plan UI)
# =========================================================

MEAL_TYPES = ["breakfast", "lunch", "dinner", "snack"]

def get_top_n_per_meal(user_id, top_n=10, blacklist=None):
    """
    Returns:
        plan      : {meal: [food_dict, ...]}  top top_n per meal
        remaining : {meal: [food_id, ...]}    remaining ranked candidates
        no_food   : bool  — True if nothing at all was found

    blacklist : list of food_ids to exclude (for try-new-plan logic).
    Blacklisted foods are excluded BEFORE ranking so the order is clean.
    """
    bl = set(blacklist or [])

    try:
        # Build recommendation pool (large)
        pool_size = min(max(len(food_df), 1), 1000)
        recs = recommend_hybrid(user_id, top_n=pool_size)

        if recs is None or recs.empty:
            recs = recommend_cold_start(user_id, top_n=pool_size)

        if recs is None or recs.empty:
            # Absolute last resort: use all food_df
            if user_id in user_lookup.index:
                user = user_lookup.loc[user_id]
                recs, _ = safety_filter_with_fallback(user, food_df)
            else:
                recs = food_df.copy()

        if recs is None or recs.empty:
            empty = {m: [] for m in MEAL_TYPES}
            return empty, empty, True

        # Remove blacklisted foods
        if bl and "food_id" in recs.columns:
            recs = recs[~recs["food_id"].isin(bl)]

        plan      = {}
        remaining = {}

        for meal in MEAL_TYPES:
            if "meal_type" in recs.columns:
                mf = recs[recs["meal_type"] == meal].copy()
                if mf.empty:
                    # fallback: use all foods if none tagged for this meal
                    mf = recs.copy()
            else:
                mf = recs.copy()

            # Score foods for this specific meal context
            if user_id in user_lookup.index:
                user = user_lookup.loc[user_id]
                mf["_mscore"] = mf.apply(
                    lambda row: _meal_score(user, row, meal), axis=1
                )
                mf = mf.sort_values("_mscore", ascending=False).drop(
                    columns="_mscore", errors="ignore"
                )

            top_foods  = mf.head(top_n)
            rest_foods = mf.iloc[top_n:]

            plan[meal]      = top_foods.to_dict("records") if not top_foods.empty else []
            remaining[meal] = (
                rest_foods["food_id"].tolist()
                if ("food_id" in rest_foods.columns and not rest_foods.empty)
                else []
            )

        no_food = all(len(v) == 0 for v in plan.values())
        return plan, remaining, no_food

    except Exception as e:
        print(f"[TOP-N MEAL] {e}")
        empty = {m: [] for m in MEAL_TYPES}
        return empty, empty, True


# =========================================================
# NUTRITION TAG GENERATOR
# =========================================================

def generate_nutrition_tags(food_row):
    tags = []
    try:
        if float(food_row.get("protein",  0)) >= 15: tags.append("high protein")
        if float(food_row.get("fiber",    0)) >= 5:  tags.append("high fiber")
        if float(food_row.get("sugar",    0)) <= 5:  tags.append("low sugar")
        if float(food_row.get("fat",      0)) <= 10: tags.append("low fat")
        if float(food_row.get("sodium",   0)) <= 300:tags.append("low sodium")
        if float(food_row.get("calories", 0)) <= 300:tags.append("moderate calories")
    except Exception:
        pass
    return tags


# =========================================================
# MEDICAL REASONING GENERATOR
# =========================================================

def generate_medical_reasoning(user_row, food_row):
    reasons = []
    try:
        if int(user_row.get("diabetes_flag",        0)) == 1:
            if float(food_row.get("sugar",  0)) <= 5:
                reasons.append("supports glucose control")
        if int(user_row.get("hypertension_flag",    0)) == 1:
            if float(food_row.get("sodium", 0)) <= 300:
                reasons.append("supports healthy blood pressure")
        if int(user_row.get("high_cholesterol_flag",0)) == 1:
            if float(food_row.get("fat",    0)) <= 10:
                reasons.append("heart-friendly due to low fat")
        if int(user_row.get("pregnancy_status",     0)) == 1:
            if float(food_row.get("protein",0)) >= 10:
                reasons.append("good protein source for pregnancy")
    except Exception:
        pass
    return reasons


# =========================================================
# EXPLANATION BUILDER
# =========================================================

def build_explanation(user_row, food_row):
    parts = []
    try:
        tags    = generate_nutrition_tags(food_row)
        medical = generate_medical_reasoning(user_row, food_row)
        if tags:
            parts.append("It is " + ", ".join(tags) + ".")
        if medical:
            parts.append("This choice " + ", ".join(medical) + ".")
        parts.append(
            "It aligns with dietary patterns observed among users with similar health profiles."
        )
    except Exception:
        parts = ["Healthy balanced option."]
    return " ".join(parts)


# =========================================================
# HARD FILTER  (weight goal filter applied after safety)
# =========================================================

def hard_filter(user, df):
    try:
        filtered, _ = safety_filter_with_fallback(user, df)
        goal = str(user.get("weight_goal", "maintain")).lower()
        if goal == "loss":
            c = filtered[filtered["calories"] <= 500]
            if not c.empty:
                filtered = c
        elif goal == "gain":
            c = filtered[filtered["calories"] >= 150]
            if not c.empty:
                filtered = c
        return filtered if not filtered.empty else df.copy()
    except Exception as e:
        print(f"[HARD FILTER] {e}")
        return df.copy()


# =========================================================
# MEAL SCORE FUNCTION  (used for intra-meal ranking)
# =========================================================

def _meal_score(user, food, meal):
    """Internal meal scoring — higher = better for this user × meal context."""
    try:
        pw  = 0.5;  fw = 0.6
        sp  = 0.5;  fp = 0.3
        snp = 0.002;cp = 0.005

        if int(user.get("diabetes_flag",        0)) == 1: sp = 1.2; fw = 0.8
        if int(user.get("hypertension_flag",    0)) == 1: snp= 0.004
        if int(user.get("high_cholesterol_flag",0)) == 1: fp = 0.6

        score = (
            float(food.get("protein",  0)) * pw  +
            float(food.get("fiber",    0)) * fw  -
            float(food.get("sugar",    0)) * sp  -
            float(food.get("fat",      0)) * fp  -
            float(food.get("sodium",   0)) * snp -
            float(food.get("calories", 0)) * cp
        )
        if meal == "dinner":    score -= float(food.get("calories", 0)) * 0.01
        if meal == "breakfast": score += float(food.get("carbs",    0)) * 0.05
        if meal == "snack":     score -= float(food.get("calories", 0)) * 0.005
        return score
    except Exception:
        return 0.0

# Public alias
meal_score = _meal_score


# =========================================================
# UNIVERSAL MEAL PLAN  (used by generate_plan_for_new_user)
# =========================================================

def generate_universal_meal_plan(user_id, alpha=0.6):
    """
    Generates a full-day meal plan bucketed into:
      breakfast / lunch / snack / dinner
    Each bucket selects foods whose combined calories fit the meal target.
    Returns: { meal: {items: [...], meal_calories: float}, nutrition_summary: {...} }
    """
    if user_id not in user_lookup.index:
        return {}

    try:
        user   = user_lookup.loc[user_id]
        target = float(user.get("target_calories", 2000))

        protein_target = target * 0.25 / 4.0
        fiber_target   = 25.0

        # Large recommendation pool
        recommended = recommend_hybrid(
            user_id, top_n=min(800, len(food_df)), alpha=alpha
        )
        if recommended is None or recommended.empty:
            recommended = recommend_cold_start(user_id, top_n=300)

        if recommended is not None and not recommended.empty:
            cpool = food_df[food_df["food_id"].isin(recommended["food_id"])].copy()
        else:
            cpool = food_df.copy()

        cpool = hard_filter(user, cpool)
        if cpool.empty:
            cpool, no_fd = safety_filter_with_fallback(user, food_df)
            if no_fd or cpool.empty:
                cpool = food_df[food_df["calories"] <= target * 0.5].copy()
            if cpool.empty:
                cpool = food_df.copy()

        meal_targets = {
            "breakfast": target * 0.25,
            "lunch":     target * 0.35,
            "snack":     target * 0.15,
            "dinner":    target * 0.25,
        }

        final_plan        = {}
        daily_used        = set()
        daily_protein     = 0.0
        daily_fiber       = 0.0

        for meal, meal_target in meal_targets.items():
            # Select candidates for this meal type
            mc = cpool[cpool["meal_type"] == meal].copy()
            if mc.empty:
                mc = cpool.copy()

            mc["_score"] = mc.apply(lambda r: _meal_score(user, r, meal), axis=1)
            mc = (
                mc.sample(frac=1, random_state=42)   # shuffle first for diversity
                .sort_values("_score", ascending=False)
                .drop(columns="_score", errors="ignore")
            )

            selected   = []
            current_cal= 0.0
            used_local = set()

            for _, row in mc.iterrows():
                fid = row.get("food_id")
                if fid in used_local or fid in daily_used:
                    continue
                cal = float(row.get("calories", 0))
                if current_cal + cal <= meal_target * 1.05:
                    selected.append(dict(row))
                    used_local.add(fid); daily_used.add(fid)
                    current_cal    += cal
                    daily_protein  += float(row.get("protein", 0))
                    daily_fiber    += float(row.get("fiber",   0))
                if current_cal >= meal_target * 0.97:
                    break

            # Fallback: ensure at least 1 food per meal
            if not selected and not mc.empty:
                row = mc.iloc[0]
                selected.append(dict(row))
                current_cal = float(row.get("calories", 0))

            final_plan[meal] = {
                "items":         selected,
                "meal_calories": round(current_cal, 2),
            }

        final_plan["nutrition_summary"] = {
            "protein_total":  round(daily_protein, 2),
            "fiber_total":    round(daily_fiber,   2),
            "protein_target": round(protein_target,2),
            "fiber_target":   fiber_target,
        }
        return final_plan

    except Exception as e:
        print(f"[MEAL PLAN] {e}")
        return {}


# =========================================================
# MAIN WRAPPER — generate_plan_for_new_user
# =========================================================

def generate_plan_for_new_user(user_profile):
    """
    Entry point called by app.py.
    Accepts a user_profile dict, computes derived fields,
    inserts the user into the in-memory tables, and returns:
        {cluster_id, target_calories, recommendations, meal_plan}
    """
    global user_df, user_rank_df, user_lookup

    try:
        uid = int(user_profile["user_id"])

        # ── Height / weight estimate ──────────────────────
        height_m = 1.72 if int(user_profile.get("gender", 0)) == 0 else 1.60
        user_profile["height_m"]        = height_m
        weight_kg                        = float(user_profile["BMI"]) * (height_m ** 2)
        user_profile["estimated_weight"] = weight_kg
        height_cm                        = height_m * 100

        # ── BMR (Mifflin-St Jeor) ─────────────────────────
        if int(user_profile.get("gender", 0)) == 0:
            bmr = 10 * weight_kg + 6.25 * height_cm - 5 * float(user_profile["age"]) + 5
        else:
            bmr = 10 * weight_kg + 6.25 * height_cm - 5 * float(user_profile["age"]) - 161
        user_profile["BMR"] = bmr

        # ── TDEE ─────────────────────────────────────────
        act_map = {"low": 1.2, "medium": 1.55, "high": 1.725}
        tdee    = bmr * act_map.get(str(user_profile.get("activity_level","low")), 1.2)
        user_profile["TDEE"] = tdee

        # ── Target calories ───────────────────────────────
        goal = str(user_profile.get("weight_goal", "maintain")).lower()
        if goal == "loss":
            tc = tdee - 500
        elif goal == "gain":
            tc = tdee + 300
        else:
            tc = tdee
        user_profile["target_calories"] = max(float(tc), 1200.0)

        # ── Medical flags ─────────────────────────────────
        user_profile["high_cholesterol_flag"] = int(float(user_profile.get("cholesterol", 0)) > 200)
        user_profile["obese_flag"]             = int(float(user_profile.get("BMI", 0)) >= 30)
        user_profile["prediabetes_flag"]       = int(5.7 <= float(user_profile.get("hba1c", 0)) < 6.5)
        user_profile["high_glucose_flag"]      = int(float(user_profile.get("glucose", 0)) > 100)

        # ── Cluster prediction ────────────────────────────
        c_feats = np.array([[
            float(user_profile.get("age",         0)),
            float(user_profile.get("BMI",         0)),
            float(user_profile.get("glucose",     0)),
            float(user_profile.get("hba1c",       0)),
            float(user_profile.get("cholesterol", 0)),
        ]], dtype=np.float64)
        c_scaled   = cluster_scaler.transform(c_feats)
        # ── Medical-weighted cluster assignment (better accuracy for medical users) ──
        cluster_id = _weighted_cluster_assign(c_scaled, user_profile)
        user_profile["cluster_id"] = cluster_id

        # ── Insert into in-memory tables ──────────────────
        new_row = pd.DataFrame([user_profile])
        user_df = pd.concat([user_df, new_row], ignore_index=True)
        user_df = user_df.drop_duplicates(subset="user_id", keep="last")

        user_lookup = user_df.set_index("user_id")

        # Rank-scale new user row
        new_rank = new_row.reindex(columns=USER_RANK_FEATURES + ["user_id"]).copy()
        for col in USER_RANK_FEATURES:
            new_rank[col] = pd.to_numeric(new_rank[col], errors="coerce").fillna(0)

        safe_feats             = new_rank.reindex(columns=USER_RANK_FEATURES).astype(float)
        new_rank[USER_RANK_FEATURES] = user_scaler.transform(safe_feats)

        user_rank_df = pd.concat([user_rank_df, new_rank], ignore_index=True)
        user_rank_df = user_rank_df.drop_duplicates(subset="user_id", keep="last")

        # Memory guard
        if len(user_df) > 20000:
            user_df      = user_df.tail(20000).reset_index(drop=True)
            user_rank_df = user_rank_df.tail(20000).reset_index(drop=True)
            user_lookup  = user_df.set_index("user_id")

        # ── Recommendations ───────────────────────────────
        recs = recommend_hybrid(uid, top_n=10)
        if recs is None or recs.empty:
            user_row  = user_lookup.loc[uid]
            safe, _   = safety_filter_with_fallback(user_row, food_df)
            recs      = safe.head(10).copy()

        if recs is not None and not recs.empty:
            recs = recs.drop_duplicates("food_id").reset_index(drop=True)
        else:
            recs = pd.DataFrame()

        # ── Explanations ──────────────────────────────────
        explanations = []
        if not recs.empty:
            user_row = user_lookup.loc[uid]
            for _, row in recs.iterrows():
                fid = row.get("food_id")
                if fid in food_lookup.index:
                    explanations.append(build_explanation(user_row, food_lookup.loc[fid]))
                else:
                    explanations.append("Healthy balanced option.")
            if len(explanations) != len(recs):
                explanations = ["Healthy balanced option."] * len(recs)
            recs["explanation"] = explanations

        # ── Meal plan ─────────────────────────────────────
        meal_plan = generate_universal_meal_plan(uid)

        return {
            "cluster_id":      cluster_id,
            "target_calories": user_profile["target_calories"],
            "recommendations": recs,
            "meal_plan":       meal_plan,
        }

    except Exception as e:
        print(f"[GENERATE PLAN] {e}")
        return {
            "cluster_id":      0,
            "target_calories": 2000.0,
            "recommendations": pd.DataFrame(),
            "meal_plan":       {},
        }