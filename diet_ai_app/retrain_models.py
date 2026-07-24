# =========================================================
# MODEL RETRAINING PIPELINE  v2.0
# retrain_models.py
#
# Trains / retrains ALL models:
#   1. KMeans  (user clustering)
#   2. SVD     (collaborative filtering)
#   3. LDA     (dimensionality reduction — user features)
#   4. AdaBoost   \
#   5. XGBoost     >  Parallel ensemble compatibility scorers
#   6. GradBoost  /
# =========================================================

import os
import sys
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster        import KMeans
from sklearn.decomposition  import TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble       import AdaBoostRegressor, GradientBoostingRegressor
from sklearn.tree           import DecisionTreeRegressor
from sklearn.model_selection import cross_val_score

try:
    from xgboost import XGBRegressor
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False
    print("[WARNING] xgboost not installed. XGBoost model will be skipped.")
    print("          Run: pip install xgboost")

# =========================================================
# GLOBAL CONFIG
# =========================================================

RANDOM_STATE  = 42
np.random.seed(RANDOM_STATE)

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR,  exist_ok=True)

# ── File paths ──────────────────────────────────────────
FOOD_FILE        = os.path.join(DATA_DIR,  "FOOD.csv")
TRAIN_USERS_FILE = os.path.join(DATA_DIR,  "USER_final.csv")
APP_USERS_FILE   = os.path.join(DATA_DIR,  "app_users.csv")
RATINGS_FILE     = os.path.join(DATA_DIR,  "ratings_matrix.csv")
LOG_FILE         = os.path.join(DATA_DIR,  "retraining_log.txt")

KMEANS_FILE  = os.path.join(MODEL_DIR, "kmeans_model.pkl")
SCALER_FILE  = os.path.join(MODEL_DIR, "cluster_scaler.pkl")
SVD_FILE     = os.path.join(MODEL_DIR, "svd_model.pkl")
LDA_FILE     = os.path.join(MODEL_DIR, "lda_model.pkl")
ADA_FILE     = os.path.join(MODEL_DIR, "adaboost_model.pkl")
XGB_FILE     = os.path.join(MODEL_DIR, "xgboost_model.pkl")
GB_FILE      = os.path.join(MODEL_DIR, "gradboost_model.pkl")

# ── Model hyperparameters ────────────────────────────────
N_CLUSTERS       = 3
SVD_COMPONENTS   = 50
KMEANS_MAX_ITER  = 300
KMEANS_N_INIT    = 25

ADA_N_ESTIMATORS = 100
ADA_LR           = 0.05
XGB_N_ESTIMATORS = 200
XGB_LR           = 0.05
XGB_MAX_DEPTH    = 4
GB_N_ESTIMATORS  = 150
GB_LR            = 0.05
GB_MAX_DEPTH     = 4

# ── Feature sets ────────────────────────────────────────
CLUSTER_FEATURES   = ["age","BMI","glucose","hba1c","cholesterol"]
LDA_USER_FEATURES  = ["BMI","glucose","hba1c","cholesterol","age"]
FOOD_RANK_FEATURES = ["calories","carbs","protein","fat","sugar","fiber","sodium"]
USER_RANK_FEATURES = ["BMI","glucose","hba1c","cholesterol","target_calories"]

REQUIRED_FOOD_COLS = ["food_id"] + FOOD_RANK_FEATURES
REQUIRED_USER_COLS = ["user_id","age","BMI","glucose","hba1c","cholesterol",
                       "diabetes_flag","hypertension_flag"]

# =========================================================
# LOGGING
# =========================================================

def log(msg):
    ts    = time.strftime("%Y-%m-%d %H:%M:%S")
    entry = f"[{ts}] {msg}"
    print(entry)
    try:
        with open(LOG_FILE, "a") as f:
            f.write(entry + "\n")
    except Exception:
        pass


# =========================================================
# DATASET VALIDATION
# =========================================================

def validate_columns(df, required, name):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


# =========================================================
# DATA LOADING
# =========================================================

def load_datasets():
    log("Loading datasets...")

    # Food
    try:
        food_df = pd.read_csv(FOOD_FILE, low_memory=False)
        validate_columns(food_df, REQUIRED_FOOD_COLS, "FOOD.csv")
    except Exception as e:
        raise RuntimeError(f"FOOD.csv load failed: {e}")

    # Training users (read-only)
    try:
        train_users = pd.read_csv(TRAIN_USERS_FILE)
        validate_columns(train_users, REQUIRED_USER_COLS, "USER_final.csv")
    except Exception as e:
        raise RuntimeError(f"USER_final.csv load failed: {e}")

    # App users (may not exist yet)
    app_users = pd.DataFrame()
    if os.path.exists(APP_USERS_FILE):
        try:
            app_users = pd.read_csv(APP_USERS_FILE)
        except Exception as e:
            log(f"[WARNING] app_users.csv load failed: {e}")

    # Ratings matrix (may not exist yet)
    ratings_df = pd.DataFrame()
    if os.path.exists(RATINGS_FILE):
        try:
            ratings_df = pd.read_csv(RATINGS_FILE)
        except Exception as e:
            log(f"[WARNING] ratings_matrix.csv load failed: {e}")

    log(f"Food: {food_df.shape} | TrainUsers: {train_users.shape} | "
        f"AppUsers: {app_users.shape} | Ratings: {ratings_df.shape}")
    return food_df, train_users, app_users, ratings_df


# =========================================================
# DATA CLEANING
# =========================================================

def clean_food(food_df):
    log("Cleaning food dataset...")
    df = food_df.copy()
    for col in FOOD_RANK_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "food_id" in df.columns:
        df["food_id"] = pd.to_numeric(df["food_id"], errors="coerce").fillna(0).astype(int)
    if "meal_type" in df.columns:
        df["meal_type"] = df["meal_type"].str.lower().str.strip().fillna("")
    df = df.fillna(0)
    log(f"Food cleaned: {len(df)} rows")
    return df


def build_combined_users(train_users, app_users):
    log("Merging training and app users...")
    if app_users.empty:
        combined = train_users.copy()
    else:
        drop_cols = ["created_at"]
        app_clean = app_users.drop(columns=[c for c in drop_cols if c in app_users.columns])
        combined  = pd.concat([train_users, app_clean], ignore_index=True)

    combined = combined.drop_duplicates(subset="user_id", keep="last")
    for col in ["age","BMI","glucose","hba1c","cholesterol"]:
        if col in combined.columns:
            combined[col] = pd.to_numeric(combined[col], errors="coerce")
    combined = combined.fillna(0)
    log(f"Combined users: {len(combined)}")
    return combined


# =========================================================
# COMPATIBILITY RATING GENERATOR  (training labels)
# =========================================================

def compute_food_user_rating(user_row, food_row):
    """
    Rule-based compatibility score used as training labels for
    the ensemble models.  Range: [1, 5].
    """
    score = 3.0
    try:
        # Diabetes
        if user_row.get("diabetes_flag", 0) == 1:
            if food_row["sugar"]  <= 5:  score += 0.8
            if food_row["sugar"]  > 15:  score -= 0.8
            if food_row["carbs"]  <= 30: score += 0.5
            if food_row["carbs"]  > 50:  score -= 0.6
            if food_row["fiber"]  >= 5:  score += 0.4

        # Hypertension
        if user_row.get("hypertension_flag", 0) == 1:
            if food_row["sodium"] <= 300: score += 0.7
            if food_row["sodium"] > 600:  score -= 0.8

        # High cholesterol
        if float(user_row.get("cholesterol", 0)) > 200:
            if food_row["fat"]    <= 10: score += 0.5
            if food_row["fat"]    > 20:  score -= 0.6

        # Obesity / weight management
        if float(user_row.get("BMI", 0)) >= 30:
            if food_row["calories"] <= 250: score += 0.6
            if food_row["calories"] > 500:  score -= 0.5

        # Positive nutrition universally
        if food_row["protein"] >= 15: score += 0.5
        if food_row["fiber"]   >= 5:  score += 0.4

        # Universal penalties
        if food_row["sugar"]   > 20:  score -= 0.6
        if food_row["sodium"]  > 700: score -= 0.7
        if food_row["fat"]     > 25:  score -= 0.4

    except Exception:
        score = 3.0

    return float(np.clip(score, 1.0, 5.0))


def generate_new_user_ratings(new_users, food_df):
    log(f"Generating ratings for {len(new_users)} new users...")
    ratings = []
    for i, (_, user) in enumerate(new_users.iterrows()):
        if i % 100 == 0:
            log(f"  Rating progress: {i}/{len(new_users)}")
        uid = user["user_id"]
        for _, food in food_df.iterrows():
            r = compute_food_user_rating(user, food)
            ratings.append({"user_id": uid, "food_id": food["food_id"], "rating": r})
    df = pd.DataFrame(ratings)
    log(f"Generated {len(df)} ratings")
    return df


def detect_new_users(combined_users, ratings_df):
    log("Detecting new users not in ratings matrix...")
    if ratings_df.empty:
        log("Ratings empty — all users are new")
        return combined_users
    existing = set(ratings_df["user_id"].unique())
    new_u    = combined_users[~combined_users["user_id"].isin(existing)]
    log(f"New users: {len(new_u)}")
    return new_u


def update_ratings_matrix(existing, new_ratings):
    log("Updating ratings matrix...")
    if existing.empty:
        updated = new_ratings.copy()
    else:
        updated = pd.concat([existing, new_ratings], ignore_index=True)
    updated = updated.drop_duplicates(subset=["user_id","food_id"], keep="last")
    updated.to_csv(RATINGS_FILE, index=False)
    log(f"Ratings matrix: {len(updated)} rows")
    return updated


def build_user_item_matrix(ratings_df):
    log("Building user-item matrix...")
    matrix = (
        ratings_df.pivot(index="user_id", columns="food_id", values="rating")
        .fillna(0)
    )
    log(f"User-item matrix: {matrix.shape}")
    return matrix


# =========================================================
# MODEL TRAINING
# =========================================================

# ── 1. KMeans ────────────────────────────────────────────

def train_kmeans(users_df):
    log("Training KMeans clustering model...")
    for col in CLUSTER_FEATURES:
        if col not in users_df.columns:
            raise ValueError(f"Missing cluster feature: {col}")

    X = users_df[CLUSTER_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0)

    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=KMEANS_N_INIT,
        max_iter=KMEANS_MAX_ITER,
    )
    km.fit(X_scaled)

    # Inertia as proxy quality metric
    log(f"KMeans inertia: {km.inertia_:.2f}")

    joblib.dump(km,     KMEANS_FILE)
    joblib.dump(scaler, SCALER_FILE)
    log("KMeans + scaler saved.")
    return km, scaler


# ── 2. SVD ───────────────────────────────────────────────

def train_svd(user_item_matrix):
    log("Training SVD recommender model...")
    if user_item_matrix.empty:
        raise ValueError("User-item matrix is empty.")

    n_comp = min(SVD_COMPONENTS, user_item_matrix.shape[1] - 1, user_item_matrix.shape[0] - 1)
    svd    = TruncatedSVD(n_components=n_comp, random_state=RANDOM_STATE)
    svd.fit(user_item_matrix)

    explained = svd.explained_variance_ratio_.sum()
    log(f"SVD explained variance: {explained:.3f} ({n_comp} components)")

    joblib.dump(svd, SVD_FILE)
    log("SVD model saved.")
    return svd


# ── 3. LDA ───────────────────────────────────────────────

def train_lda(users_df):
    """
    LDA on user features using cluster_id as class label.
    Reduces LDA_USER_FEATURES (5-D) → (N_CLUSTERS-1)-D = 2-D.
    Requires cluster_id column (added by KMeans in this pipeline).
    """
    log("Training LDA dimensionality reduction model...")

    for col in LDA_USER_FEATURES:
        if col not in users_df.columns:
            log(f"[LDA] Missing feature {col} — skipping LDA.")
            return None

    if "cluster_id" not in users_df.columns:
        log("[LDA] cluster_id column not found — skipping LDA.")
        return None

    X = users_df[LDA_USER_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0)
    y = users_df["cluster_id"].astype(int)

    # LDA requires at least 2 samples per class
    counts = y.value_counts()
    if (counts < 2).any():
        log("[LDA] Insufficient samples per cluster — skipping LDA.")
        return None

    # Scale before LDA
    scaler   = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    n_comp = N_CLUSTERS - 1   # maximum meaningful components for LDA
    lda    = LDA(n_components=n_comp)

    try:
        lda.fit(X_scaled, y)
    except Exception as e:
        log(f"[LDA] Training failed: {e}")
        return None

    # Wrap scaler + LDA together in a simple pipeline dict
    lda_bundle = {"scaler": scaler, "lda": lda}
    joblib.dump(lda_bundle, LDA_FILE)
    log(f"LDA model saved (components: {n_comp}).")
    return lda_bundle


# ── Build training data for ensemble models ───────────────

def build_ensemble_training_data(users_df, food_df, lda_bundle=None):
    """
    Builds a feature matrix X and label vector y for training
    AdaBoost / XGBoost / GradientBoost.

    Each row = one (user, food) pair.
    Features = [lda_user_features(2) + food_features(7)] = 9-D
    Label    = compatibility rating [1,5]

    To keep training tractable, we sample MAX_PAIRS pairs.
    """
    log("Building ensemble training data...")

    MAX_PAIRS = 50_000   # cap to keep training fast

    # Ensure numeric
    for col in LDA_USER_FEATURES:
        if col not in users_df.columns:
            users_df[col] = 0.0
        users_df[col] = pd.to_numeric(users_df[col], errors="coerce").fillna(0)

    for col in FOOD_RANK_FEATURES:
        if col not in food_df.columns:
            food_df[col] = 0.0
        food_df[col] = pd.to_numeric(food_df[col], errors="coerce").fillna(0)

    # Sample users & foods to control pair count
    n_foods = len(food_df)
    n_users = len(users_df)
    pairs_per_user = max(1, min(n_foods, MAX_PAIRS // max(n_users, 1)))

    food_sample = food_df.sample(
        n=min(pairs_per_user, n_foods),
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    rows_X = []
    rows_y = []

    for _, user in users_df.iterrows():
        # LDA transform user features
        if lda_bundle is not None:
            try:
                u_vals   = np.array([float(user.get(f, 0)) for f in LDA_USER_FEATURES]).reshape(1, -1)
                u_scaled = lda_bundle["scaler"].transform(u_vals)
                u_lda    = lda_bundle["lda"].transform(u_scaled).flatten()   # (2,)
            except Exception:
                u_lda = np.zeros(N_CLUSTERS - 1)
        else:
            # Fallback: use raw normalised user features truncated to 2
            u_vals = np.array([float(user.get(f, 0)) for f in LDA_USER_FEATURES[:2]])
            mn, mx = u_vals.min(), u_vals.max()
            u_lda  = (u_vals - mn) / (mx - mn + 1e-8)

        for _, food in food_sample.iterrows():
            f_vals = np.array([float(food.get(c, 0)) for c in FOOD_RANK_FEATURES])

            # Normalise food features to [0,1]
            mn, mx = f_vals.min(), f_vals.max()
            f_norm = (f_vals - mn) / (mx - mn + 1e-8)

            row   = np.concatenate([u_lda, f_norm])   # (9,)
            label = compute_food_user_rating(user, food)

            rows_X.append(row)
            rows_y.append(label)

    X = np.array(rows_X, dtype=np.float64)
    y = np.array(rows_y, dtype=np.float64)

    log(f"Ensemble training data: X={X.shape}, y={y.shape}")
    return X, y


# ── 4. AdaBoost ──────────────────────────────────────────

def train_adaboost(X, y):
    log("Training AdaBoost regressor...")
    base = DecisionTreeRegressor(max_depth=4, random_state=RANDOM_STATE)
    model = AdaBoostRegressor(
        estimator=base,
        n_estimators=ADA_N_ESTIMATORS,
        learning_rate=ADA_LR,
        random_state=RANDOM_STATE,
    )
    model.fit(X, y)

    # Quick CV score (R²)
    try:
        scores = cross_val_score(model, X, y, cv=3, scoring="r2", n_jobs=-1)
        log(f"AdaBoost CV R²: {scores.mean():.4f} ± {scores.std():.4f}")
    except Exception:
        pass

    joblib.dump(model, ADA_FILE)
    log("AdaBoost model saved.")
    return model


# ── 5. XGBoost ───────────────────────────────────────────

def train_xgboost(X, y):
    if not _XGB_AVAILABLE:
        log("[SKIP] XGBoost not installed.")
        return None

    log("Training XGBoost regressor...")
    model = XGBRegressor(
        n_estimators=XGB_N_ESTIMATORS,
        learning_rate=XGB_LR,
        max_depth=XGB_MAX_DEPTH,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        verbosity=0,
        n_jobs=-1,
    )
    model.fit(X, y)

    try:
        scores = cross_val_score(model, X, y, cv=3, scoring="r2", n_jobs=-1)
        log(f"XGBoost CV R²: {scores.mean():.4f} ± {scores.std():.4f}")
    except Exception:
        pass

    joblib.dump(model, XGB_FILE)
    log("XGBoost model saved.")
    return model


# ── 6. GradientBoosting ──────────────────────────────────

def train_gradboost(X, y):
    log("Training GradientBoosting regressor...")
    model = GradientBoostingRegressor(
        n_estimators=GB_N_ESTIMATORS,
        learning_rate=GB_LR,
        max_depth=GB_MAX_DEPTH,
        subsample=0.8,
        random_state=RANDOM_STATE,
    )
    model.fit(X, y)

    try:
        scores = cross_val_score(model, X, y, cv=3, scoring="r2", n_jobs=-1)
        log(f"GradBoost CV R²: {scores.mean():.4f} ± {scores.std():.4f}")
    except Exception:
        pass

    joblib.dump(model, GB_FILE)
    log("GradientBoost model saved.")
    return model


# =========================================================
# FULL RETRAINING PIPELINE
# =========================================================

def retrain_pipeline():
    start     = time.time()
    lock_file = os.path.join(MODEL_DIR, "retrain.lock")

    if os.path.exists(lock_file):
        log("Retraining already in progress. Exiting.")
        return

    open(lock_file, "w").close()   # create lock

    log("=" * 60)
    log("AI DIET SYSTEM — RETRAINING STARTED")
    log("=" * 60)

    try:
        # ── Step 1: Load data ──────────────────────────────
        food_df, train_users, app_users, ratings_df = load_datasets()

        # ── Step 2: Clean food ─────────────────────────────
        food_df = clean_food(food_df)

        # ── Step 3: Merge users ────────────────────────────
        combined = build_combined_users(train_users, app_users)

        # ── Step 4: Generate ratings for new users ─────────
        new_users = detect_new_users(combined, ratings_df)
        if not new_users.empty:
            new_ratings = generate_new_user_ratings(new_users, food_df)
            ratings_df  = update_ratings_matrix(ratings_df, new_ratings)
        else:
            log("No new users — ratings matrix unchanged.")

        # ── Step 5: Build user-item matrix ─────────────────
        uim = build_user_item_matrix(ratings_df)

        # ── Step 6: Train KMeans ───────────────────────────
        km, km_scaler = train_kmeans(combined)

        # Assign cluster labels for LDA training
        c_feats   = combined[CLUSTER_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0)
        c_scaled  = km_scaler.transform(c_feats)
        combined["cluster_id"] = km.predict(c_scaled).astype(int)

        # ── Step 7: Train SVD ──────────────────────────────
        train_svd(uim)

        # ── Step 8: Train LDA ──────────────────────────────
        lda_bundle = train_lda(combined)

        # ── Step 9: Build ensemble training data ───────────
        X, y = build_ensemble_training_data(combined, food_df, lda_bundle)

        if len(X) < 10:
            log("[WARNING] Insufficient training pairs for ensemble models.")
        else:
            # ── Step 10: Train parallel ensemble boosters ──
            train_adaboost(X, y)
            train_xgboost(X, y)
            train_gradboost(X, y)

        # ── Summary ────────────────────────────────────────
        elapsed = time.time() - start
        log("=" * 60)
        log("RETRAINING COMPLETED SUCCESSFULLY")
        log("=" * 60)
        log(f"Users in training set : {len(combined)}")
        log(f"Foods available       : {len(food_df)}")
        log(f"Ratings in matrix     : {len(ratings_df)}")
        log(f"User-item matrix      : {uim.shape}")
        log(f"Ensemble pairs        : {len(X)}")
        log(f"XGBoost available     : {_XGB_AVAILABLE}")
        log(f"Training time         : {elapsed:.1f}s")
        log("=" * 60)

        del uim, X, y   # free memory

    except Exception as e:
        log("=" * 60)
        log("RETRAINING FAILED")
        log("=" * 60)
        log(f"Error: {e}")
        raise

    finally:
        if os.path.exists(lock_file):
            os.remove(lock_file)


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    retrain_pipeline()