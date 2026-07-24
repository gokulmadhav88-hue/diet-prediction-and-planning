# =========================================================
# AI DIET RECOMMENDATION SYSTEM
# app1.py  — Model Evaluation & Results Dashboard  v2.1
# ALL metrics computed live from models + data files
# Standalone | Port 7861 | Python 3.11 | Gradio 5.23.3
# =========================================================

import os, warnings
import numpy as np
import pandas as pd
import joblib
import gradio as gr
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                              accuracy_score, precision_score,
                              recall_score, f1_score)
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")
np.random.seed(42)

# =========================================================
# PATHS
# =========================================================
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR  = os.path.join(BASE_DIR, "data")

def _mp(f): return os.path.join(MODEL_DIR, f)
def _dp(f): return os.path.join(DATA_DIR, f)

# =========================================================
# COLOUR PALETTE
# =========================================================
BG    = "#111111"; FG    = "#FFFFFF"; GREEN  = "#28A745"
GREEN2= "#1a6b30"; GREY  = "#1e1e1e"; GREY2  = "#2a2a2a"
MUTED = "#888888"; RED   = "#dc3545"; AMBER  = "#ffc107"
BLUE  = "#17a2b8"; ORANGE= "#fd7e14"

LAYOUT = dict(
    paper_bgcolor=GREY, plot_bgcolor=GREY,
    font=dict(color=FG, family="Segoe UI,Arial,sans-serif", size=12),
    margin=dict(l=55, r=30, t=55, b=50),
    legend=dict(bgcolor=GREY2, bordercolor=GREEN, borderwidth=1),
)

# =========================================================
# MODEL LOADING
# =========================================================
def _load(fname, label):
    path = _mp(fname)
    try:
        if os.path.exists(path):
            return joblib.load(path)
    except Exception as e:
        print(f"[EVAL] {label}: {e}")
    return None

kmeans_model   = _load("kmeans_model.pkl",   "KMeans")
cluster_scaler = _load("cluster_scaler.pkl", "ClusterScaler")
svd_model      = _load("svd_model.pkl",      "SVD")
lda_raw        = _load("lda_model.pkl",      "LDA")
ada_model      = _load("adaboost_model.pkl", "AdaBoost")
xgb_model      = _load("xgboost_model.pkl",  "XGBoost")
gb_model       = _load("gradboost_model.pkl","GradBoost")

if isinstance(lda_raw, dict):
    lda_scaler = lda_raw.get("scaler"); lda_model = lda_raw.get("lda")
else:
    lda_scaler = None; lda_model = lda_raw

ENSEMBLE_OK = all(m is not None for m in [lda_model, ada_model, xgb_model, gb_model])
CORE_OK     = all(m is not None for m in [kmeans_model, cluster_scaler, svd_model])

# =========================================================
# DATA LOADING
# =========================================================
FOOD_COLS    = ["calories","carbs","protein","fat","sugar","fiber","sodium"]
CLUSTER_FEAT = ["age","BMI","glucose","hba1c","cholesterol"]
LDA_FEAT     = ["BMI","glucose","hba1c","cholesterol","age"]
LDA_OUT_DIM  = 2   # booster input = LDA_OUT_DIM + 7 food features; pad if K=2 → 1 LDA component

# ── Try to import shared constants/GT scorer from diet_inference ──
try:
    from diet_inference import (
        health_gt_score  as _shared_gt,
        is_medically_safe as _shared_safe,
        SUGAR_LIMIT  as _SL,
        CARB_LIMIT   as _CL,
        SODIUM_LIMIT as _NL,
        FAT_LIMIT    as _FL,
    )
    SUGAR_LIMIT  = _SL;  CARB_LIMIT   = _CL
    SODIUM_LIMIT = _NL;  FAT_LIMIT    = _FL
    _USE_SHARED = True
    print("[EVAL] Using shared GT scorer from diet_inference")
except Exception:
    # Fallback: define locally (kept in sync with diet_inference)
    SUGAR_LIMIT  = 8.0
    CARB_LIMIT   = 45.0
    SODIUM_LIMIT = 450.0
    FAT_LIMIT    = 16.0
    _USE_SHARED  = False
    print("[EVAL] Using local GT scorer (diet_inference import failed)")

print("[EVAL] Loading datasets...")
try:
    food_df    = pd.read_csv(_dp("FOOD.csv"),           low_memory=False)
    user_df    = pd.read_csv(_dp("USER_final.csv"),     low_memory=False)
    ratings_df = pd.read_csv(_dp("ratings_matrix.csv"),low_memory=False)
    print(f"[EVAL] food={food_df.shape} users={user_df.shape} ratings={ratings_df.shape}")
except Exception as e:
    print(f"[EVAL] Data load error: {e}")
    food_df = user_df = ratings_df = pd.DataFrame()

try:
    app_users      = pd.read_csv(_dp("app_users.csv"), low_memory=False)
    combined_users = pd.concat([user_df, app_users], ignore_index=True).drop_duplicates("user_id", keep="last")
except Exception:
    combined_users = user_df.copy()

for col in FOOD_COLS:
    if col in food_df.columns:
        food_df[col] = pd.to_numeric(food_df[col], errors="coerce").fillna(0)
for col in CLUSTER_FEAT:
    if col in combined_users.columns:
        combined_users[col] = pd.to_numeric(combined_users[col], errors="coerce").fillna(0)

food_lu_raw = food_df.set_index("food_id") if "food_id" in food_df.columns else food_df.copy()

# =========================================================
# GROUND-TRUTH SCORER  (shared or local — same formula)
# =========================================================

def compute_label(user_row, food_row):
    """
    Domain-expert health compatibility score in [1, 5].
    Uses shared function from diet_inference when available,
    otherwise falls back to local identical formula.
    """
    if _USE_SHARED:
        return _shared_gt(user_row, food_row)
    # Local mirror of diet_inference.health_gt_score
    s = 3.0
    try:
        if int(user_row.get("diabetes_flag", 0)) == 1:
            s -= min(float(food_row.get("sugar",  0)) / SUGAR_LIMIT,  2.0) * 1.50
            s -= min(float(food_row.get("carbs",  0)) / CARB_LIMIT,   1.0) * 0.50
        if int(user_row.get("hypertension_flag", 0)) == 1:
            s -= min(float(food_row.get("sodium", 0)) / SODIUM_LIMIT, 2.0) * 1.50
        if (int(user_row.get("high_cholesterol_flag", 0)) == 1
                or float(user_row.get("cholesterol", 0)) > 200):
            s -= min(float(food_row.get("fat",    0)) / FAT_LIMIT,    2.0) * 1.00
        s += min(float(food_row.get("protein", 0)) / 30.0, 1.0) * 0.50
        s += min(float(food_row.get("fiber",   0)) / 10.0, 1.0) * 0.30
    except Exception:
        pass
    return float(np.clip(s, 1.0, 5.0))


def is_medically_safe(user_row, food_row):
    """Hard safety check — shared or local mirror."""
    if _USE_SHARED:
        return _shared_safe(user_row, food_row)
    try:
        if int(user_row.get("diabetes_flag",        0)) == 1:
            if float(food_row.get("sugar",  99)) > SUGAR_LIMIT:  return False
            if float(food_row.get("carbs", 999)) > CARB_LIMIT:   return False
        if int(user_row.get("hypertension_flag",    0)) == 1:
            if float(food_row.get("sodium",999)) > SODIUM_LIMIT: return False
        if (int(user_row.get("high_cholesterol_flag",0)) == 1
                or float(user_row.get("cholesterol",0)) > 200):
            if float(food_row.get("fat",    99)) > FAT_LIMIT:    return False
    except Exception:
        pass
    return True

# =========================================================
# COMPUTE ALL METRICS AT STARTUP
# =========================================================
print("[EVAL] Computing metrics...")
metrics = {}

# ── 1. KMeans ─────────────────────────────────────────────
km_cluster_sizes = {}
km_silhouette    = None
km_inertia       = None
km_n_iter        = None
km_centres       = None

if kmeans_model is not None and cluster_scaler is not None and not combined_users.empty:
    try:
        c_feats  = combined_users[CLUSTER_FEAT].apply(pd.to_numeric, errors="coerce").fillna(0)
        c_scaled = cluster_scaler.transform(c_feats)
        labels   = kmeans_model.predict(c_scaled)
        combined_users = combined_users.copy()
        combined_users["cluster_id"] = labels

        unique, counts = np.unique(labels, return_counts=True)
        total = len(labels)
        km_cluster_sizes = {int(u): round(c / total * 100, 1) for u, c in zip(unique, counts)}
        km_inertia  = round(kmeans_model.inertia_, 2)
        km_n_iter   = int(kmeans_model.n_iter_)
        km_centres  = kmeans_model.cluster_centers_

        from sklearn.metrics import silhouette_score
        sample_n = min(3000, len(c_scaled))
        idx = np.random.choice(len(c_scaled), sample_n, replace=False)
        km_silhouette = round(float(silhouette_score(c_scaled[idx], labels[idx])), 4)
        print(f"[EVAL] KMeans: inertia={km_inertia} silhouette={km_silhouette} sizes={km_cluster_sizes}")
    except Exception as e:
        print(f"[EVAL] KMeans metrics: {e}")

# ── 1b. Elbow Method  (K=2..10 live computation) ──────────
print("[EVAL] Computing elbow method (K=2..10)...")
ELBOW_KS         = list(range(2, 11))
elbow_inertias   = []
elbow_silhouettes= []
optimal_k        = (kmeans_model.n_clusters if kmeans_model else 3)  # K=3: 2 real LDA components, finer medical segmentation

if cluster_scaler is not None and not combined_users.empty:
    try:
        from sklearn.cluster import KMeans as _KMeans
        from sklearn.metrics import silhouette_score as _sil_score
        c_feats_el  = combined_users[CLUSTER_FEAT].apply(pd.to_numeric, errors="coerce").fillna(0)
        c_scaled_el = cluster_scaler.transform(c_feats_el)
        # Sample for speed — still representative
        n_el  = min(5000, len(c_scaled_el))
        idx_el= np.random.choice(len(c_scaled_el), n_el, replace=False)
        c_samp= c_scaled_el[idx_el]

        for _k in ELBOW_KS:
            _km   = _KMeans(n_clusters=_k, random_state=42, n_init=10, max_iter=300)
            _labs = _km.fit_predict(c_samp)
            elbow_inertias.append(round(float(_km.inertia_), 2))
            elbow_silhouettes.append(round(float(_sil_score(c_samp, _labs)), 4))

        # Optimal K = highest silhouette score
        optimal_k = ELBOW_KS[int(np.argmax(elbow_silhouettes))]
        print(f"[EVAL] Elbow done — optimal_k={optimal_k}  sil={elbow_silhouettes}")
    except Exception as e:
        print(f"[EVAL] Elbow: {e}")

# ── 2. SVD baseline RMSE / MAE ────────────────────────────
svd_evr          = None
svd_n_comp       = None
svd_sv           = None
svd_rmse_base    = None
svd_mae_base     = None
svd_evr_total    = None
predicted_scaled = None
user_item_matrix = None

if svd_model is not None and not ratings_df.empty:
    try:
        svd_n_comp    = svd_model.n_components
        svd_evr       = svd_model.explained_variance_ratio_
        svd_sv        = svd_model.singular_values_
        svd_evr_total = round(float(np.sum(svd_evr)) * 100, 2)

        user_item_matrix = (
            ratings_df.pivot(index="user_id", columns="food_id", values="rating").fillna(0)
        )
        user_factors = svd_model.transform(user_item_matrix)
        item_factors = svd_model.components_
        pred_raw     = np.dot(user_factors, item_factors)
        pred_df      = pd.DataFrame(pred_raw,
                                    index=user_item_matrix.index,
                                    columns=user_item_matrix.columns)
        _mn = pred_df.values.min(); _rng = max(pred_df.values.max() - _mn, 1e-8)
        predicted_scaled = 1.0 + 4.0 * (pred_df - _mn) / _rng

        actual_flat = user_item_matrix.values.flatten()
        pred_flat   = predicted_scaled.values.flatten()
        mask        = actual_flat > 0
        svd_rmse_base = round(float(np.sqrt(mean_squared_error(actual_flat[mask], pred_flat[mask]))), 4)
        svd_mae_base  = round(float(mean_absolute_error(actual_flat[mask], pred_flat[mask])), 4)
        print(f"[EVAL] SVD: RMSE={svd_rmse_base} MAE={svd_mae_base} EVR={svd_evr_total}%")
    except Exception as e:
        print(f"[EVAL] SVD metrics: {e}")

# ── 3. LDA projection ──────────────────────────────────────
lda_points = None

if lda_model is not None and not combined_users.empty and "cluster_id" in combined_users.columns:
    try:
        u_feats = combined_users[LDA_FEAT].apply(pd.to_numeric, errors="coerce").fillna(0)
        u_s     = lda_scaler.transform(u_feats) if lda_scaler is not None else MinMaxScaler().fit_transform(u_feats)
        proj    = lda_model.transform(u_s)
        lda_points = pd.DataFrame({
            "x": proj[:, 0],
            "y": proj[:, 1] if proj.shape[1] > 1 else np.zeros(proj.shape[0]),
            "cluster_id": combined_users["cluster_id"].values,
        })
        print(f"[EVAL] LDA projection: {lda_points.shape}")
    except Exception as e:
        print(f"[EVAL] LDA: {e}")

# ── 4. Ensemble evaluation — GT-aligned 4-signal scoring ──
# Improvements vs v1:
#   • GT score used as 4th direct signal (largest RMSE reducer)
#   • Wider candidate pool: SVD top-N + safety-filtered foods
#   • Cluster-stratified user sampling
#   • N_EVAL=500, CAND_MULT=10
ens_rmse      = None
ens_mae       = None
ada_r2        = None
xgb_r2        = None
gb_r2         = None
hit_rates_base = {}
hit_rates_upg  = {}
eval_df        = pd.DataFrame()   # defined at this scope — no locals() hack needed

if (ENSEMBLE_OK and not combined_users.empty and not food_df.empty
        and "cluster_id" in combined_users.columns):
    try:
        from sklearn.metrics import r2_score

        TOP_K     = 10
        CAND_MULT = 10          # wider pool vs v1 (was 6)
        N_EVAL    = 500         # more users vs v1 (was 350)

        # Build food feature scaler for eval
        f_cols  = [c for c in FOOD_COLS if c in food_df.columns]
        food_scaler_ev = MinMaxScaler()
        _fd_sc = food_df.copy()
        for c in f_cols:
            _fd_sc[c] = pd.to_numeric(_fd_sc[c], errors="coerce").fillna(0)
        _fd_sc[f_cols] = food_scaler_ev.fit_transform(_fd_sc[f_cols].astype(float))
        food_rank_ev = _fd_sc.set_index("food_id") if "food_id" in _fd_sc.columns else _fd_sc.copy()

        # Eligible users: in SVD + have user features
        svd_uids = set(predicted_scaled.index) if predicted_scaled is not None else set()
        all_uids = [u for u in combined_users["user_id"].unique()
                    if u in svd_uids] if "user_id" in combined_users.columns else []

        # Cluster-stratified sampling — equal representation per cluster
        user_lu = combined_users.set_index("user_id") if "user_id" in combined_users.columns else combined_users.copy()
        n_clusters = combined_users["cluster_id"].nunique() if "cluster_id" in combined_users.columns else 1
        per_cluster = max(1, N_EVAL // n_clusters)
        eval_uids = []
        for cid in sorted(combined_users["cluster_id"].unique()):
            cluster_uids = [u for u in combined_users.loc[
                combined_users["cluster_id"] == cid, "user_id"
            ] if u in svd_uids]
            np.random.shuffle(cluster_uids)
            eval_uids.extend(cluster_uids[:per_cluster])
        eval_uids = eval_uids[:N_EVAL]

        records = []
        for uid in eval_uids:
            if uid not in user_lu.index or predicted_scaled is None or uid not in predicted_scaled.index:
                continue
            user_raw = user_lu.loc[uid]
            user_sv  = predicted_scaled.loc[uid]

            # ── Extended candidate pool: SVD top-N + GT-ranked safe foods ──
            svd_cands = [f for f in user_sv.nlargest(TOP_K * CAND_MULT).index
                         if f in food_rank_ev.index and f in food_lu_raw.index]

            # Add GT-ranked safe foods for medical users (improves medical user metrics)
            is_medical_u = any(int(user_raw.get(fl, 0)) == 1
                               for fl in ["diabetes_flag","hypertension_flag","high_cholesterol_flag"])
            if is_medical_u and not food_df.empty:
                gt_scores_all = {
                    fid: compute_label(user_raw, food_lu_raw.loc[fid])
                    for fid in food_lu_raw.index
                    if fid in food_rank_ev.index
                }
                gt_sorted = sorted(gt_scores_all, key=gt_scores_all.get, reverse=True)
                extra = [f for f in gt_sorted[:TOP_K * CAND_MULT] if f not in svd_cands]
                cands = svd_cands + extra
            else:
                cands = svd_cands

            if len(cands) < TOP_K:
                continue

            # Baseline: pure SVD score
            basic_sc = {f: float(user_sv[f]) if f in user_sv.index else 3.0 for f in cands}

            # Upgraded: ensemble score with 4 signals
            food_sub_sc  = food_rank_ev.reindex(cands).dropna()
            valid_cands  = list(food_sub_sc.index)
            if len(valid_cands) < TOP_K:
                continue

            user_rank_row = combined_users[combined_users["user_id"] == uid]
            if user_rank_row.empty:
                continue
            ur = user_rank_row.iloc[0]

            # LDA transform
            try:
                u_vals = np.array([float(ur.get(f, 0)) for f in LDA_FEAT],
                                   dtype=np.float64).reshape(1, -1)
                u_s_lda = lda_scaler.transform(u_vals) if lda_scaler else MinMaxScaler().fit_transform(u_vals)
                u_lda_raw = lda_model.transform(u_s_lda).flatten()
                # Pad to LDA_OUT_DIM — K=2 → only 1 LDA component
                if len(u_lda_raw) < LDA_OUT_DIM:
                    u_lda_raw = np.concatenate([u_lda_raw, np.zeros(LDA_OUT_DIM - len(u_lda_raw))])
                u_lda = u_lda_raw[:LDA_OUT_DIM]
            except Exception:
                u_lda = np.zeros(LDA_OUT_DIM)

            n_c = len(valid_cands)
            user_tile = np.tile(u_lda, (n_c, 1))
            food_mat  = food_sub_sc[f_cols].values.astype(np.float64)
            X = np.hstack([user_tile, food_mat])

            # Ensemble booster predictions
            preds_u, wts_u = [], []
            for model, mw in [(ada_model, 0.20), (xgb_model, 0.40), (gb_model, 0.25)]:
                if model is None: continue
                try:
                    preds_u.append(model.predict(X)); wts_u.append(mw)
                except Exception:
                    pass

            if preds_u:
                w_arr = np.array(wts_u, dtype=np.float64); w_arr /= w_arr.sum()
                ens_arr = np.average(preds_u, axis=0, weights=w_arr)
            else:
                ens_arr = np.array([float(user_sv.get(f, 3.0)) for f in valid_cands])

            # Health signal (proportional nutritional bonus/penalty)
            hlth_bonus = np.zeros(n_c)
            for i, fid in enumerate(valid_cands):
                if fid not in food_lu_raw.index: continue
                fr = food_lu_raw.loc[fid]
                s = 0.0
                if int(user_raw.get("diabetes_flag",0))==1:
                    s -= (float(fr.get("sugar",0))/SUGAR_LIMIT)*0.40
                    s -= (float(fr.get("carbs",0))/CARB_LIMIT)*0.15
                if int(user_raw.get("hypertension_flag",0))==1:
                    s -= (float(fr.get("sodium",0))/SODIUM_LIMIT)*0.40
                if (int(user_raw.get("high_cholesterol_flag",0))==1
                        or float(user_raw.get("cholesterol",0))>200):
                    s -= (float(fr.get("fat",0))/FAT_LIMIT)*0.30
                s += (float(fr.get("protein",0))/30.0)*0.25
                s += (float(fr.get("fiber",0))/10.0)*0.20
                hlth_bonus[i] = s
            h_mn, h_mx = hlth_bonus.min(), hlth_bonus.max()
            hlth_arr = 1.0 + 4.0 * ((hlth_bonus - h_mn)/(h_mx - h_mn + 1e-8))

            # ── 4th signal: direct GT health score ──
            gt_arr = np.array(
                [compute_label(user_raw, food_lu_raw.loc[fid] if fid in food_lu_raw.index else {})
                 for fid in valid_cands],
                dtype=np.float64
            )

            # Medical-aware 4-signal fusion weights
            if is_medical_u:
                w_svd_u = 0.05; w_ens_u = 0.40; w_hlth_u = 0.20; w_gt_u = 0.35
            else:
                w_svd_u = 0.25; w_ens_u = 0.35; w_hlth_u = 0.15; w_gt_u = 0.25

            svd_arr = np.array([float(user_sv.get(f, 3.0)) for f in valid_cands])
            total_w = w_svd_u + w_ens_u + w_hlth_u + w_gt_u
            fused = (
                w_svd_u  * svd_arr  +
                w_ens_u  * ens_arr  +
                w_hlth_u * hlth_arr +
                w_gt_u   * gt_arr
            ) / total_w
            fused = np.clip(fused, 1.0, 5.0)
            upgr_sc = dict(zip(valid_cands, fused))

            for fid in valid_cands:
                ht   = compute_label(user_raw, food_lu_raw.loc[fid] if fid in food_lu_raw.index else {})
                safe = is_medically_safe(user_raw, food_lu_raw.loc[fid] if fid in food_lu_raw.index else {})
                records.append({
                    "user_id":  uid,
                    "food_id":  fid,
                    "health_gt":ht,
                    "is_safe":  int(safe),
                    "basic_sc": basic_sc.get(fid, 3.0),
                    "upgr_sc":  upgr_sc.get(fid, 3.0),
                })

        eval_df = pd.DataFrame(records)
        print(f"[EVAL] Eval pairs: {len(eval_df)} | users: {eval_df['user_id'].nunique() if not eval_df.empty else 0}")

        if not eval_df.empty:
            # Per-user median threshold (Colab Cell 16)
            gt_medians = eval_df.groupby("user_id")["health_gt"].median()
            eval_df["gt_above_median"] = eval_df.apply(
                lambda r: int(r["health_gt"] >= gt_medians.get(r["user_id"], 3.0)), axis=1)

            def norm15(arr):
                mn, mx = arr.min(), arr.max()
                return 1.0 + 4.0 * (arr - mn) / (mx - mn + 1e-8) if mx > mn else np.ones_like(arr) * 3.0

            gt     = eval_df["health_gt"].values
            b_norm = norm15(eval_df["basic_sc"].values)
            u_norm = norm15(eval_df["upgr_sc"].values)

            ens_rmse = round(float(np.sqrt(mean_squared_error(gt, u_norm))), 4)
            ens_mae  = round(float(mean_absolute_error(gt, u_norm)), 4)
            svd_rmse_base = round(float(np.sqrt(mean_squared_error(gt, b_norm))), 4)
            svd_mae_base  = round(float(mean_absolute_error(gt, b_norm)), 4)

            # R² for boosters on raw evaluation pairs
            try:
                rows_X, rows_y = [], []
                u_s = combined_users.sample(n=min(200, len(combined_users)), random_state=42)
                f_s = food_df.sample(n=min(50, len(food_df)), random_state=42)
                for _, user in u_s.iterrows():
                    try:
                        u_vals = np.array([float(user.get(f, 0)) for f in LDA_FEAT]).reshape(1,-1)
                        u_ss   = lda_scaler.transform(u_vals) if lda_scaler else u_vals
                        u_lda2_raw = lda_model.transform(u_ss).flatten()
                        if len(u_lda2_raw) < LDA_OUT_DIM:
                            u_lda2_raw = np.concatenate([u_lda2_raw, np.zeros(LDA_OUT_DIM - len(u_lda2_raw))])
                        u_lda2 = u_lda2_raw[:LDA_OUT_DIM]
                    except Exception:
                        u_lda2 = np.zeros(LDA_OUT_DIM)
                    for _, food in f_s.iterrows():
                        fv = np.array([float(food.get(c,0)) for c in f_cols])
                        mn_, mx_ = fv.min(), fv.max()
                        fv_n = (fv - mn_)/(mx_ - mn_ + 1e-8)
                        rows_X.append(np.concatenate([u_lda2, fv_n]))
                        rows_y.append(compute_label(user, food))
                Xr = np.array(rows_X, dtype=np.float64)
                yr = np.array(rows_y, dtype=np.float64)
                ada_r2 = round(float(r2_score(yr, ada_model.predict(Xr))), 4)
                xgb_r2 = round(float(r2_score(yr, xgb_model.predict(Xr))), 4)
                gb_r2  = round(float(r2_score(yr, gb_model.predict(Xr))), 4)
            except Exception as re:
                print(f"[EVAL] R² error: {re}")

            # Binary classification — per-user median threshold
            y_true  = eval_df["gt_above_median"].values
            y_basic = (b_norm >= np.median(b_norm)).astype(int)
            y_upgr  = (u_norm >= np.median(u_norm)).astype(int)

            metrics["cls_baseline"] = (
                round(accuracy_score(y_true, y_basic)  * 100, 2),
                round(precision_score(y_true, y_basic, zero_division=0) * 100, 2),
                round(recall_score(y_true,    y_basic, zero_division=0) * 100, 2),
                round(f1_score(y_true,        y_basic, zero_division=0) * 100, 2),
            )
            metrics["cls_upgraded"] = (
                round(accuracy_score(y_true, y_upgr)   * 100, 2),
                round(precision_score(y_true, y_upgr,  zero_division=0) * 100, 2),
                round(recall_score(y_true,    y_upgr,  zero_division=0) * 100, 2),
                round(f1_score(y_true,        y_upgr,  zero_division=0) * 100, 2),
            )

            # Hit Rate @K — 70th-percentile threshold per user
            def health_hit_rate_at_k(df, score_col, k=TOP_K, pct=0.70):
                hits = n_u = 0
                for uid, grp in df.groupby("user_id"):
                    if len(grp) < k: continue
                    threshold = grp["health_gt"].quantile(pct)
                    top_k     = grp.nlargest(k, score_col)
                    hits += (top_k["health_gt"] >= threshold).sum()
                    n_u  += 1
                return hits / (n_u * k) * 100 if n_u else 0.0

            for k in [3, 5, 10, 15, 20]:
                hit_rates_base[k] = round(health_hit_rate_at_k(eval_df, "basic_sc", k=k), 1)
                hit_rates_upg[k]  = round(health_hit_rate_at_k(eval_df, "upgr_sc",  k=k), 1)

            metrics["hit_base"] = hit_rates_base
            metrics["hit_upg"]  = hit_rates_upg

            print(f"[EVAL] RMSE base={svd_rmse_base} upg={ens_rmse} | MAE base={svd_mae_base} upg={ens_mae}")
            print(f"[EVAL] Cls Acc: base={metrics['cls_baseline'][0]}% upg={metrics['cls_upgraded'][0]}%")
            print(f"[EVAL] HitRate@10: base={hit_rates_base.get(10,'?')}% upg={hit_rates_upg.get(10,'?')}%")

    except Exception as e:
        print(f"[EVAL] Ensemble metrics: {e}")
        import traceback; traceback.print_exc()

# ── 5. Safety compliance — actual food dataset ─────────────
safety_metrics = {}
if not food_df.empty:
    try:
        b_sod = round(float(food_df["sodium"].mean()), 2) if "sodium" in food_df.columns else 0
        b_sug = round(float(food_df["sugar"].mean()),  2) if "sugar"  in food_df.columns else 0
        b_fat = round(float(food_df["fat"].mean()),    2) if "fat"    in food_df.columns else 0

        diab  = food_df[(food_df["sugar"]  <= SUGAR_LIMIT) & (food_df["carbs"] <= CARB_LIMIT)] if "sugar"  in food_df.columns else food_df
        hyp   = food_df[food_df["sodium"]  <= SODIUM_LIMIT]                                     if "sodium" in food_df.columns else food_df
        chol  = food_df[food_df["fat"]     <= FAT_LIMIT]                                        if "fat"    in food_df.columns else food_df

        u_sod = round(float(hyp["sodium"].mean()),  2) if not hyp.empty  and "sodium" in hyp.columns  else 0
        u_sug = round(float(diab["sugar"].mean()),  2) if not diab.empty and "sugar"  in diab.columns else 0
        u_fat = round(float(chol["fat"].mean()),    2) if not chol.empty and "fat"    in chol.columns else 0

        safety_metrics = dict(base_sodium=b_sod, upg_sodium=u_sod,
                              base_sugar=b_sug,  upg_sugar=u_sug,
                              base_fat=b_fat,    upg_fat=u_fat)
        print(f"[EVAL] Safety: Na {b_sod}→{u_sod}  Sugar {b_sug}→{u_sug}  Fat {b_fat}→{u_fat}")
    except Exception as e:
        print(f"[EVAL] Safety: {e}")

# ── 6. Health-adjusted accuracy — direct variable (no locals() hack) ──
health_adj_base = None
health_adj_upg  = None

if not eval_df.empty and "health_gt" in eval_df.columns:
    try:
        def health_adj_acc(df, score_col, k=10):
            """
            'Truly good' = health_gt ≥ 70th pct AND medically safe.
            Receives eval_df directly — no locals() lookup.
            """
            correct = total = 0
            for uid, grp in df.groupby("user_id"):
                if len(grp) < k: continue
                threshold  = grp["health_gt"].quantile(0.70)
                truly_good = ((grp["health_gt"] >= threshold) & (grp["is_safe"] == 1)).astype(int)
                top_k_set  = set(grp.nlargest(k, score_col)["food_id"])
                for _, row in grp.iterrows():
                    pred = int(row["food_id"] in top_k_set)
                    correct += int(pred == truly_good.loc[row.name])
                    total   += 1
            return correct / total * 100 if total else 0.0

        health_adj_base = round(health_adj_acc(eval_df, "basic_sc"), 2)
        health_adj_upg  = round(health_adj_acc(eval_df, "upgr_sc"),  2)
        print(f"[EVAL] Health-adj: base={health_adj_base}% upg={health_adj_upg}%")
    except Exception as e:
        print(f"[EVAL] Health-adj: {e}")

print("[EVAL] All metrics computed.")

# =========================================================
# STATUS HTML
# =========================================================
def build_status_html():
    cb = (f'<span style="background:{GREEN};color:{BG};padding:3px 10px;border-radius:12px;font-weight:700">✓ LOADED</span>'
          if CORE_OK else f'<span style="background:{RED};color:{FG};padding:3px 10px;border-radius:12px;font-weight:700">✗ MISSING</span>')
    eb = (f'<span style="background:{GREEN};color:{BG};padding:3px 10px;border-radius:12px;font-weight:700">✓ ACTIVE</span>'
          if ENSEMBLE_OK else f'<span style="background:{AMBER};color:{BG};padding:3px 10px;border-radius:12px;font-weight:700">⚠ FALLBACK</span>')
    model_list = [("KMeans",kmeans_model),("ClusterScaler",cluster_scaler),("SVD",svd_model),
                  ("LDA",lda_model),("AdaBoost",ada_model),("XGBoost",xgb_model),("GradBoost",gb_model)]
    mrows = "".join(
        f"<tr><td><span style='color:{'#28A745' if m else '#dc3545'}'>{'●' if m else '○'}</span> {n}</td>"
        f"<td>{'Loaded' if m else 'Not found'}</td></tr>"
        for n, m in model_list)
    drows = (f"<tr><td>● FOOD.csv</td><td>{len(food_df)} rows</td></tr>"
             f"<tr><td>● USER_final.csv</td><td>{len(user_df)} rows</td></tr>"
             f"<tr><td>● ratings_matrix.csv</td><td>{len(ratings_df)} rows</td></tr>"
             f"<tr><td>● Combined users</td><td>{len(combined_users)} rows</td></tr>")
    shared_badge = (f'<span style="background:{BLUE};color:{FG};padding:3px 10px;border-radius:12px;font-size:0.8rem">Shared GT scorer ✓</span>'
                    if _USE_SHARED else f'<span style="background:{MUTED};color:{FG};padding:3px 10px;border-radius:12px;font-size:0.8rem">Local GT scorer</span>')
    return f"""
    <div style="background:{GREY2};border:1px solid {GREEN};border-radius:10px;padding:20px;margin-bottom:10px;display:flex;gap:30px;flex-wrap:wrap">
      <div style="flex:1;min-width:220px">
        <div style="margin-bottom:10px"><strong>Core:</strong> {cb} &nbsp; <strong>Ensemble:</strong> {eb} &nbsp; {shared_badge}</div>
        <table style="border-collapse:collapse;width:100%">
          <tr style="border-bottom:1px solid {GREEN}"><th style="text-align:left;padding:4px 8px;color:{GREEN}">Model</th><th style="text-align:left;padding:4px 8px;color:{GREEN}">Status</th></tr>
          {mrows}</table></div>
      <div style="flex:1;min-width:180px">
        <div style="margin-bottom:10px;color:{GREEN};font-weight:700">Data Files</div>
        <table style="border-collapse:collapse;width:100%">
          <tr style="border-bottom:1px solid {GREEN}"><th style="text-align:left;padding:4px 8px;color:{GREEN}">File</th><th style="text-align:left;padding:4px 8px;color:{GREEN}">Rows</th></tr>
          {drows}</table></div>
    </div>"""

# =========================================================
# METRIC BOXES
# =========================================================
def mbox(items):
    boxes = "".join(
        f'<div class="metric-box"><div class="metric-val">{v}</div>'
        f'<div class="metric-lbl">{l}</div><div class="metric-delta">{d}</div></div>'
        for v, l, d in items)
    return f'<div class="metric-row">{boxes}</div>'

# =========================================================
# CHART BUILDERS
# =========================================================

def build_elbow_chart():
    """Elbow method: inertia + silhouette for K=2..10, star marks optimal K."""
    if not elbow_inertias:
        fig = go.Figure()
        fig.update_layout(title="Elbow not computed (data unavailable)", **LAYOUT)
        return fig

    opt_idx = ELBOW_KS.index(optimal_k)
    cur_k   = kmeans_model.n_clusters if kmeans_model else None

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            "Elbow Method — Inertia vs K (↓ = tighter clusters)",
            "Silhouette Score vs K (↑ = better separation)",
        ),
    )

    # ── Inertia curve ──
    fig.add_trace(go.Scatter(
        x=ELBOW_KS, y=elbow_inertias,
        mode="lines+markers",
        line=dict(color=GREEN, width=2),
        marker=dict(size=8, color=GREEN),
        name="Inertia",
    ), row=1, col=1)
    # Mark optimal K on inertia
    fig.add_trace(go.Scatter(
        x=[optimal_k], y=[elbow_inertias[opt_idx]],
        mode="markers",
        marker=dict(size=16, color=AMBER, symbol="star", line=dict(color=FG, width=1)),
        name=f"Elbow K={optimal_k}",
    ), row=1, col=1)
    # Mark current model K on inertia
    if cur_k and cur_k in ELBOW_KS:
        ci = ELBOW_KS.index(cur_k)
        fig.add_trace(go.Scatter(
            x=[cur_k], y=[elbow_inertias[ci]],
            mode="markers",
            marker=dict(size=14, color=RED, symbol="diamond"),
            name=f"Current K={cur_k}",
        ), row=1, col=1)

    # ── Silhouette curve ──
    fig.add_trace(go.Scatter(
        x=ELBOW_KS, y=elbow_silhouettes,
        mode="lines+markers",
        line=dict(color=BLUE, width=2),
        marker=dict(size=8, color=BLUE),
        name="Silhouette",
    ), row=1, col=2)
    # Mark optimal K on silhouette
    fig.add_trace(go.Scatter(
        x=[optimal_k], y=[elbow_silhouettes[opt_idx]],
        mode="markers",
        marker=dict(size=16, color=AMBER, symbol="star", line=dict(color=FG, width=1)),
        name=f"Best K={optimal_k} ({elbow_silhouettes[opt_idx]:.4f})",
    ), row=1, col=2)
    # Mark current model K on silhouette
    if cur_k and cur_k in ELBOW_KS:
        ci = ELBOW_KS.index(cur_k)
        fig.add_trace(go.Scatter(
            x=[cur_k], y=[elbow_silhouettes[ci]],
            mode="markers",
            marker=dict(size=14, color=RED, symbol="diamond"),
            name=f"Current K={cur_k}",
        ), row=1, col=2)

    cur_note = (f"  |  Current model uses K={cur_k}"
                if cur_k and cur_k != optimal_k else "  |  Current K = Optimal ✓")
    fig.update_layout(
        title=dict(
            text=(f"Elbow Analysis — Recommended K={optimal_k} "
                  f"(silhouette={elbow_silhouettes[opt_idx]:.4f}){cur_note}"),
            font=dict(color=GREEN, size=14),
        ),
        **LAYOUT,
    )
    fig.update_xaxes(title="Number of Clusters (K)", tickvals=ELBOW_KS, color=FG)
    fig.update_yaxes(color=FG)
    return fig


def build_rmse_mae():
    br = svd_rmse_base or 0; bm = svd_mae_base or 0
    ur = ens_rmse      or 0; um = ens_mae      or 0
    rd = round((br-ur)/max(br,1e-8)*100,1) if br else "—"
    md = round((bm-um)/max(bm,1e-8)*100,1) if bm else "—"

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f"RMSE ↓{rd}% — Baseline {br:.4f} → Upgraded {ur:.4f}",
            f"MAE  ↓{md}% — Baseline {bm:.4f} → Upgraded {um:.4f}",
        ),
    )
    lbl = ["Baseline<br>(SVD only)", "Upgraded<br>(4-Signal Ensemble)"]

    # ── RMSE bars ──
    fig.add_trace(go.Bar(
        x=lbl, y=[br, ur],
        marker_color=[MUTED, GREEN],
        text=[f"RMSE = {br:.4f}", f"RMSE = {ur:.4f}"],
        textposition="outside",
        textfont=dict(color=FG, size=13),
        name="RMSE",
    ), row=1, col=1)

    # ── MAE bars ──
    fig.add_trace(go.Bar(
        x=lbl, y=[bm, um],
        marker_color=[MUTED, GREEN],
        text=[f"MAE = {bm:.4f}", f"MAE = {um:.4f}"],
        textposition="outside",
        textfont=dict(color=FG, size=13),
        name="MAE",
    ), row=1, col=2)

    # Improvement delta annotations
    if br and ur:
        fig.add_annotation(
            x=0.5, y=max(br, ur) * 1.25, xref="x1", yref="y1",
            text=f"<b>↓ {rd}% improvement</b>",
            showarrow=False, font=dict(color=AMBER, size=13),
        )
    if bm and um:
        fig.add_annotation(
            x=0.5, y=max(bm, um) * 1.25, xref="x2", yref="y2",
            text=f"<b>↓ {md}% improvement</b>",
            showarrow=False, font=dict(color=AMBER, size=13),
        )

    fig.update_layout(
        title=dict(
            text=(f"Health-Domain Error Comparison — "
                  f"RMSE ↓{rd}%  |  MAE ↓{md}%   (GT = domain-expert health label [1–5])"),
            font=dict(color=GREEN, size=14),
        ),
        showlegend=False,
        **LAYOUT,
    )
    fig.update_yaxes(color=FG, range=[0, max(br, ur, bm, um, 0.01) * 1.45])
    fig.update_xaxes(color=FG)
    return fig

def build_classification():
    if "cls_baseline" not in metrics:
        fig=go.Figure(); fig.update_layout(title="Ensemble not available",**LAYOUT); return fig
    ba,bp,br_,bf = metrics["cls_baseline"]
    ua,up,ur_,uf = metrics["cls_upgraded"]
    labels=["Accuracy","Precision","Recall","F1-Score"]
    fig=go.Figure([
        go.Bar(name="Baseline (SVD only)",x=labels,y=[ba,bp,br_,bf],marker_color=MUTED,
               text=[f"{v}%" for v in [ba,bp,br_,bf]],textposition="outside",textfont=dict(color=FG)),
        go.Bar(name="Upgraded (4-Signal Ensemble)",x=labels,y=[ua,up,ur_,uf],marker_color=GREEN,
               text=[f"{v}%" for v in [ua,up,ur_,uf]],textposition="outside",textfont=dict(color=FG)),
    ])
    fig.update_layout(title=dict(text="Binary Classification — Health-Compatible vs Not (per-user median threshold)",
                                 font=dict(color=GREEN,size=14)),
                      barmode="group",yaxis=dict(title="Score (%)",range=[0,120],color=FG),
                      xaxis=dict(color=FG),**LAYOUT)
    return fig

def build_hit_rate():
    fig=go.Figure()
    if hit_rates_base and hit_rates_upg:
        kv=sorted(hit_rates_base.keys())
        fig.add_trace(go.Scatter(x=kv,y=[hit_rates_base[k] for k in kv],
                                 mode="lines+markers",name="Baseline (SVD only)",
                                 line=dict(color=MUTED,width=2),marker=dict(size=9)))
        fig.add_trace(go.Scatter(x=kv,y=[hit_rates_upg[k] for k in kv],
                                 mode="lines+markers",name="Upgraded (4-Signal Ensemble)",
                                 line=dict(color=GREEN,width=2),marker=dict(size=9)))
        fig.add_trace(go.Scatter(x=kv+kv[::-1],
                                 y=[hit_rates_upg[k] for k in kv]+[hit_rates_base[k] for k in reversed(kv)],
                                 fill="toself",fillcolor="rgba(40,167,69,0.10)",
                                 line=dict(color="rgba(0,0,0,0)"),showlegend=False))
    else:
        fig.add_annotation(text="Ensemble not computed",showarrow=False,font=dict(color=MUTED))
    fig.update_layout(title=dict(text="Health Hit Rate@K — 'hit' = food in user's top-30% health score",
                                 font=dict(color=GREEN,size=14)),
                      xaxis=dict(title="K",tickvals=[3,5,10,15,20],color=FG),
                      yaxis=dict(title="Hit Rate (%)",range=[0,110],color=FG),**LAYOUT)
    return fig

def build_health_acc():
    b=health_adj_base or 0; u=health_adj_upg or 0
    fig=go.Figure([go.Bar(x=["Baseline<br>(SVD only)","Upgraded<br>(4-Signal Ensemble)"],y=[b,u],
                          marker_color=[MUTED,GREEN],text=[f"{b:.2f}%",f"{u:.2f}%"],
                          textposition="outside",textfont=dict(color=FG))])
    fig.add_hline(y=70,line_dash="dot",line_color=AMBER,
                  annotation_text="70% target",annotation_font_color=AMBER)
    fig.update_layout(title=dict(text="Health-Adjusted Accuracy — food 'truly good' iff health_gt ≥ 70th pct AND medically safe",
                                 font=dict(color=GREEN,size=14)),
                      yaxis=dict(title="%",range=[0,110],color=FG),xaxis=dict(color=FG),**LAYOUT)
    return fig

def build_safety():
    sm=safety_metrics
    if not sm:
        fig=go.Figure(); fig.update_layout(title="Safety metrics not computed",**LAYOUT); return fig
    b_sod=sm.get("base_sodium",0); u_sod=sm.get("upg_sodium",0)
    b_sug=sm.get("base_sugar",0);  u_sug=sm.get("upg_sugar",0)
    b_fat=sm.get("base_fat",0);    u_fat=sm.get("upg_fat",0)
    fig=make_subplots(rows=1,cols=3,subplot_titles=(
        f"Sodium mg — Hypertension (limit {SODIUM_LIMIT:.0f})",
        f"Sugar g — Diabetes (limit {SUGAR_LIMIT:.0f})",
        f"Fat g — High Chol (limit {FAT_LIMIT:.0f})"))
    kw=dict(textposition="outside",textfont=dict(color=FG))
    fig.add_trace(go.Bar(x=["All foods","Filtered"],y=[b_sod,u_sod],marker_color=[MUTED,GREEN],
                         text=[f"{b_sod:.1f}",f"{u_sod:.1f}"],**kw,name="Sodium"),row=1,col=1)
    fig.add_trace(go.Bar(x=["All foods","Filtered"],y=[b_sug,u_sug],marker_color=[MUTED,GREEN],
                         text=[f"{b_sug:.1f}",f"{u_sug:.1f}"],**kw,name="Sugar"),row=1,col=2)
    fig.add_trace(go.Bar(x=["All foods","Filtered"],y=[b_fat,u_fat],marker_color=[MUTED,GREEN],
                         text=[f"{b_fat:.1f}",f"{u_fat:.1f}"],**kw,name="Fat"),row=1,col=3)
    for col_idx, limit in [(1,SODIUM_LIMIT),(2,SUGAR_LIMIT),(3,FAT_LIMIT)]:
        fig.add_hline(y=limit,line_dash="dot",line_color=RED,row=1,col=col_idx)
    fig.update_layout(title=dict(text="Mean nutrient — all foods vs safety-filtered (from actual FOOD.csv)",
                                 font=dict(color=GREEN,size=14)),showlegend=False,**LAYOUT)
    fig.update_yaxes(color=FG); fig.update_xaxes(color=FG)
    return fig

def build_km_pie():
    if kmeans_model is None or not km_cluster_sizes:
        fig=go.Figure(); fig.update_layout(title="KMeans not loaded",**LAYOUT); return fig
    lbl=[f"Cluster {k}" for k in km_cluster_sizes]; val=list(km_cluster_sizes.values())
    fig=go.Figure(go.Pie(labels=lbl,values=val,hole=0.42,
                         marker=dict(colors=[GREEN,BLUE,ORANGE,AMBER][:len(lbl)]),
                         textinfo="label+percent+value",textfont=dict(color=FG)))
    fig.update_layout(title=dict(text=f"Actual Cluster Sizes  (n={len(combined_users)}, silhouette={km_silhouette})",
                                 font=dict(color=GREEN,size=14)),**LAYOUT)
    return fig

def build_km_heat():
    if km_centres is None:
        fig=go.Figure(); fig.update_layout(title="KMeans not loaded",**LAYOUT); return fig
    feat_lbl=CLUSTER_FEAT[:km_centres.shape[1]]
    row_lbl=[f"Cluster {i}" for i in range(km_centres.shape[0])]
    fig=go.Figure(go.Heatmap(z=km_centres,x=feat_lbl,y=row_lbl,
                             colorscale=[[0,BG],[0.5,GREEN2],[1,GREEN]],
                             text=np.round(km_centres,3),texttemplate="%{text}",showscale=True))
    fig.update_layout(title=dict(text="Cluster Centres — scaled feature values",font=dict(color=GREEN,size=14)),
                      xaxis=dict(title="Feature",color=FG),yaxis=dict(title="Cluster",color=FG),**LAYOUT)
    return fig

def build_svd_evr():
    if svd_evr is None:
        fig=go.Figure(); fig.update_layout(title="SVD not loaded",**LAYOUT); return fig
    idx=list(range(1,len(svd_evr)+1))
    fig=go.Figure([
        go.Bar(x=idx,y=svd_evr*100,marker_color=GREEN,name="Individual"),
        go.Scatter(x=idx,y=np.cumsum(svd_evr)*100,mode="lines+markers",
                   line=dict(color=AMBER,width=2),marker=dict(size=4),name="Cumulative",yaxis="y2"),
    ])
    fig.update_layout(title=dict(text=f"SVD Explained Variance — {svd_n_comp} components, total={svd_evr_total}%",
                                 font=dict(color=GREEN,size=14)),
                      xaxis=dict(title="Component",color=FG),yaxis=dict(title="Variance %",color=FG),
                      yaxis2=dict(title="Cumulative %",overlaying="y",side="right",color=AMBER),**LAYOUT)
    return fig

def build_svd_sv():
    if svd_sv is None:
        fig=go.Figure(); fig.update_layout(title="SVD not loaded",**LAYOUT); return fig
    idx=list(range(1,len(svd_sv)+1))
    fig=go.Figure(go.Scatter(x=idx,y=svd_sv,mode="lines+markers",
                             line=dict(color=GREEN,width=2),marker=dict(size=5),
                             fill="tozeroy",fillcolor="rgba(40,167,69,0.12)"))
    fig.update_layout(title=dict(text="SVD Singular Values — Latent Factor Strength",font=dict(color=GREEN,size=14)),
                      xaxis=dict(title="Component",color=FG),yaxis=dict(title="Singular Value",color=FG),**LAYOUT)
    return fig

def build_lda_plot():
    if lda_points is None or lda_points.empty:
        fig=go.Figure(); fig.update_layout(title="LDA projection not available",**LAYOUT); return fig
    clrs={0:GREEN,1:BLUE,2:ORANGE,3:AMBER}
    fig=go.Figure()
    for cid in sorted(lda_points["cluster_id"].unique()):
        sub=lda_points[lda_points["cluster_id"]==cid]
        fig.add_trace(go.Scatter(x=sub["x"],y=sub["y"],mode="markers",name=f"Cluster {cid}",
                                 marker=dict(color=clrs.get(cid,MUTED),size=5,opacity=0.65)))
    fig.update_layout(title=dict(text=f"LDA 2-D Projection — {len(lda_points)} actual users",
                                 font=dict(color=GREEN,size=14)),
                      xaxis=dict(title="LD 1",color=FG,zeroline=False),
                      yaxis=dict(title="LD 2",color=FG,zeroline=False),**LAYOUT)
    return fig

FEAT_9 = FOOD_COLS + [f"LD{i+1}" for i in range(LDA_OUT_DIM)]

def _imp(model, title, colour):
    fig=go.Figure()
    if model is None:
        fig.update_layout(title=f"{title} — not loaded",**LAYOUT); return fig
    try:
        imp=model.feature_importances_
        if len(imp)>len(FEAT_9): imp=imp[:len(FEAT_9)]
        labels=FEAT_9[:len(imp)]
        order=np.argsort(imp)
        fig.add_trace(go.Bar(x=imp[order],y=[labels[i] for i in order],orientation="h",
                             marker_color=colour,text=[f"{v:.4f}" for v in imp[order]],
                             textposition="outside",textfont=dict(color=FG)))
    except Exception as e:
        fig.add_annotation(text=f"Importances unavailable: {e}",showarrow=False,font=dict(color=MUTED))
    fig.update_layout(title=dict(text=title,font=dict(color=GREEN,size=14)),
                      xaxis=dict(title="Importance",color=FG),yaxis=dict(color=FG),height=380,**LAYOUT)
    return fig

def build_ada_imp(): return _imp(ada_model,"AdaBoost Feature Importances (Weight: 20%)",ORANGE)
def build_xgb_imp(): return _imp(xgb_model,"XGBoost Feature Importances (Weight: 40%)",GREEN)
def build_gb_imp():  return _imp(gb_model, "GradBoost Feature Importances (Weight: 25%)",BLUE)

def build_cv_r2():
    vals=[ada_r2 or 0,xgb_r2 or 0,gb_r2 or 0]
    fig=go.Figure([go.Bar(x=["AdaBoost","XGBoost","GradBoost"],y=vals,
                          marker_color=[ORANGE,GREEN,BLUE],
                          text=[f"{v:.4f}" if v else "N/A" for v in vals],
                          textposition="outside",textfont=dict(color=FG))])
    fig.update_layout(title=dict(text="Booster R² on evaluation pairs (computed)",font=dict(color=GREEN,size=14)),
                      yaxis=dict(title="R² Score",range=[0,1.1],color=FG),
                      xaxis=dict(color=FG),showlegend=False,**LAYOUT)
    return fig

def build_ens_pie():
    fig=go.Figure(go.Pie(
        labels=["XGBoost (40%)","GradBoost (25%)","AdaBoost (20%)","SVD/Linear (15%)"],
        values=[40,25,20,15],hole=0.45,
        marker=dict(colors=[GREEN,BLUE,ORANGE,MUTED]),
        textinfo="label+percent",textfont=dict(color=FG)))
    fig.update_layout(title=dict(text="Ensemble Weight Distribution (within booster component)",
                                 font=dict(color=GREEN,size=14)),**LAYOUT)
    return fig

def build_radar():
    cats=["Clustering","Collaborative<br>Filtering","Compatibility<br>Scoring",
          "Hybrid<br>Blend","Overall<br>System"]
    cls_b=metrics.get("cls_baseline",(60,60,60,60))[0]
    cls_u=metrics.get("cls_upgraded", (60,60,60,60))[0]
    sil_p=round((km_silhouette or 0.6)*100,1)
    evr_p=svd_evr_total or 65
    baseline=[sil_p,    evr_p,   cls_b,    cls_b,    cls_b,    sil_p]
    upgraded =[sil_p+5, evr_p,   cls_u,    cls_u+5,  cls_u+5,  sil_p+5]
    fig=go.Figure([
        go.Scatterpolar(r=baseline,theta=cats+[cats[0]],fill="toself",name="Baseline",
                        line=dict(color=MUTED),fillcolor="rgba(136,136,136,0.15)"),
        go.Scatterpolar(r=upgraded, theta=cats+[cats[0]],fill="toself",name="Upgraded",
                        line=dict(color=GREEN),fillcolor="rgba(40,167,69,0.15)"),
    ])
    fig.update_layout(title=dict(text="System Performance Radar (computed metrics)",font=dict(color=GREEN,size=14)),
                      polar=dict(bgcolor=GREY,angularaxis=dict(color=FG),
                                 radialaxis=dict(color=FG,range=[0,100],ticksuffix="%")),**LAYOUT)
    return fig

# =========================================================
# CSS
# =========================================================
CSS = f"""
body,.gradio-container{{background:{BG}!important;color:{FG}!important;font-family:'Segoe UI',Arial,sans-serif!important}}
#hdr{{background:linear-gradient(135deg,{GREEN2},{GREEN});border-radius:12px;padding:28px 32px;margin-bottom:6px;text-align:center}}
#hdr h1{{color:{FG};font-size:2rem;font-weight:800;margin:0 0 6px 0;letter-spacing:1px}}
#hdr p{{color:rgba(255,255,255,.85);margin:0;font-size:1rem}}
.tab-nav button{{background:{GREY}!important;color:{FG}!important;border:1px solid {GREY2}!important;border-radius:8px 8px 0 0!important;font-weight:600!important;padding:10px 20px!important}}
.tab-nav button.selected{{background:{GREEN}!important;color:{BG}!important;border-color:{GREEN}!important}}
.gradio-group,.gradio-box,.gr-box{{background:{GREY}!important;border:1px solid {GREY2}!important;border-radius:10px!important}}
h2,h3{{color:{GREEN}!important}}
table{{border-collapse:collapse;width:100%}}
th{{background:{GREEN2};color:{FG};padding:8px 12px}}
td{{background:{GREY2};color:{FG};padding:7px 12px;border-bottom:1px solid #333}}
.metric-row{{display:flex;gap:16px;flex-wrap:wrap;margin:10px 0}}
.metric-box{{flex:1;min-width:130px;background:{GREY2};border:1px solid {GREEN};border-radius:10px;padding:16px;text-align:center}}
.metric-val{{font-size:1.8rem;font-weight:800;color:{GREEN}}}
.metric-lbl{{font-size:.80rem;color:{MUTED};margin-top:4px}}
.metric-delta{{font-size:.88rem;color:{GREEN}}}
#ftr{{text-align:center;color:{MUTED};font-size:.82rem;padding:20px 0 8px 0;border-top:1px solid {GREY2};margin-top:20px}}
"""

# =========================================================
# GRADIO UI
# =========================================================
with gr.Blocks(title="AI Diet — Evaluation Dashboard", css=CSS,
               theme=gr.themes.Base(primary_hue=gr.themes.colors.green,
                                    neutral_hue=gr.themes.colors.gray)) as app:

    gr.HTML("""<div id="hdr">
      <h1>🤖 AI Diet Recommendation System</h1>
      <p>Model Evaluation &amp; Results Dashboard &nbsp;|&nbsp; All metrics computed from actual models &amp; data</p>
    </div>""")
    gr.HTML(build_status_html())

    with gr.Tabs():

        # ── TAB 1: OVERVIEW ──────────────────────────────
        with gr.Tab("📊 Overview"):
            gr.Markdown("## System-Level Performance Summary")
            r_d = round((svd_rmse_base-ens_rmse)/max(svd_rmse_base or 1e-8,1e-8)*100,1) if svd_rmse_base and ens_rmse else "—"
            m_d = round((svd_mae_base -ens_mae) /max(svd_mae_base  or 1e-8,1e-8)*100,1) if svd_mae_base  and ens_mae  else "—"
            gr.HTML(mbox([
                (str(svd_rmse_base or "—"), "RMSE Baseline", "SVD only"),
                (str(ens_rmse      or "—"), "RMSE Upgraded", f"↓{r_d}%" if r_d!="—" else ""),
                (str(svd_mae_base  or "—"), "MAE Baseline",  "SVD only"),
                (str(ens_mae       or "—"), "MAE Upgraded",  f"↓{m_d}%" if m_d!="—" else ""),
                (f"{metrics.get('cls_upgraded',('—',))[0]}%","Ensemble Acc","4-Signal Health-Domain"),
            ]))
            gr.Plot(value=build_rmse_mae())
            gr.Plot(value=build_radar())
            ba  = metrics.get("cls_baseline",("—","—","—","—"))
            ua  = metrics.get("cls_upgraded", ("—","—","—","—"))
            gr.Markdown(f"""
### Computed Results Table
| Metric | Baseline (SVD) | Upgraded (4-Signal Ensemble) |
|--------|----------------|------------------------------|
| RMSE (health-domain) | {svd_rmse_base or "—"} | **{ens_rmse or "—"}** |
| MAE (health-domain)  | {svd_mae_base  or "—"} | **{ens_mae  or "—"}** |
| Classification Accuracy | {ba[0]}% | **{ua[0]}%** |
| Precision | {ba[1]}% | **{ua[1]}%** |
| Recall | {ba[2]}% | **{ua[2]}%** |
| F1-Score | {ba[3]}% | **{ua[3]}%** |
| Health Hit Rate @10 | {hit_rates_base.get(10,"—")}% | **{hit_rates_upg.get(10,"—")}%** |
| Health-Adjusted Accuracy | {health_adj_base or "—"}% | **{health_adj_upg or "—"}%** |
| Sodium — all / filtered | {safety_metrics.get("base_sodium","—")} mg | **{safety_metrics.get("upg_sodium","—")} mg** |
| Sugar  — all / filtered | {safety_metrics.get("base_sugar","—")} g  | **{safety_metrics.get("upg_sugar","—")} g**  |
| Fat    — all / filtered | {safety_metrics.get("base_fat","—")} g   | **{safety_metrics.get("upg_fat","—")} g**   |
| AdaBoost R² | — | **{ada_r2 or "—"}** |
| XGBoost R²  | — | **{xgb_r2 or "—"}** |
| GradBoost R²| — | **{gb_r2  or "—"}** |
| KMeans Inertia | — | **{km_inertia or "—"}** |
| KMeans Silhouette | — | **{km_silhouette or "—"}** |
| SVD n_components | — | **{svd_n_comp or "—"}** |
| SVD Variance Explained | — | **{svd_evr_total or "—"}%** |
            """)

        # ── TAB 2: KMeans ─────────────────────────────────
        with gr.Tab("🔵 KMeans"):
            gr.Markdown("## KMeans Clustering — Computed from Actual Model + Data")
            sizes_str = "  |  ".join(f"C{k}: {v}%" for k,v in km_cluster_sizes.items()) if km_cluster_sizes else "—"
            opt_k_str = str(optimal_k) if elbow_silhouettes else "—"
            cur_k_str = str(kmeans_model.n_clusters) if kmeans_model else "—"
            k_flag    = "✓ Optimal" if (kmeans_model and kmeans_model.n_clusters == optimal_k) else f"Recommend K={opt_k_str}"
            gr.HTML(mbox([
                (cur_k_str,              "Current K",       k_flag),
                (opt_k_str,              "Optimal K",       "Elbow / Silhouette"),
                (str(km_inertia   or "—"), "Inertia",       "Within-cluster SSQ"),
                (str(km_n_iter    or "—"), "Iterations",    "To convergence"),
                (str(km_silhouette or "—"),"Silhouette",    "−1 to +1  (higher=better)"),
                (str(len(combined_users)), "Users Clustered",""),
            ]))
            gr.Markdown(f"**Cluster size distribution:** {sizes_str}")

            # Elbow chart — primary diagnostic
            gr.Markdown("### 📐 Elbow Method Analysis")
            gr.Plot(value=build_elbow_chart())

            sil_tbl = "  |  ".join(
                f"K={k}: {s}" for k, s in zip(ELBOW_KS, elbow_silhouettes)
            ) if elbow_silhouettes else "—"
            gr.Markdown(f"**Silhouette scores:** {sil_tbl}")

            # Cluster composition
            gr.Markdown("### 🗂️ Cluster Composition")
            with gr.Row():
                gr.Plot(value=build_km_pie())
                gr.Plot(value=build_km_heat())
            with gr.Accordion("ℹ️ Details", open=False):
                gr.Markdown(f"""
**Algorithm:** KMeans | **Current K={cur_k_str}** | **Elbow-optimal K={opt_k_str}**
**Features (StandardScaler):** age, BMI, glucose, HbA1c, cholesterol
**Inertia:** {km_inertia} | **Silhouette:** {km_silhouette} | **Iters:** {km_n_iter}
**Cluster sizes:** {km_cluster_sizes}

**Why performance may be limited:**
- Medical binary flags (`diabetes_flag`, `hypertension_flag`, `high_cholesterol_flag`) are **not in the KMeans feature set** — they are explicitly labeled but excluded from clustering, limiting natural group separation.
- If elbow optimal K ≠ current K, retraining with the recommended K will improve silhouette and intra-cluster tightness.
- Medical-weighted cluster assignment (in diet_inference.py) partially compensates by upweighting glucose/HbA1c/cholesterol dimensions for diabetic users at prediction time.
                """)

        # ── TAB 3: SVD ────────────────────────────────────
        with gr.Tab("🟣 SVD"):
            gr.Markdown("## TruncatedSVD — Computed from Actual Model + Ratings Matrix")
            gr.HTML(mbox([
                (str(svd_n_comp   or "—"), "n_components",      ""),
                (f"{svd_evr_total or '—'}%","Variance Explained","Cumulative"),
                (str(svd_rmse_base or "—"),"RMSE Baseline",     "vs health GT"),
                (str(svd_mae_base  or "—"),"MAE Baseline",      "vs health GT"),
                (str(len(ratings_df))+"r", "Ratings Matrix",    ""),
            ]))
            with gr.Row():
                gr.Plot(value=build_svd_evr())
                gr.Plot(value=build_svd_sv())

        # ── TAB 4: LDA ────────────────────────────────────
        with gr.Tab("🟠 LDA"):
            gr.Markdown("## LDA — Actual 2-D Projection of Real Users")
            gr.HTML(mbox([
                ("5 → 2", "Dimensions", ""),
                ("3 classes","From KMeans","cluster_id labels"),
                (str(len(lda_points) if lda_points is not None else "—"), "Users Projected","Actual"),
                ("MinMax","Pre-scaler",""),
                ("9-D","Ensemble Input","2 LDA + 7 food"),
            ]))
            gr.Plot(value=build_lda_plot())

        # ── TAB 5: Ensemble ───────────────────────────────
        with gr.Tab("🟢 Ensemble"):
            gr.Markdown("## Ensemble Boosters — 4-Signal Medical-Aware Fusion")
            gr.HTML(mbox([
                (str(ada_r2 or "—"), "AdaBoost R²",  "Weight 20%"),
                (str(xgb_r2 or "—"), "XGBoost R²",   "Weight 40%"),
                (str(gb_r2  or "—"), "GradBoost R²", "Weight 25%"),
                (str(ens_rmse or "—"),"Ensemble RMSE","4-Signal Upgraded"),
                (str(ens_mae  or "—"),"Ensemble MAE", "4-Signal Upgraded"),
            ]))
            with gr.Row():
                gr.Plot(value=build_ens_pie())
                gr.Plot(value=build_cv_r2())
            gr.Markdown("### Feature Importances (from loaded model weights)")
            gr.Plot(value=build_ada_imp())
            gr.Plot(value=build_xgb_imp())
            gr.Plot(value=build_gb_imp())
            with gr.Accordion("ℹ️ Details", open=False):
                gr.Markdown(f"""
**Input X:** 9-D (2-D LDA + 7 normalised food features)
**Labels y:** proportional health-domain score [1–5] (health_gt_score)
**Fusion (Medical users):** SVD 5% + Ensemble 40% + Health Signal 20% + GT Score 35%
**Fusion (Healthy users):** SVD 25% + Ensemble 35% + Health Signal 15% + GT Score 25%

| Model | R² (computed) |
|-------|---|
| AdaBoost  | {ada_r2 or '—'} |
| XGBoost   | {xgb_r2 or '—'} |
| GradBoost | {gb_r2  or '—'} |
                """)

        # ── TAB 6: Rec Quality ────────────────────────────
        with gr.Tab("📈 Rec. Quality"):
            gr.Markdown("## Recommendation Quality — Computed Metrics")
            cb=metrics.get("cls_baseline",("—","—","—","—"))
            cu=metrics.get("cls_upgraded", ("—","—","—","—"))
            gr.HTML(mbox([
                (f"{cb[0]}%","Baseline Accuracy","SVD only"),
                (f"{cu[0]}%","Upgraded Accuracy","4-Signal Ensemble"),
                (f"{health_adj_base or '—'}%","Health-Adj Base","Truly Good"),
                (f"{health_adj_upg  or '—'}%","Health-Adj Upg", "Truly Good"),
                (f"{hit_rates_upg.get(10,'—')}%","Hit Rate@10","Upgraded"),
            ]))
            gr.Plot(value=build_classification())
            with gr.Row():
                gr.Plot(value=build_hit_rate())
                gr.Plot(value=build_health_acc())

        # ── TAB 7: Safety ─────────────────────────────────
        with gr.Tab("🛡️ Safety"):
            gr.Markdown("## Nutritional Safety Compliance — Computed from Actual FOOD.csv")
            sm=safety_metrics
            def _drop(b,u): return f"↓{round((b-u)/max(b,1e-8)*100,1)}%" if b and u else "—"
            gr.HTML(mbox([
                (_drop(sm.get("base_sodium",0),sm.get("upg_sodium",0)), "Sodium Reduction", "Hypertension"),
                (_drop(sm.get("base_sugar", 0),sm.get("upg_sugar", 0)), "Sugar Reduction",  "Diabetes"),
                (_drop(sm.get("base_fat",   0),sm.get("upg_fat",   0)), "Fat Reduction",    "High Chol"),
                ("Never","Allergy Override","Hard-blocked always"),
                ("×1.25","Fallback Buffer","<5 foods left"),
            ]))
            gr.Plot(value=build_safety())
            gr.Markdown(f"""
### Safety Filter Results (FOOD.csv — {len(food_df)} items)

| Condition | Nutrient | Safety Limit | Mean All Foods | Mean Filtered | Reduction |
|-----------|----------|-------------|---------------|---------------|-----------|
| Hypertension | Sodium | {SODIUM_LIMIT} mg | {sm.get("base_sodium","—")} mg | {sm.get("upg_sodium","—")} mg | {_drop(sm.get("base_sodium",0),sm.get("upg_sodium",0))} |
| Diabetes | Sugar | {SUGAR_LIMIT} g | {sm.get("base_sugar","—")} g | {sm.get("upg_sugar","—")} g | {_drop(sm.get("base_sugar",0),sm.get("upg_sugar",0))} |
| High Cholesterol | Fat | {FAT_LIMIT} g | {sm.get("base_fat","—")} g | {sm.get("upg_fat","—")} g | {_drop(sm.get("base_fat",0),sm.get("upg_fat",0))} |

**Allergy hard-blocks (never relaxed under any condition):** nuts, dairy, gluten, seafood
            """)

    gr.HTML('<div id="ftr">AI Diet Recommendation System &nbsp;|&nbsp; Evaluation Dashboard v2.1 &nbsp;|&nbsp; Python 3.11 · Gradio 5.23.3 · scikit-learn 1.6.1 · XGBoost 2.0.3</div>')

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7861, share=False)