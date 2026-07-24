# =========================================================
# AI DIET RECOMMENDATION WEB APP
# app.py  v3.0  —  Stable Navigation + Full Fallbacks
# Python 3.11 | Gradio 4.44.1
# =========================================================

import gradio as gr
import pandas as pd
import numpy as np
import os, json, sys, re, subprocess
import plotly.graph_objects as go
from datetime import datetime
from dateutil.relativedelta import relativedelta

pd.options.mode.chained_assignment = None

# ── ML backend ────────────────────────────────────────────
try:
    from diet_inference import (
        generate_plan_for_new_user,
        get_top_n_per_meal,
        food_df  as _inf_food_df,
        user_lookup as _inf_user_lookup,
    )
    _ML_OK = True
except Exception as _e:
    print(f"[IMPORT WARNING] diet_inference: {_e}")
    _ML_OK = False
    _inf_food_df     = pd.DataFrame()
    _inf_user_lookup = pd.Series(dtype=object)

    def generate_plan_for_new_user(p):
        return {"cluster_id": 0, "target_calories": 2000,
                "recommendations": pd.DataFrame(), "meal_plan": {}}

    def get_top_n_per_meal(uid, top_n=10, blacklist=None):
        empty = {m: [] for m in ["breakfast", "lunch", "dinner", "snack"]}
        return empty, empty, True

# =========================================================
# CONSTANTS
# =========================================================

BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
DATA_DIR         = os.path.join(BASE_DIR, "data")
MODEL_DIR        = os.path.join(BASE_DIR, "models")
ASSETS_DIR       = os.path.join(BASE_DIR, "assets")

USER_FILE        = os.path.join(DATA_DIR, "app_users.csv")
USER_DETAIL_FILE = os.path.join(DATA_DIR, "user_detail.csv")
PROGRESS_FILE    = os.path.join(DATA_DIR, "progress.csv")
STATE_FILE       = os.path.join(DATA_DIR, "system_state.json")
FOOD_FILE        = os.path.join(DATA_DIR, "FOOD.csv")
SAVED_PLAN_FILE  = os.path.join(DATA_DIR, "saved_plans.json")

MEAL_TYPES = ["breakfast", "lunch", "dinner", "snack"]
MEAL_ICONS = {
    "breakfast": "🌅 Breakfast",
    "lunch":     "☀️ Lunch",
    "dinner":    "🌙 Dinner",
    "snack":     "🍎 Snack",
}
TOP_N      = 10
DISP_COLS  = ["dish_name", "meal_type", "calories", "protein",
              "carbs", "fat", "sugar", "fiber", "sodium"]

# =========================================================
# I/O HELPERS
# =========================================================

def _rcsv(path, cols=None):
    try:
        if not os.path.exists(path):
            return pd.DataFrame(columns=cols or [])
        df = pd.read_csv(path)
        return df
    except Exception as e:
        print(f"[CSV READ] {path}: {e}")
        return pd.DataFrame(columns=cols or [])

def _wcsv(df, path):
    try:
        df.to_csv(path, index=False)
        return True
    except Exception as e:
        print(f"[CSV WRITE] {path}: {e}")
        return False

def _rjson(path, default=None):
    default = default if default is not None else {}
    try:
        if not os.path.exists(path):
            return default
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default

def _wjson(path, data):
    try:
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"[JSON WRITE] {path}: {e}")

# =========================================================
# INITIALISE DATA FILES
# =========================================================

def _init():
    for d in [DATA_DIR, MODEL_DIR, ASSETS_DIR]:
        os.makedirs(d, exist_ok=True)

    schemas = {
        USER_FILE: [
            "user_id", "age", "gender", "pregnancy_status", "BMI",
            "glucose", "hba1c", "cholesterol", "diabetes_flag",
            "hypertension_flag", "activity_level", "weight_goal",
            "vegetarian", "vegan", "nut_allergy", "dairy_allergy",
            "gluten_allergy", "seafood_allergy", "created_at",
        ],
        USER_DETAIL_FILE: ["user_id", "name", "age", "location", "phone", "gmail", "gender"],
        PROGRESS_FILE:    ["user_id", "date", "BMI"],
    }
    for path, cols in schemas.items():
        if not os.path.exists(path):
            _wcsv(pd.DataFrame(columns=cols), path)
    if not os.path.exists(STATE_FILE):
        _wjson(STATE_FILE, {"last_retrain_count": 0})
    if not os.path.exists(SAVED_PLAN_FILE):
        _wjson(SAVED_PLAN_FILE, {})

_init()

# =========================================================
# FOOD DATASET
# =========================================================

def _load_food():
    try:
        df = _rcsv(FOOD_FILE)
        if df.empty and not _inf_food_df.empty:
            df = _inf_food_df.copy()
        if "dish_name" in df.columns:
            df["_name_low"] = df["dish_name"].str.lower().fillna("")
        if "meal_type" in df.columns:
            df["meal_type"] = df["meal_type"].str.lower().str.strip().fillna("")
        for c in ["calories", "protein", "carbs", "fat", "sugar", "fiber", "sodium"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        return df
    except Exception as e:
        print(f"[FOOD LOAD] {e}")
        return pd.DataFrame()

food_df = _load_food()

def _top_foods_display():
    """Default food table — top 20 by protein."""
    if food_df.empty:
        return pd.DataFrame(columns=DISP_COLS)
    cols = [c for c in DISP_COLS if c in food_df.columns]
    df   = food_df.copy()
    if "protein" in df.columns:
        df = df.sort_values("protein", ascending=False)
    return df[cols].head(20).reset_index(drop=True)

# =========================================================
# USER MANAGEMENT
# =========================================================

def _next_uid():
    try:
        u = _rcsv(USER_FILE)
        if u.empty or "user_id" not in u.columns:
            return 10001
        mx = u["user_id"].max()
        return int(mx) + 1 if pd.notna(mx) else 10001
    except Exception:
        return 10001

def _save_detail(detail):
    try:
        df  = _rcsv(USER_DETAIL_FILE)
        uid = detail["user_id"]
        if not df.empty and "user_id" in df.columns:
            df = df[df["user_id"] != uid]
        df = pd.concat([df, pd.DataFrame([detail])], ignore_index=True)
        _wcsv(df, USER_DETAIL_FILE)
    except Exception as e:
        print(f"[SAVE DETAIL] {e}")

def _save_app_user(profile):
    keep = [
        "user_id", "age", "gender", "pregnancy_status", "BMI",
        "glucose", "hba1c", "cholesterol", "diabetes_flag",
        "hypertension_flag", "activity_level", "weight_goal",
        "vegetarian", "vegan", "nut_allergy", "dairy_allergy",
        "gluten_allergy", "seafood_allergy", "created_at",
    ]
    try:
        row   = {k: profile.get(k) for k in keep}
        users = _rcsv(USER_FILE)
        uid   = profile["user_id"]
        if not users.empty and "user_id" in users.columns:
            users = users[users["user_id"] != uid]
        users = pd.concat([users, pd.DataFrame([row])], ignore_index=True)
        _wcsv(users, USER_FILE)
    except Exception as e:
        print(f"[SAVE USER] {e}")

def _save_bmi(user_id, bmi):
    try:
        prog  = _rcsv(PROGRESS_FILE)
        today = datetime.now().strftime("%Y-%m-%d")
        uid, b = int(user_id), float(bmi)
        if not prog.empty and "user_id" in prog.columns:
            mask = (prog["user_id"] == uid) & (prog["date"] == today)
            if mask.any():
                prog.loc[mask, "BMI"] = b
                _wcsv(prog, PROGRESS_FILE)
                return
        prog = pd.concat(
            [prog, pd.DataFrame([{"user_id": uid, "date": today, "BMI": b}])],
            ignore_index=True
        )
        _wcsv(prog, PROGRESS_FILE)
    except Exception as e:
        print(f"[SAVE BMI] {e}")

def _check_retrain():
    try:
        users = _rcsv(USER_FILE)
        state = _rjson(STATE_FILE, {"last_retrain_count": 0})
        count = len(users)
        last  = state.get("last_retrain_count", 0)
        if count > 0 and count % 100 == 0 and count != last:
            script = os.path.join(BASE_DIR, "retrain_models.py")
            if os.path.exists(script):
                subprocess.run([sys.executable, script], check=True, timeout=600)
                state["last_retrain_count"] = count
                _wjson(STATE_FILE, state)
                print("[RETRAIN] Completed.")
    except Exception as e:
        print(f"[RETRAIN] {e}")

# =========================================================
# AUTH
# =========================================================

def login_user(name, uid_raw):
    try:
        name = str(name or "").strip()
        if not name:
            return None, "⚠️ Please enter your full name."
        if uid_raw is None or str(uid_raw).strip() in ("", "None"):
            return None, "⚠️ Please enter your User ID."
        uid   = int(float(uid_raw))
        users = _rcsv(USER_FILE)
        if users.empty or "user_id" not in users.columns:
            return None, "❌ No users found. Please create an account first."
        if uid not in users["user_id"].values:
            return None, "❌ User ID not found. Please check or create an account."
        detail = _rcsv(USER_DETAIL_FILE)
        if not detail.empty and "user_id" in detail.columns:
            row = detail[detail["user_id"] == uid]
            if not row.empty:
                stored = str(row.iloc[0].get("name", "")).strip().lower()
                if stored and stored != name.lower():
                    return None, "❌ Name does not match our records."
        return uid, "✅ Login successful!"
    except (ValueError, TypeError):
        return None, "❌ Invalid User ID — must be a number."
    except Exception as e:
        return None, f"❌ Login error: {e}"

# =========================================================
# PROFILE BUILDER
# =========================================================

def _build_ml_profile(uid, age, gender, preg, bmi, glucose, hba1c,
                       chol, diabetes, hyp, activity, goal,
                       veg, vegan, nut, dairy, gluten, seafood):
    yn    = lambda v: 1 if str(v).strip() == "Yes" else 0
    g_int = 0 if str(gender).strip() == "Male" else 1
    p_int = 1 if (g_int == 1 and str(preg).strip() == "Yes") else 0

    bmi_f = float(bmi)
    age_i = int(float(age))
    if bmi_f <= 0:
        raise ValueError("BMI must be positive.")
    if age_i <= 0:
        raise ValueError("Age must be positive.")
    if float(glucose) < 0 or float(hba1c) < 0 or float(chol) < 0:
        raise ValueError("Health values cannot be negative.")

    return {
        "user_id":           int(uid),
        "age":               age_i,
        "gender":            g_int,
        "pregnancy_status":  p_int,
        "BMI":               bmi_f,
        "glucose":           float(glucose),
        "hba1c":             float(hba1c),
        "cholesterol":       float(chol),
        "diabetes_flag":     yn(diabetes),
        "hypertension_flag": yn(hyp),
        "activity_level":    str(activity),
        "weight_goal":       str(goal),
        "vegetarian":        yn(veg),
        "vegan":             yn(vegan),
        "nut_allergy":       yn(nut),
        "dairy_allergy":     yn(dairy),
        "gluten_allergy":    yn(gluten),
        "seafood_allergy":   yn(seafood),
        "created_at":        datetime.now().strftime("%Y-%m-%d"),
    }

# =========================================================
# DASHBOARD
# =========================================================

def load_dashboard(user_id):
    try:
        uid     = int(user_id)
        users   = _rcsv(USER_FILE)
        details = _rcsv(USER_DETAIL_FILE)

        u_row = users[users["user_id"] == uid] if not users.empty else pd.DataFrame()
        d_row = details[details["user_id"] == uid] if not details.empty else pd.DataFrame()

        if u_row.empty:
            return "⚠️ User data not found. Please log in again."

        u = u_row.iloc[0]
        d = d_row.iloc[0] if not d_row.empty else pd.Series(dtype=object)

        def dg(s, k, fb="—"):
            try:
                v = s.get(k) if hasattr(s, "get") else s[k]
                return str(v) if pd.notna(v) and str(v).strip() else fb
            except Exception:
                return fb

        name  = dg(d, "name", "User")
        loc   = dg(d, "location")
        phone = dg(d, "phone")
        gmail = dg(d, "gmail")

        bmi = float(u.get("BMI", 0) or 0)
        if   bmi < 18.5:  bs = "Underweight ⚠️"
        elif bmi <= 24.9: bs = "Healthy ✅"
        elif bmi <= 29.9: bs = "Overweight ⚠️"
        else:             bs = "Obese ⚠️"

        diet = ("Vegan 🌱"       if u.get("vegan", 0) == 1
                else "Vegetarian 🥦" if u.get("vegetarian", 0) == 1
                else "No restriction")

        alg_map = [("Nuts",    u.get("nut_allergy",    0)),
                   ("Dairy",   u.get("dairy_allergy",  0)),
                   ("Gluten",  u.get("gluten_allergy", 0)),
                   ("Seafood", u.get("seafood_allergy",0))]
        allergies = ", ".join(k for k, v in alg_map if v == 1) or "None"

        saved     = _rjson(SAVED_PLAN_FILE, {}).get(str(uid))
        plan_info = f"Saved on {saved['saved_at']}" if saved else "No plan saved yet"

        return f"""## 👋 Welcome back, {name}!

| Detail | Value |
|---|---|
| 🆔 User ID | **{uid}** |
| 🎂 Age | {int(u.get("age", 0))} yrs |
| 📍 Location | {loc} |
| 📧 Email | {gmail} |
| 📱 Phone | {phone} |
| ⚖️ BMI | **{bmi:.1f}** ({bs}) |
| 🏃 Activity Level | {u.get("activity_level", "—")} |
| 🎯 Weight Goal | {u.get("weight_goal", "—")} |
| 🩺 Diabetes | {"Yes" if u.get("diabetes_flag", 0) == 1 else "No"} |
| 🩺 Hypertension | {"Yes" if u.get("hypertension_flag", 0) == 1 else "No"} |
| 🥗 Diet Preference | {diet} |
| ⚠️ Allergies | {allergies} |
| 💾 Saved Meal Plan | {plan_info} |
"""
    except Exception as e:
        return f"⚠️ Dashboard error: {e}"

def load_saved_plan_md(user_id):
    try:
        saved = _rjson(SAVED_PLAN_FILE, {}).get(str(int(user_id)))
        if not saved:
            return ""
        return (f"### 💾 Your Saved Meal Plan\n"
                f"*Saved on {saved['saved_at']}*\n\n{saved['plan']}")
    except Exception:
        return ""

def load_community_top_picks():
    """Top 3 most recommended foods per meal from saved plans; fallback to protein rank."""
    try:
        saved_all   = _rjson(SAVED_PLAN_FILE, {})
        meal_counts = {m: {} for m in MEAL_TYPES}
        cur_meal    = None

        for entry in saved_all.values():
            plan_text = entry.get("plan", "")
            for line in plan_text.splitlines():
                # Detect meal section header
                for meal in MEAL_TYPES:
                    if MEAL_ICONS[meal] in line:
                        cur_meal = meal
                        break
                # Detect dish name like **1. Dish Name**
                m = re.match(r"\*\*\d+\.\s+(.+?)\*\*", line.strip())
                if m and cur_meal:
                    dish = m.group(1).strip()
                    meal_counts[cur_meal][dish] = meal_counts[cur_meal].get(dish, 0) + 1

        sections = []
        for meal in MEAL_TYPES:
            icon = MEAL_ICONS[meal]
            counts = meal_counts[meal]
            if counts:
                top3 = sorted(counts.items(), key=lambda x: -x[1])[:3]
                items = "\n".join(
                    f"{i+1}. **{name}** *(chosen by {cnt} user{'s' if cnt>1 else ''})*"
                    for i, (name, cnt) in enumerate(top3)
                )
            else:
                # Fallback: protein-ranked food_df
                if not food_df.empty:
                    mdf = food_df.copy()
                    if "meal_type" in mdf.columns:
                        sub = mdf[mdf["meal_type"] == meal]
                        mdf = sub if not sub.empty else mdf
                    if "protein" in mdf.columns:
                        mdf = mdf.sort_values("protein", ascending=False)
                    rows = mdf.head(3)
                    if not rows.empty:
                        items = "\n".join(
                            f"{i+1}. **{row.get('dish_name','—')}**  "
                            f"🔥 {float(row.get('calories',0)):.0f} kcal · "
                            f"💪 {float(row.get('protein',0)):.1f}g protein"
                            for i, (_, row) in enumerate(rows.iterrows())
                        )
                    else:
                        items = "*No food data available.*"
                else:
                    items = "*No food data loaded.*"
            sections.append(f"#### {icon}\n{items}")
        return "\n\n".join(sections)
    except Exception as e:
        print(f"[COMMUNITY PICKS] {e}")
        return "⚠️ Could not load community picks."

# =========================================================
# EDIT PROFILE
# =========================================================

def get_edit_defaults(user_id):
    try:
        uid = int(user_id)
        det = _rcsv(USER_DETAIL_FILE)
        usr = _rcsv(USER_FILE)
        d   = (det[det["user_id"] == uid].iloc[0]
               if not det.empty and uid in det["user_id"].values
               else pd.Series(dtype=object))
        u   = (usr[usr["user_id"] == uid].iloc[0]
               if not usr.empty and uid in usr["user_id"].values
               else pd.Series(dtype=object))

        def sg(s, k, fb):
            try:
                v = s.get(k) if hasattr(s, "get") else s[k]
                return v if pd.notna(v) else fb
            except Exception:
                return fb

        return (str(sg(d, "name", "")),
                str(sg(d, "location", "")),
                str(sg(d, "phone", "")),
                str(sg(d, "gmail", "")),
                str(sg(u, "activity_level", "low")),
                str(sg(u, "weight_goal", "maintain")),
                float(sg(u, "BMI", 22.0)))
    except Exception:
        return "", "", "", "", "low", "maintain", 22.0

def save_profile_edits(uid, name, loc, phone, gmail, activity, goal, new_bmi):
    try:
        uid = int(uid)
        det = _rcsv(USER_DETAIL_FILE)
        if not det.empty and uid in det["user_id"].values:
            updates = [("name", name), ("location", loc),
                       ("phone", phone), ("gmail", gmail)]
            for col, val in updates:
                if val and str(val).strip():
                    det.loc[det["user_id"] == uid, col] = str(val).strip()
            _wcsv(det, USER_DETAIL_FILE)

        usr = _rcsv(USER_FILE)
        if not usr.empty and uid in usr["user_id"].values:
            if activity:
                usr.loc[usr["user_id"] == uid, "activity_level"] = activity
            if goal:
                usr.loc[usr["user_id"] == uid, "weight_goal"] = goal
            if new_bmi and float(new_bmi) > 0:
                usr.loc[usr["user_id"] == uid, "BMI"] = float(new_bmi)
                _save_bmi(uid, float(new_bmi))
            _wcsv(usr, USER_FILE)
        return "✅ Profile updated successfully!"
    except Exception as e:
        return f"❌ Update error: {e}"

# =========================================================
# MEAL PLAN HELPERS
# =========================================================

def _food_md(i, f):
    nm  = f.get("dish_name", "—")
    cal = float(f.get("calories", 0) or 0)
    pro = float(f.get("protein",  0) or 0)
    crb = float(f.get("carbs",    0) or 0)
    fat = float(f.get("fat",      0) or 0)
    sgr = float(f.get("sugar",    0) or 0)
    fbr = float(f.get("fiber",    0) or 0)
    sod = float(f.get("sodium",   0) or 0)
    return (f"**{i}. {nm}**  \n"
            f"🔥 {cal:.0f} kcal · 💪 Protein {pro:.1f}g · 🌾 Carbs {crb:.1f}g · "
            f"🧈 Fat {fat:.1f}g · 🍬 Sugar {sgr:.1f}g · "
            f"🌿 Fiber {fbr:.1f}g · 🧂 Na {sod:.0f}mg")

def _meal_section_md(meal, foods):
    icon  = MEAL_ICONS.get(meal, meal.capitalize())
    if not foods:
        return f"### {icon}\n\n⚠️ *No foods found for your requirements.*\n"
    lines = "\n\n---\n\n".join(_food_md(i + 1, f) for i, f in enumerate(foods))
    return f"### {icon}\n\n{lines}\n"

def plan_to_md(plan):
    return "\n\n".join(_meal_section_md(m, plan.get(m, [])) for m in MEAL_TYPES)

def _cb_labels(foods):
    return [f"{i+1}. {f.get('dish_name', '?')}" for i, f in enumerate(foods)]

# =========================================================
# TRY-NEW PLAN  (session blacklist swap)
# =========================================================

def apply_try_new(plan, cands, blacklist, sel_b, sel_l, sel_d, sel_s):
    sel_map  = {"breakfast": sel_b or [], "lunch": sel_l or [],
                "dinner": sel_d or [],    "snack": sel_s or []}
    new_plan = {m: list(v) for m, v in plan.items()}
    new_cands= {m: list(v) for m, v in cands.items()}
    new_bl   = list(blacklist)
    exhausted= []

    for meal in MEAL_TYPES:
        foods   = new_plan[meal]
        indices = set()
        for s in sel_map[meal]:
            m = re.match(r"^(\d+)\.", str(s))
            if m:
                indices.add(int(m.group(1)) - 1)

        for idx in sorted(indices):
            if idx >= len(foods):
                continue
            old_id = foods[idx].get("food_id")
            if old_id is not None and old_id not in new_bl:
                new_bl.append(old_id)

            placed = False
            q      = new_cands.get(meal, [])
            while q:
                nxt = q.pop(0)
                if nxt in new_bl:
                    continue
                if not food_df.empty and "food_id" in food_df.columns:
                    row = food_df[food_df["food_id"] == nxt]
                    if not row.empty:
                        foods[idx] = row.iloc[0].to_dict()
                        new_bl.append(nxt)
                        placed = True
                        break
            new_cands[meal] = q
            if not placed:
                exhausted.append(meal)

        new_plan[meal] = foods

    warn = ""
    if exhausted:
        u = sorted(set(exhausted))
        warn = (f"⚠️ No more alternatives for: **{', '.join(u)}**. "
                "Click *Generate New Plan* to reset all options.")
    return new_plan, new_cands, new_bl, warn

# =========================================================
# FOOD EXPLORER
# =========================================================

def search_food(query, meal_f, diet_f, cal_max, prot_min):
    try:
        if food_df.empty:
            return pd.DataFrame(columns=DISP_COLS), "⚠️ Food database not loaded."

        df   = food_df.copy()
        cols = [c for c in DISP_COLS if c in df.columns]

        if query and str(query).strip():
            q   = str(query).strip().lower()
            col = "_name_low" if "_name_low" in df.columns else "dish_name"
            df  = df[df[col].str.contains(q, regex=False, na=False)]

        if meal_f and meal_f != "All" and "meal_type" in df.columns:
            df = df[df["meal_type"] == meal_f.lower()]

        if diet_f == "Vegan Only" and "is_vegan" in df.columns:
            df = df[df["is_vegan"] == 1]
        elif diet_f == "Vegetarian Only" and "is_vegetarian" in df.columns:
            df = df[df["is_vegetarian"] == 1]

        if cal_max and float(cal_max) < 1000 and "calories" in df.columns:
            df = df[df["calories"] <= float(cal_max)]

        if prot_min and float(prot_min) > 0 and "protein" in df.columns:
            df = df[df["protein"] >= float(prot_min)]

        if df.empty:
            return pd.DataFrame(columns=cols), "⚠️ No foods match your criteria."

        result = df[cols].head(50).reset_index(drop=True)
        return result, f"✅ Showing {min(len(df), 50)} of {len(df)} results"
    except Exception as e:
        return pd.DataFrame(columns=DISP_COLS), f"❌ Search error: {e}"

# =========================================================
# BMI CHART
# =========================================================

def _empty_fig(msg="No data yet."):
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5,
                       xref="paper", yref="paper",
                       showarrow=False, font=dict(size=14, color="#444"))
    fig.update_layout(plot_bgcolor="#fff", paper_bgcolor="#fff",
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      margin=dict(l=20, r=20, t=40, b=20),
                      height=420, autosize=True)
    return fig

def build_bmi_chart(user_id, view):
    try:
        prog = _rcsv(PROGRESS_FILE)
        if prog.empty:
            return _empty_fig("No BMI data recorded yet.")
        ud = prog[prog["user_id"] == int(user_id)].copy()
        if ud.empty:
            return _empty_fig("No BMI entries for this user yet.")

        ud["date"] = pd.to_datetime(ud["date"], errors="coerce")
        ud = ud.dropna(subset=["date"]).sort_values("date")
        daily = ud.groupby(ud["date"].dt.date)["BMI"].last().reset_index()
        daily.columns = ["date", "BMI"]
        daily["date"] = pd.to_datetime(daily["date"])

        today      = pd.Timestamp.now().normalize()
        latest_bmi = float(daily["BMI"].iloc[-1]) if not daily.empty else 22.0

        # ── Chart line/marker colour: amber/violet ──
        lk = dict(line=dict(color="#E8896A", width=2.5),
                  marker=dict(size=7, color="#E8896A"))
        fig = go.Figure()

        if view == "Day":
            all_days = pd.date_range(today.replace(day=1), today, freq="D")
            bmap = {r["date"].date(): r["BMI"] for _, r in daily.iterrows()}
            x, y, last = [], [], latest_bmi
            for d in all_days:
                v = bmap.get(d.date(), last); last = v
                x.append(d.day); y.append(round(float(v), 2))
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name="BMI", **lk))
            fig.update_layout(title=f"BMI — {today.strftime('%B %Y')}",
                              xaxis_title="Day of Month",
                              xaxis=dict(tickmode="linear", dtick=1))

        elif view == "Month":
            months = [today - relativedelta(months=i) for i in range(11, -1, -1)]
            labels, vals, last = [], [], latest_bmi
            for m in months:
                sub = daily[(daily["date"].dt.year == m.year) &
                            (daily["date"].dt.month == m.month)]
                v = float(sub["BMI"].mean()) if not sub.empty else last
                if not sub.empty: last = v
                labels.append(m.strftime("%b %Y")); vals.append(round(v, 2))
            fig.add_trace(go.Scatter(x=labels, y=vals, mode="lines+markers",
                                     name="Avg BMI", **lk))
            fig.update_layout(title="BMI — Last 12 Months", xaxis_title="Month")

        elif view == "Year":
            years = [today.year - i for i in range(9, -1, -1)]
            labels, vals, last = [], [], latest_bmi
            for yr in years:
                sub = daily[daily["date"].dt.year == yr]
                v   = float(sub["BMI"].mean()) if not sub.empty else last
                if not sub.empty: last = v
                labels.append(str(yr)); vals.append(round(v, 2))
            # ── Bar fill colour: amber ──
            fig.add_trace(go.Bar(x=labels, y=vals,
                                 marker_color="#E8896A", name="Avg BMI"))
            fig.update_layout(title="BMI — Last 10 Years", xaxis_title="Year")

        else:  # All Time
            if len(daily) == 1:
                fig.add_trace(go.Scatter(
                    x=[daily["date"].dt.strftime("%Y-%m-%d").iloc[0]],
                    y=[round(float(daily["BMI"].iloc[0]), 2)],
                    mode="markers", marker=dict(size=12, color="#E8896A")))
            else:
                daily["month"] = daily["date"].dt.to_period("M")
                mn = daily.groupby("month")["BMI"].mean().reset_index()
                fig.add_trace(go.Scatter(
                    x=[str(m) for m in mn["month"]],
                    y=[round(float(v), 2) for v in mn["BMI"]],
                    mode="lines+markers", name="Avg BMI", **lk))
            fig.update_layout(title="BMI — All Time", xaxis_title="Date")

        fig.update_layout(
            yaxis_title="BMI",
            plot_bgcolor="#fff", paper_bgcolor="#fff",
            font=dict(family="Inter", color="#111", size=12),
            margin=dict(l=60, r=30, t=70, b=60),
            showlegend=False,
            height=420,
            autosize=True,
        )
        return fig
    except Exception as e:
        print(f"[CHART ERR] {e}")
        return _empty_fig(f"Chart error: {e}")

# =========================================================
# SIGNUP PIPELINE
# =========================================================

def run_full_signup(st):
    """Returns (uid, cluster, cal, plan_md, recs_md, error_msg)."""
    try:
        uid     = _next_uid()
        profile = _build_ml_profile(
            uid,
            st["age"],    st["gender"],  st["preg"],
            st["bmi"],    st["glucose"], st["hba1c"],
            st["chol"],   st["diabetes"],st["hyp"],
            st["activity"],st["goal"],
            st["veg"],    st["vegan"],   st["nut"],
            st["dairy"],  st["gluten"],  st["seafood"],
        )
        result = generate_plan_for_new_user(profile)
        _save_app_user(profile)
        _save_detail({
            "user_id":  uid,
            "name":     st.get("name", ""),
            "age":      st.get("age", ""),
            "location": st.get("location", ""),
            "phone":    st.get("phone", ""),
            "gmail":    st.get("gmail", ""),
            "gender":   st.get("gender", ""),
        })
        _save_bmi(uid, profile["BMI"])
        _check_retrain()

        cluster = result.get("cluster_id", 0)
        cal     = float(result.get("target_calories", 2000))
        recs    = result.get("recommendations", pd.DataFrame())
        m_plan  = result.get("meal_plan", {})

        # ── Recommendations markdown ──────────────────────
        recs_md = ""
        if recs is not None and not recs.empty:
            rf = recs.copy()
            # Dietary / allergy filters
            if profile.get("vegan", 0) == 1 and "is_vegan" in rf.columns:
                rf = rf[rf["is_vegan"] == 1]
            elif profile.get("vegetarian", 0) == 1 and "is_vegetarian" in rf.columns:
                rf = rf[rf["is_vegetarian"] == 1]
            for flag, col in [("nut_allergy", "has_nuts"),
                               ("dairy_allergy", "has_dairy"),
                               ("gluten_allergy", "has_gluten"),
                               ("seafood_allergy", "has_seafood")]:
                if profile.get(flag, 0) == 1 and col in rf.columns:
                    rf = rf[rf[col] != 1]
            if (profile.get("diabetes_flag", 0) == 1 or
                    profile.get("hypertension_flag", 0) == 1):
                if "calories" in rf.columns:
                    rf = rf.sort_values("calories")

            sections = []
            has_mt   = "meal_type" in rf.columns
            for meal in MEAL_TYPES:
                icon = MEAL_ICONS[meal]
                if has_mt:
                    sl = rf[rf["meal_type"].str.lower().str.strip() == meal].head(3)
                    if sl.empty:
                        sl = recs[recs["meal_type"].str.lower().str.strip() == meal].head(3)
                else:
                    off = MEAL_TYPES.index(meal) * 3
                    sl  = rf.iloc[off: off + 3]
                if sl.empty:
                    sections.append(f"### {icon}\n\n_No recommendations for this meal._")
                    continue
                lines = []
                for i, (_, row) in enumerate(sl.iterrows(), 1):
                    exp  = str(row.get("explanation", "")).strip()
                    c    = float(row.get("calories", 0) or 0)
                    p    = float(row.get("protein",  0) or 0)
                    base = (f"**{i}. {row.get('dish_name','—')}**  \n"
                            f"🔥 {c:.0f} kcal · 💪 {p:.1f}g protein")
                    if exp:
                        base += f"  \n_{exp}_"
                    lines.append(base)
                sections.append(f"### {icon}\n\n" + "\n\n".join(lines))
            recs_md = "\n\n---\n\n".join(sections)
        else:
            recs_md = "⚠️ No recommendations generated — ML model unavailable."

        # ── Meal plan markdown ────────────────────────────
        plan_md = ""
        for meal in MEAL_TYPES:
            md    = m_plan.get(meal, {})
            items = md.get("items", []) if isinstance(md, dict) else []
            plan_md += _meal_section_md(meal, items) + "\n"

        return uid, cluster, cal, plan_md, recs_md, ""

    except Exception as e:
        print(f"[SIGNUP ERROR] {e}")
        return None, 0, 0, "", "", f"❌ Signup error: {e}"

# =========================================================
# EXISTING USER PLAN GENERATOR
# =========================================================

def gen_plan_existing(user_id):
    try:
        uid   = int(user_id)
        users = _rcsv(USER_FILE)
        if users.empty or uid not in users["user_id"].values:
            return None, None, None, "❌ User not found in database."
        u = users[users["user_id"] == uid].iloc[0]

        plan, cands, no_food = get_top_n_per_meal(uid, top_n=TOP_N)
        if no_food:
            return None, None, None, "⚠️ No foods match your health requirements."
        return plan, cands, [], None
    except Exception as e:
        print(f"[GEN PLAN EXISTING] {e}")
        return None, None, None, f"❌ Error generating plan: {e}"

# =========================================================
# CSS
# =========================================================

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ══════════════════════════════════════════════
   NEW COLOUR TOKENS  (violet · amber · cream)
   #E8896A  — deep violet  (header, table-head, strong accents)
   #E8896A  — warm amber   (form-group containers, borders)
   #E8896A  — golden amber (buttons, highlights)
   #FFF5EE  — warm cream   (inputs, alt rows, subtle fills)
   #FFFAF5  — pale violet  (body / page background)
   #ffffff  — white        (page card backgrounds)
   #000000  — black        (ALL text on light backgrounds)
   ══════════════════════════════════════════════ */

:root {
    --body-background-fill:              #FFFAF5 !important;
    --body-text-color:                   #000000 !important;
    --block-background-fill:             #ffffff !important;
    --block-border-color:                transparent !important;
    --input-background-fill:             #FFF5EE !important;
    --input-border-color:                #E8896A !important;
    --input-text-color:                  #000000 !important;
    --button-primary-background-fill:    #E8896A !important;
    --button-primary-text-color:         #000000 !important;
    --button-secondary-background-fill:  #FFF5EE !important;
    --button-secondary-text-color:       #000000 !important;
    --checkbox-background-color:         #FFF5EE !important;
    --background-fill-secondary:         #FFF5EE !important;
    --panel-background-fill:             #FFF5EE !important;
    --slider-color:                      #E8896A !important;
    --dropdown-background-fill:          #FFF5EE !important;
    --radio-circle-color:                #E8896A !important;
    --color-accent:                      #E8896A !important;
}

/* ── Base ── */
body, .gradio-container {
    font-family: 'Inter', sans-serif !important;
    background: #FFFAF5 !important;
    padding-top: 0 !important; margin-top: 0 !important;
}
.gradio-container * { color: #000000 !important; }

/* ══════════════════════════════════════════════
   APP HEADER  — deep violet bar at top
   ══════════════════════════════════════════════ */
.app-header,
.app-header > .wrap,
.app-header > div,
.app-header .block {
    background: #E8896A !important; border: none !important; box-shadow: none !important;
}
.app-header {
    padding: 18px 36px !important; border-radius: 0 0 16px 16px !important;
    margin-bottom: 24px !important; border-bottom: 3px solid #E8896A !important;
    border-top: none !important; border-left: none !important; border-right: none !important;
}
.app-header * { color: #ffffff !important; background: transparent !important; }
.app-header h1 { font-size: 1.5rem !important; font-weight: 700 !important; margin: 0 !important; }
.app-header p  { opacity: .85 !important; font-size: .86rem !important; margin: 3px 0 0 !important; }

/* ══════════════════════════════════════════════
   PAGE CARD  — white rounded card
   ══════════════════════════════════════════════ */
.page-card {
    background: #ffffff !important; border-radius: 16px !important;
    padding: 28px 32px !important;
    box-shadow: 0 4px 24px rgba(91,33,182,.10) !important;
    margin-bottom: 20px !important;
    border: 2px solid #E8896A !important;
}

/* ══════════════════════════════════════════════
   SECTION TITLES & STEP LABELS
   ══════════════════════════════════════════════ */
.section-title {
    font-size: 1.15rem !important; font-weight: 700 !important;
    margin-bottom: 18px !important; padding-bottom: 10px !important;
    border-bottom: 3px solid #E8896A !important;
    color: #000000 !important;
}
.step-label {
    font-size: .75rem !important; letter-spacing: .6px !important;
    text-transform: uppercase !important; color: #000000 !important;
    font-weight: 600 !important;
}

/* ══════════════════════════════════════════════
   FORM-GROUP CONTAINERS  — warm amber boxes
   ══════════════════════════════════════════════ */
.gradio-container .form,
.gradio-container .gap,
.gradio-container .block.padded,
.gradio-container [data-testid="form"],
.gradio-container [data-testid="block"] > div > div > .block,
.gradio-container .wrap > .block > div > .block {
    background: #FFF5EE !important;
    border-radius: 12px !important;
    border: 1.5px solid #E8896A !important;
    padding: 14px !important;
}

/* ── Labels inside cream containers → black ── */
.gradio-container .form label,
.gradio-container .form .label-wrap span,
.gradio-container .gap label,
.gradio-container .gap .label-wrap span,
.gradio-container .block.padded label,
.gradio-container .block.padded .label-wrap span {
    color: #000000 !important;
}

/* ══════════════════════════════════════════════
   INPUTS — text, number, textarea
   ══════════════════════════════════════════════ */
input, select, textarea,
.gradio-container input,
.gradio-container select,
.gradio-container textarea {
    background: #FFF5EE !important; color: #000000 !important;
    border: 1.5px solid #E8896A !important;
    border-radius: 8px !important; font-size: .91rem !important;
}
input:focus, select:focus, textarea:focus {
    outline: 2px solid #E8896A !important;
}

/* ══════════════════════════════════════════════
   DROPDOWN — comprehensive fix for black box
   ══════════════════════════════════════════════ */

/* The outer wrapper — NO border (already inside the form group border) */
.gradio-container [data-testid="dropdown"],
.gradio-container [data-testid="dropdown"] > div,
.gradio-container [data-testid="dropdown"] > div > div {
    background: #FFF5EE !important;
    border: none !important;
    border-radius: 8px !important;
    color: #000000 !important;
}

/* Svelte-select containers — no extra border */
.gradio-container .svelte-select,
.gradio-container .svelte-select-container,
.gradio-container .svelte-select > div,
.gradio-container .wrap.svelte-a4jcbe,
.gradio-container .wrap.svelte-1hqkm3t,
.gradio-container .container.svelte-19l8nl7,
.gradio-container .container {
    background: #FFF5EE !important;
    border: 1.5px solid #E8896A !important;
    border-radius: 8px !important;
    color: #000000 !important;
}

/* The trigger button / selected-value display */
.gradio-container button[aria-haspopup],
.gradio-container button[aria-expanded],
.gradio-container .block button[aria-haspopup],
.gradio-container .wrap button,
.gradio-container [data-testid="dropdown"] button,
.gradio-container .selected-items,
.gradio-container .multiselect {
    background: #FFF5EE !important;
    color: #000000 !important;
    border: 1.5px solid #E8896A !important;
    border-radius: 8px !important;
    box-shadow: none !important;
}
.gradio-container button[aria-haspopup]:hover,
.gradio-container button[aria-expanded]:hover {
    background: #FFE8D9 !important;
}

/* Dropdown open state — listbox and option items */
ul[role="listbox"],
li[role="option"],
.svelte-select-list,
.dropdown-menu,
[data-testid="dropdown-option"],
.gradio-container [role="listbox"],
.gradio-container [role="option"] {
    background: #FFF5EE !important;
    color: #000000 !important;
    border-color: #E8896A !important;
}
li[role="option"]:hover,
[data-testid="dropdown-option"]:hover,
.gradio-container [role="option"]:hover {
    background: #FFE8D9 !important;
    color: #000000 !important;
}

/* Strip ALL extra borders from inner wrappers/blocks inside form groups */
.gradio-container .form .wrap,
.gradio-container .form .block,
.gradio-container .form > div,
.gradio-container .gap .wrap,
.gradio-container .gap .block,
.gradio-container .gap > div,
.gradio-container .block.padded .wrap,
.gradio-container .block.padded .block,
.gradio-container .block.padded > div {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

/* General .wrap — no border by default */
.gradio-container .wrap,
.gradio-container .wrap > div:not([class*="label"]) {
    background: transparent !important;
    border: none !important;
    color: #000000 !important;
}

/* Also strip borders from Gradio's generic block containers */
.gradio-container .block {
    border: none !important;
    box-shadow: none !important;
}
/* Re-apply border only to the outermost page-card */
.page-card {
    border: 2px solid #E8896A !important;
}

/* ══════════════════════════════════════════════
   BUTTONS
   ══════════════════════════════════════════════ */
/* Primary — golden amber */
.btn-primary button {
    background: #E8896A !important; color: #000000 !important;
    border: 2px solid #E8896A !important; border-radius: 9px !important;
    font-weight: 700 !important; font-size: .93rem !important;
    padding: 11px 24px !important; width: 100% !important;
    cursor: pointer !important; transition: background .15s, transform .1s !important;
}
.btn-primary button:hover { background: #E8896A !important; transform: translateY(-1px) !important; }

/* Secondary */
.btn-secondary button {
    background: #FFF5EE !important; color: #000000 !important;
    border: 2px solid #E8896A !important; border-radius: 9px !important;
    font-weight: 600 !important; font-size: .91rem !important;
    padding: 10px 22px !important; width: 100% !important; cursor: pointer !important;
}
.btn-secondary button:hover { background: #FFE8D9 !important; }

/* Back */
.btn-back button {
    background: #FFF5EE !important; color: #000000 !important;
    border: 1.5px solid #E8896A !important; border-radius: 8px !important;
    font-size: .84rem !important; padding: 8px 18px !important;
    width: auto !important; cursor: pointer !important;
}
.btn-back button:hover { background: #FFE8D9 !important; }

/* Danger/Logout */
.btn-danger button {
    background: #E8896A !important; color: #ffffff !important;
    border: 2px solid #E8896A !important; border-radius: 9px !important;
    font-weight: 600 !important; width: 100% !important; cursor: pointer !important;
}
.btn-danger button:hover { background: #E8896A !important; color: #000000 !important; }

/* Fallback catch-all for any unstyled Gradio button */
.gradio-container button:not(.toast-close):not([aria-label*="close"]):not([aria-label*="Close"]):not([aria-haspopup]):not([aria-expanded]) {
    background: #E8896A !important; color: #000000 !important;
    border: 1.5px solid #E8896A !important; border-radius: 9px !important; cursor: pointer !important;
    font-weight: 600 !important;
}
.gradio-container button:not(.toast-close):not([aria-label*="close"]):not([aria-label*="Close"]):not([aria-haspopup]):not([aria-expanded]):hover {
    background: #E8896A !important;
}

/* ── Nav grid ── */
.nav-grid .btn-primary button,
.nav-grid .btn-secondary button {
    padding: 15px !important; border-radius: 12px !important; font-size: .95rem !important;
}

/* ══════════════════════════════════════════════
   TABLE  — violet headers, cream alt rows
   ══════════════════════════════════════════════ */
.gradio-container table { border-collapse: collapse !important; width: 100% !important; }
.gradio-container table th {
    background: #E8896A !important; color: #ffffff !important;
    border: 1px solid #E8896A !important;
    font-weight: 700 !important; padding: 10px 14px !important; font-size: .83rem !important;
}
.gradio-container table td {
    padding: 9px 14px !important; border-bottom: 1px solid #E8896A !important;
    font-size: .87rem !important; background: #ffffff !important; color: #000000 !important;
}
.gradio-container table tr:nth-child(even) td { background: #FFF5EE !important; }

/* ══════════════════════════════════════════════
   WELCOME HERO
   ══════════════════════════════════════════════ */
.welcome-hero { text-align: center; padding: 40px 20px 32px; }
.welcome-hero h1 { font-size: 2rem !important; font-weight: 700 !important;
    color: #E8896A !important; margin-bottom: 12px !important; }
.welcome-hero p  { font-size: .97rem !important; max-width: 440px;
    margin: 0 auto 30px !important; line-height: 1.7 !important; color: #000000 !important; }

/* ══════════════════════════════════════════════
   STATUS, MEAL CARD, REC SECTION
   ══════════════════════════════════════════════ */
.status-msg { font-size: .88rem !important; min-height: 22px; }
.meal-card { border-left: 4px solid #E8896A; padding-left: 16px; margin-bottom: 24px; }
.rec-meal-section {
    background: #FFF5EE !important; border-radius: 12px !important;
    padding: 14px 18px !important; margin-bottom: 16px !important;
    border: 2px solid #E8896A !important;
}

/* ══════════════════════════════════════════════
   PLOTS / DATAFRAMES
   ══════════════════════════════════════════════ */
.gradio-container .plot-container,
.gradio-container .js-plotly-plot,
.gradio-container [data-testid="plot"] {
    background: #ffffff !important; border: 2px solid #E8896A !important; border-radius: 10px !important;
}
.gradio-container .dataframe-container,
.gradio-container [data-testid="dataframe"] {
    background: #ffffff !important; border: 2px solid #E8896A !important; border-radius: 10px !important;
}

/* ══════════════════════════════════════════════
   CHECKBOX GROUP
   ══════════════════════════════════════════════ */
.gradio-container .checkbox-group,
.gradio-container [data-testid="checkbox-group"] {
    background: #FFF5EE !important; border: 1.5px solid #E8896A !important;
    border-radius: 10px !important; padding: 10px !important;
}
.gradio-container .checkbox-group label,
.gradio-container [data-testid="checkbox-group"] label {
    background: #ffffff !important; color: #000000 !important;
    border: 1.5px solid #E8896A !important; border-radius: 6px !important;
    padding: 4px 10px !important; font-weight: 500 !important;
}
.gradio-container .checkbox-group .label-wrap span,
.gradio-container [data-testid="checkbox-group"] .label-wrap span {
    color: #000000 !important;
}
input[type="checkbox"] { accent-color: #E8896A !important; }

/* ══════════════════════════════════════════════
   SLIDERS & RADIO BUTTONS
   ══════════════════════════════════════════════ */
input[type="range"] { accent-color: #E8896A !important; }
.gradio-container input[type="range"]::-webkit-slider-runnable-track {
    background: #FFF5EE !important; border: 1px solid #E8896A !important;
}
.gradio-container input[type="range"]::-webkit-slider-thumb { background: #E8896A !important; }

.gradio-container .radio-group label {
    background: #FFF5EE !important; border: 1.5px solid #E8896A !important;
    border-radius: 6px !important; padding: 5px 14px !important;
    color: #000000 !important; font-weight: 500 !important;
}
.gradio-container .radio-group label[data-selected="true"] {
    background: #E8896A !important; color: #000000 !important;
    font-weight: 700 !important; border-color: #E8896A !important;
}
input[type="radio"] { accent-color: #E8896A !important; }

/* ══════════════════════════════════════════════
   ACCORDION / EDIT PROFILE
   ══════════════════════════════════════════════ */
.gradio-container .accordion,
.gradio-container details,
.gradio-container summary {
    background: #FFF5EE !important; color: #000000 !important;
    border: 1.5px solid #E8896A !important; border-radius: 10px !important;
}
.gradio-container details > div,
.gradio-container details[open] > div {
    background: #FFFAF5 !important; border: 1.5px solid #E8896A !important;
    border-top: none !important; padding: 16px !important; border-radius: 0 0 10px 10px !important;
}
.gradio-container summary { color: #000000 !important; padding: 10px 16px !important; }
.gradio-container summary * { color: #000000 !important; background: transparent !important; }

/* ══════════════════════════════════════════════
   NUMBER INPUT & MARKDOWN
   ══════════════════════════════════════════════ */
.gradio-container [data-testid="number"] input {
    background: #FFF5EE !important; border: 1.5px solid #E8896A !important;
    border-radius: 8px !important;
}
.gradio-container [data-testid="markdown"] { background: transparent !important; }

/* ══════════════════════════════════════════════
   SCROLLBARS
   ══════════════════════════════════════════════ */
::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: #FFFAF5; }
::-webkit-scrollbar-thumb { background: #E8896A; border-radius: 4px; }

footer { display: none !important; }
"""

# =========================================================
# ── GRADIO APP ────────────────────────────────────────────
# =========================================================

with gr.Blocks(
    title="AI Diet Recommendation System",
    css=CSS,
    theme=gr.themes.Base(
        primary_hue=gr.themes.colors.violet,
        neutral_hue=gr.themes.colors.orange,
    ),
) as app:

    # ── ALL session states declared at top ────────────────
    cur_uid     = gr.State(None)   # logged-in user_id (int)
    signup_data = gr.State({})     # dict built across 4 steps
    suc_uid_st  = gr.State("")     # uid string after signup completes
    plan_state  = gr.State({})     # {meal: [food_dicts]}
    cand_state  = gr.State({})     # {meal: [food_ids]}
    bl_state    = gr.State([])     # blacklisted food_ids (session)

    # ── App header ────────────────────────────────────────
    with gr.Row(elem_classes="app-header"):
        gr.HTML("""
            <h1>🥗 AI Diet Recommendation System</h1>
            <p>Personalised nutrition · Machine learning powered</p>
        """)

    # ══════════════════════════════════════════════════════
    # PAGE 0 — WELCOME
    # ══════════════════════════════════════════════════════
    with gr.Column(visible=True, elem_classes="page-card") as pg_welcome:
        gr.HTML("""<div class='welcome-hero'>
            <h1>Your Personal AI Nutritionist</h1>
            <p>Get a fully personalised daily meal plan built around your health
               profile, goals, and dietary preferences — powered by an
               ensemble ML engine.</p>
        </div>""")
        with gr.Row():
            with gr.Column(scale=1):
                btn_w_login  = gr.Button("🔑 Login",             elem_classes="btn-primary")
            with gr.Column(scale=1):
                btn_w_signup = gr.Button("✨ Create New Account", elem_classes="btn-secondary")

    # ══════════════════════════════════════════════════════
    # PAGE 1 — LOGIN
    # ══════════════════════════════════════════════════════
    with gr.Column(visible=False, elem_classes="page-card") as pg_login:
        gr.Markdown("## 🔑 Login", elem_classes="section-title")
        gr.Markdown("Enter the full name and User ID you registered with.")
        ln_name = gr.Textbox(label="Full Name",           placeholder="e.g. Arjun Menon")
        ln_uid  = gr.Number( label="User ID (e.g. 10001)", precision=0, value=None)
        ln_msg  = gr.Markdown(value="", elem_classes="status-msg")
        with gr.Row():
            with gr.Column(scale=1):
                btn_l_back   = gr.Button("← Back",  elem_classes="btn-back")
            with gr.Column(scale=3):
                btn_l_submit = gr.Button("Login →",  elem_classes="btn-primary")

    # ══════════════════════════════════════════════════════
    # PAGE 2 — SIGNUP STEP 1  Basic Info
    # ══════════════════════════════════════════════════════
    with gr.Column(visible=False, elem_classes="page-card") as pg_s1:
        gr.Markdown("## ✨ Create Account", elem_classes="section-title")
        gr.Markdown("**Step 1 of 4 — Basic Information**", elem_classes="step-label")
        with gr.Row():
            s1_name   = gr.Textbox(label="Full Name",    placeholder="Your full name")
            s1_age    = gr.Number( label="Age (years)",  precision=0, minimum=1, maximum=120, value=None)
        with gr.Row():
            s1_gender = gr.Dropdown(choices=["Male", "Female"], label="Gender",         value=None)
            s1_loc    = gr.Textbox(label="Location / City",     placeholder="e.g. Kochi, Kerala")
        with gr.Row():
            s1_phone  = gr.Textbox(label="Phone Number", placeholder="+91 XXXXX XXXXX")
            s1_gmail  = gr.Textbox(label="Email / Gmail",placeholder="you@gmail.com")
        s1_err = gr.Markdown(value="", elem_classes="status-msg")
        with gr.Row():
            with gr.Column(scale=1):
                btn_s1_back = gr.Button("← Back",  elem_classes="btn-back")
            with gr.Column(scale=3):
                btn_s1_next = gr.Button("Next →",   elem_classes="btn-primary")

    # ══════════════════════════════════════════════════════
    # PAGE 3 — SIGNUP STEP 2  Physical & Lifestyle
    # ══════════════════════════════════════════════════════
    with gr.Column(visible=False, elem_classes="page-card") as pg_s2:
        gr.Markdown("## ✨ Create Account", elem_classes="section-title")
        gr.Markdown("**Step 2 of 4 — Physical & Lifestyle**", elem_classes="step-label")
        with gr.Row():
            s2_bmi      = gr.Number(label="BMI",        minimum=10.0, maximum=60.0, value=22.0)
            s2_activity = gr.Dropdown(choices=["low", "medium", "high"],    label="Activity Level", value=None)
            s2_goal     = gr.Dropdown(choices=["maintain", "loss", "gain"], label="Weight Goal",    value=None)
        with gr.Row():
            s2_preg = gr.Dropdown(choices=["No", "Yes"], label="Pregnancy Status",
                                   value="No", interactive=False)
            gr.Markdown("*Pregnancy status is only enabled for female users.*")
        s2_err = gr.Markdown(value="", elem_classes="status-msg")
        with gr.Row():
            with gr.Column(scale=1):
                btn_s2_back = gr.Button("← Back",  elem_classes="btn-back")
            with gr.Column(scale=3):
                btn_s2_next = gr.Button("Next →",   elem_classes="btn-primary")

    # ══════════════════════════════════════════════════════
    # PAGE 4 — SIGNUP STEP 3  Health Parameters
    # ══════════════════════════════════════════════════════
    with gr.Column(visible=False, elem_classes="page-card") as pg_s3:
        gr.Markdown("## ✨ Create Account", elem_classes="section-title")
        gr.Markdown("**Step 3 of 4 — Health Parameters**", elem_classes="step-label")
        gr.Markdown("*Enter your latest blood test or clinical values.*")
        with gr.Row():
            s3_glucose  = gr.Number(label="Glucose (mg/dL)",     minimum=0, value=90.0)
            s3_hba1c    = gr.Number(label="HbA1c (%)",           minimum=0, value=5.5)
            s3_chol     = gr.Number(label="Cholesterol (mg/dL)",  minimum=0, value=180.0)
        with gr.Row():
            s3_diabetes = gr.Dropdown(choices=["No", "Yes"], label="Diagnosed Diabetes",     value=None)
            s3_hyp      = gr.Dropdown(choices=["No", "Yes"], label="Diagnosed Hypertension", value=None)
        s3_err = gr.Markdown(value="", elem_classes="status-msg")
        with gr.Row():
            with gr.Column(scale=1):
                btn_s3_back = gr.Button("← Back",  elem_classes="btn-back")
            with gr.Column(scale=3):
                btn_s3_next = gr.Button("Next →",   elem_classes="btn-primary")

    # ══════════════════════════════════════════════════════
    # PAGE 5 — SIGNUP STEP 4  Diet & Allergies
    # ══════════════════════════════════════════════════════
    with gr.Column(visible=False, elem_classes="page-card") as pg_s4:
        gr.Markdown("## ✨ Create Account", elem_classes="section-title")
        gr.Markdown("**Step 4 of 4 — Diet & Allergies**", elem_classes="step-label")
        with gr.Row():
            s4_veg   = gr.Dropdown(choices=["No", "Yes"], label="Vegetarian", value=None)
            s4_vegan = gr.Dropdown(choices=["No", "Yes"], label="Vegan",      value=None)
        gr.Markdown("**Food Allergies**")
        with gr.Row():
            s4_nut    = gr.Dropdown(choices=["No", "Yes"], label="🥜 Nut Allergy",     value="No")
            s4_dairy  = gr.Dropdown(choices=["No", "Yes"], label="🥛 Dairy Allergy",   value="No")
            s4_gluten = gr.Dropdown(choices=["No", "Yes"], label="🌾 Gluten Allergy",  value="No")
            s4_seafood= gr.Dropdown(choices=["No", "Yes"], label="🦐 Seafood Allergy", value="No")
        s4_err = gr.Markdown(value="", elem_classes="status-msg")
        with gr.Row():
            with gr.Column(scale=1):
                btn_s4_back   = gr.Button("← Back",                           elem_classes="btn-back")
            with gr.Column(scale=3):
                btn_s4_submit = gr.Button("✅ Create Account & Generate Plan", elem_classes="btn-primary")

    # ══════════════════════════════════════════════════════
    # PAGE 6 — SIGNUP SUCCESS
    # ══════════════════════════════════════════════════════
    with gr.Column(visible=False, elem_classes="page-card") as pg_success:
        gr.Markdown("## 🎉 Account Created!", elem_classes="section-title")
        suc_uid_md  = gr.Markdown(value="")
        gr.Markdown("---")
        suc_cal_md  = gr.Markdown(value="")
        suc_cl_md   = gr.Markdown(value="")
        gr.Markdown("### 🍽️ Foods similar users in your health cluster eat")
        suc_recs_md = gr.Markdown(value="")
        gr.Markdown("---")
        gr.Markdown("*💡 Save your User ID above — you will need it every time you log in.*")
        btn_suc_go  = gr.Button("Go to My Dashboard →", elem_classes="btn-primary")
        # Hidden — keeps wiring intact but not shown to user
        with gr.Column(visible=False):
            suc_plan_md = gr.Markdown(value="")

    # ══════════════════════════════════════════════════════
    # PAGE 7 — DASHBOARD
    # ══════════════════════════════════════════════════════
    with gr.Column(visible=False, elem_classes="page-card") as pg_dash:
        gr.Markdown("## 📊 My Dashboard", elem_classes="section-title")
        dash_summary    = gr.Markdown(value="")
        dash_saved_plan = gr.Markdown(value="")
        gr.Markdown("---")
        gr.Markdown("### 🏆 Community Top Picks")
        gr.Markdown("*Top 3 most recommended foods per meal type across all users.*")
        dash_community  = gr.Markdown(value="", elem_classes="rec-meal-section")
        gr.Markdown("---")
        gr.Markdown("### What would you like to do?")
        with gr.Row(elem_classes="nav-grid"):
            btn_d_plan    = gr.Button("🍽️ Generate Meal Plan",  elem_classes="btn-primary")
            btn_d_explore = gr.Button("🔍 Food Explorer",        elem_classes="btn-secondary")
            btn_d_prog    = gr.Button("📈 BMI Progress Tracker", elem_classes="btn-secondary")
        gr.Markdown("---")
        gr.Markdown("### ✏️ Edit Profile")
        with gr.Accordion("Edit my profile", open=False):
            with gr.Row():
                edit_name     = gr.Textbox(label="Full Name")
                edit_location = gr.Textbox(label="Location")
            with gr.Row():
                edit_phone    = gr.Textbox(label="Phone")
                edit_gmail    = gr.Textbox(label="Email")
            with gr.Row():
                edit_activity = gr.Dropdown(choices=["low", "medium", "high"],    label="Activity Level")
                edit_goal     = gr.Dropdown(choices=["maintain", "loss", "gain"], label="Weight Goal")
                edit_bmi      = gr.Number(label="Update BMI", precision=1, minimum=10.0, maximum=60.0, value=22.0)
            btn_d_save_edit = gr.Button("Save Changes", elem_classes="btn-primary")
            edit_status     = gr.Markdown(value="", elem_classes="status-msg")
        gr.Markdown("---")
        btn_d_logout = gr.Button("🚪 Logout", elem_classes="btn-danger")

    # ══════════════════════════════════════════════════════
    # PAGE 8 — MEAL PLAN
    # ══════════════════════════════════════════════════════
    with gr.Column(visible=False, elem_classes="page-card") as pg_meal:
        gr.Markdown("## 🍽️ Meal Plan", elem_classes="section-title")
        btn_mp_back = gr.Button("← Back to Dashboard", elem_classes="btn-back")
        gr.Markdown(
            "*Click **Generate New Plan** to start. "
            "Select foods you want replaced, then click **Try New Plan**.*"
        )
        with gr.Row():
            with gr.Column(scale=1):
                btn_mp_gen  = gr.Button("🔄 Generate New Plan",    elem_classes="btn-primary")
            with gr.Column(scale=1):
                btn_mp_try  = gr.Button("🔀 Try New Plan",         elem_classes="btn-secondary")
            with gr.Column(scale=1):
                btn_mp_save = gr.Button("💾 Save Plan to Profile",  elem_classes="btn-secondary")
        mp_status = gr.Markdown(value="", elem_classes="status-msg")

        with gr.Row():
            with gr.Column(scale=3):
                mp_b_md = gr.Markdown("### 🌅 Breakfast\n*Press Generate New Plan to load.*")
            with gr.Column(scale=1):
                mp_b_cb = gr.CheckboxGroup(choices=[], label="Select to replace",
                                            elem_classes="meal-checkbox", interactive=True)
        with gr.Row():
            with gr.Column(scale=3):
                mp_l_md = gr.Markdown("### ☀️ Lunch\n*Press Generate New Plan to load.*")
            with gr.Column(scale=1):
                mp_l_cb = gr.CheckboxGroup(choices=[], label="Select to replace",
                                            elem_classes="meal-checkbox", interactive=True)
        with gr.Row():
            with gr.Column(scale=3):
                mp_d_md = gr.Markdown("### 🌙 Dinner\n*Press Generate New Plan to load.*")
            with gr.Column(scale=1):
                mp_d_cb = gr.CheckboxGroup(choices=[], label="Select to replace",
                                            elem_classes="meal-checkbox", interactive=True)
        with gr.Row():
            with gr.Column(scale=3):
                mp_s_md = gr.Markdown("### 🍎 Snack\n*Press Generate New Plan to load.*")
            with gr.Column(scale=1):
                mp_s_cb = gr.CheckboxGroup(choices=[], label="Select to replace",
                                            elem_classes="meal-checkbox", interactive=True)

    # ══════════════════════════════════════════════════════
    # PAGE 9 — FOOD EXPLORER
    # ══════════════════════════════════════════════════════
    with gr.Column(visible=False, elem_classes="page-card") as pg_food:
        gr.Markdown("## 🔍 Food Explorer", elem_classes="section-title")
        btn_fe_back = gr.Button("← Back to Dashboard", elem_classes="btn-back")
        gr.Markdown("Search by name or apply filters. The table shows top foods by protein by default.")
        with gr.Row():
            fe_query    = gr.Textbox(label="Search food name",
                                     placeholder="e.g. chicken, rice, salad", scale=3)
            btn_fe_srch = gr.Button("Search 🔍", elem_classes="btn-primary", scale=1)
        with gr.Row():
            fe_meal_f   = gr.Dropdown(
                choices=["All", "breakfast", "lunch", "dinner", "snack"],
                label="Meal Type", value="All")
            fe_diet_f   = gr.Dropdown(
                choices=["All", "Vegan Only", "Vegetarian Only"],
                label="Diet Filter", value="All")
            fe_cal_max  = gr.Slider(minimum=50,  maximum=1000, value=1000, step=10,  label="Max Calories")
            fe_prot_min = gr.Slider(minimum=0,   maximum=60,   value=0,    step=1,   label="Min Protein (g)")
        fe_status = gr.Markdown(value="", elem_classes="status-msg")
        fe_table  = gr.Dataframe(
            headers=DISP_COLS,
            interactive=False, wrap=True,
        )

    # ══════════════════════════════════════════════════════
    # PAGE 10 — BMI PROGRESS TRACKER
    # ══════════════════════════════════════════════════════
    with gr.Column(visible=False, elem_classes="page-card") as pg_prog:
        gr.Markdown("## 📈 BMI Progress Tracker", elem_classes="section-title")
        btn_pr_back = gr.Button("← Back to Dashboard", elem_classes="btn-back")
        gr.Markdown("*Only the last BMI entry per day is used. The graph fills forward for new users.*")
        with gr.Row():
            pr_view    = gr.Radio(
                choices=["Day", "Month", "Year", "All Time"],
                value="Day", label="View Period", interactive=True)
            btn_pr_load = gr.Button("Load Chart 📊", elem_classes="btn-primary")
        pr_chart = gr.Plot(label="BMI Over Time")

    # ══════════════════════════════════════════════════════
    # PAGE REGISTRY — must come AFTER all page definitions
    # ══════════════════════════════════════════════════════
    ALL_PAGES = [
        pg_welcome, pg_login,
        pg_s1, pg_s2, pg_s3, pg_s4,
        pg_success, pg_dash,
        pg_meal, pg_food, pg_prog,
    ]
    _PAGE_NAMES = [
        "welcome", "login",
        "s1", "s2", "s3", "s4",
        "success", "dash",
        "meal", "food", "prog",
    ]
    IDX = {n: i for i, n in enumerate(_PAGE_NAMES)}
    N   = len(ALL_PAGES)   # = 11

    def show_only(name: str):
        """Return explicit gr.update(visible=True/False) for every page."""
        tgt = IDX[name]
        return [gr.update(visible=(i == tgt)) for i in range(N)]

    # ── Gender → pregnancy enablement ────────────────────
    def _handle_gender_preg(g):
        if str(g) == "Male":
            return gr.update(value="No", interactive=False)
        return gr.update(value=None, interactive=True)

    # =========================================================
    # NAVIGATION WIRING  (simple, no-data transitions)
    # =========================================================

    btn_w_login.click( lambda: show_only("login"),   outputs=ALL_PAGES)
    btn_w_signup.click(lambda: show_only("s1"),      outputs=ALL_PAGES)

    btn_l_back.click(  lambda: show_only("welcome") + [""],  outputs=ALL_PAGES + [ln_msg])
    btn_s1_back.click( lambda: show_only("welcome"),          outputs=ALL_PAGES)
    btn_s2_back.click( lambda: show_only("s1"),               outputs=ALL_PAGES)
    btn_s3_back.click( lambda: show_only("s2"),               outputs=ALL_PAGES)
    btn_s4_back.click( lambda: show_only("s3"),               outputs=ALL_PAGES)

    btn_mp_back.click(lambda: show_only("dash"), outputs=ALL_PAGES)
    btn_fe_back.click(lambda: show_only("dash"), outputs=ALL_PAGES)
    btn_pr_back.click(lambda: show_only("dash"), outputs=ALL_PAGES)

    btn_d_plan.click( lambda: show_only("meal"), outputs=ALL_PAGES)
    btn_d_prog.click( lambda: show_only("prog"), outputs=ALL_PAGES)

    btn_d_logout.click(
        lambda: show_only("welcome") + [None],
        outputs=ALL_PAGES + [cur_uid],
    )

    # Food Explorer opens with preloaded table
    def _open_food_explorer():
        data   = _top_foods_display()
        status = "✅ Showing top foods by protein" if not data.empty else "⚠️ No food data loaded."
        return show_only("food") + [data, status]

    btn_d_explore.click(
        _open_food_explorer,
        outputs=ALL_PAGES + [fe_table, fe_status],
    )

    # =========================================================
    # ACTION: LOGIN
    # =========================================================
    # Outputs: ALL_PAGES(11) + [ln_msg, cur_uid,
    #          dash_summary, dash_saved_plan, dash_community] = 16

    def do_login(name, uid_raw):
        uid, msg = login_user(name, uid_raw)
        if uid is None:
            # Stay on login page — don't change any page visibility
            return [gr.update()] * N + [msg, None, "", "", ""]
        # Navigate to dashboard
        return (show_only("dash") +
                [msg, uid,
                 load_dashboard(uid),
                 load_saved_plan_md(uid),
                 load_community_top_picks()])

    btn_l_submit.click(
        do_login,
        inputs=[ln_name, ln_uid],
        outputs=ALL_PAGES + [ln_msg, cur_uid, dash_summary, dash_saved_plan, dash_community],
    )

    # =========================================================
    # GENDER → PREGNANCY WIRE
    # =========================================================
    s1_gender.change(_handle_gender_preg, inputs=[s1_gender], outputs=[s2_preg])

    # =========================================================
    # ACTION: SIGNUP STEP 1 → 2
    # =========================================================
    # Outputs: ALL_PAGES(11) + [s1_err, signup_data] = 13

    def do_s1(name, age, gender, loc, phone, gmail, sd):
        errs = []
        if not str(name or "").strip():
            errs.append("Full name")
        try:
            if age is None or float(age) <= 0:
                errs.append("Age (must be > 0)")
        except (TypeError, ValueError):
            errs.append("Age (must be a number)")
        if not gender:
            errs.append("Gender")

        if errs:
            return ([gr.update()] * N +
                    [f"⚠️ Required: {', '.join(errs)}", sd])

        new_sd = {
            **sd,
            "name":     str(name).strip(),
            "age":      int(float(age)),
            "gender":   gender,
            "location": str(loc or "").strip(),
            "phone":    str(phone or "").strip(),
            "gmail":    str(gmail or "").strip(),
        }
        return show_only("s2") + ["", new_sd]

    btn_s1_next.click(
        do_s1,
        inputs=[s1_name, s1_age, s1_gender, s1_loc, s1_phone, s1_gmail, signup_data],
        outputs=ALL_PAGES + [s1_err, signup_data],
    )

    # =========================================================
    # ACTION: SIGNUP STEP 2 → 3
    # =========================================================
    # Outputs: ALL_PAGES(11) + [s2_err, signup_data] = 13

    def do_s2(bmi, activity, goal, preg, sd):
        errs = []
        try:
            if bmi is None or float(bmi) <= 0:
                errs.append("BMI (must be > 0)")
        except (TypeError, ValueError):
            errs.append("BMI (must be a number)")
        if not activity:
            errs.append("Activity Level")
        if not goal:
            errs.append("Weight Goal")

        if errs:
            return ([gr.update()] * N +
                    [f"⚠️ Required: {', '.join(errs)}", sd])

        new_sd = {
            **sd,
            "bmi":      float(bmi),
            "activity": activity,
            "goal":     goal,
            "preg":     preg or "No",
        }
        return show_only("s3") + ["", new_sd]

    btn_s2_next.click(
        do_s2,
        inputs=[s2_bmi, s2_activity, s2_goal, s2_preg, signup_data],
        outputs=ALL_PAGES + [s2_err, signup_data],
    )

    # =========================================================
    # ACTION: SIGNUP STEP 3 → 4
    # =========================================================
    # Outputs: ALL_PAGES(11) + [s3_err, signup_data] = 13

    def do_s3(glucose, hba1c, chol, diabetes, hyp, sd):
        errs = []
        for label, val in [("Glucose", glucose), ("HbA1c", hba1c), ("Cholesterol", chol)]:
            try:
                if val is None or float(val) <= 0:
                    errs.append(f"{label} (must be > 0)")
            except (TypeError, ValueError):
                errs.append(f"{label} (must be a number)")
        if not diabetes:
            errs.append("Diabetes status")
        if not hyp:
            errs.append("Hypertension status")

        if errs:
            return ([gr.update()] * N +
                    [f"⚠️ Required: {', '.join(errs)}", sd])

        new_sd = {
            **sd,
            "glucose":  float(glucose),
            "hba1c":    float(hba1c),
            "chol":     float(chol),
            "diabetes": diabetes,
            "hyp":      hyp,
        }
        return show_only("s4") + ["", new_sd]

    btn_s3_next.click(
        do_s3,
        inputs=[s3_glucose, s3_hba1c, s3_chol, s3_diabetes, s3_hyp, signup_data],
        outputs=ALL_PAGES + [s3_err, signup_data],
    )

    # =========================================================
    # ACTION: SIGNUP STEP 4 — FINAL SUBMIT
    # =========================================================
    # Outputs: ALL_PAGES(11) + [s4_err, signup_data,
    #   suc_uid_md, suc_cal_md, suc_cl_md,
    #   suc_recs_md, suc_plan_md, suc_uid_st] = 19

    def do_s4(veg, vegan, nut, dairy, gluten, seafood, sd):
        errs = []
        if not veg:
            errs.append("Vegetarian preference")
        if not vegan:
            errs.append("Vegan preference")

        if errs:
            return ([gr.update()] * N +
                    [f"⚠️ Required: {', '.join(errs)}", sd,
                     "", "", "", "", "", ""])

        new_sd = {
            **sd,
            "veg": veg, "vegan": vegan, "nut": nut,
            "dairy": dairy, "gluten": gluten, "seafood": seafood,
        }
        uid, cluster, cal, plan_md, recs_md, err = run_full_signup(new_sd)

        if err or uid is None:
            return ([gr.update()] * N +
                    [err or "❌ Signup failed. Please try again.", new_sd,
                     "", "", "", "", "", ""])

        uid_md = (f"## ✅ Account Created!\n\n"
                  f"**Your User ID: `{uid}`**\n\n"
                  f"⚠️ *Please save this ID — you will need it every time you log in.*")
        cal_md = f"**🎯 Daily Calorie Target:** {cal:.0f} kcal/day"
        cl_md  = f"**🧬 Health Cluster:** {cluster}"

        return (show_only("success") +
                ["", new_sd,
                 uid_md, cal_md, cl_md,
                 recs_md, plan_md, str(uid)])

    btn_s4_submit.click(
        do_s4,
        inputs=[s4_veg, s4_vegan, s4_nut, s4_dairy, s4_gluten, s4_seafood, signup_data],
        outputs=ALL_PAGES + [s4_err, signup_data,
                             suc_uid_md, suc_cal_md, suc_cl_md,
                             suc_recs_md, suc_plan_md, suc_uid_st],
    )

    # =========================================================
    # SUCCESS → DASHBOARD
    # =========================================================
    # Outputs: ALL_PAGES(11) + [cur_uid, dash_summary,
    #          dash_saved_plan, dash_community] = 15

    def go_dash_from_success(uid_st):
        try:
            uid_str = str(uid_st or "").strip()
            if not uid_str or uid_str == "None":
                return show_only("welcome") + [None, "", "", ""]
            uid = int(uid_str)
        except (ValueError, TypeError):
            return show_only("welcome") + [None, "", "", ""]
        return (show_only("dash") +
                [uid,
                 load_dashboard(uid),
                 load_saved_plan_md(uid),
                 load_community_top_picks()])

    btn_suc_go.click(
        go_dash_from_success,
        inputs=[suc_uid_st],
        outputs=ALL_PAGES + [cur_uid, dash_summary, dash_saved_plan, dash_community],
    )

    # =========================================================
    # EDIT PROFILE
    # =========================================================

    def do_save_edit(uid, name, loc, phone, gmail, activity, goal, bmi):
        if uid is None:
            return "⚠️ Not logged in."
        try:
            return save_profile_edits(uid, name, loc, phone, gmail, activity, goal, bmi)
        except Exception as e:
            return f"❌ Error: {e}"

    btn_d_save_edit.click(
        do_save_edit,
        inputs=[cur_uid, edit_name, edit_location, edit_phone,
                edit_gmail, edit_activity, edit_goal, edit_bmi],
        outputs=[edit_status],
    )

    # =========================================================
    # GENERATE MEAL PLAN
    # =========================================================

    def do_gen_plan(uid):
        empty_mds = [
            gr.update(value="### 🌅 Breakfast\n*No plan generated yet.*"),
            gr.update(value="### ☀️ Lunch\n*No plan generated yet.*"),
            gr.update(value="### 🌙 Dinner\n*No plan generated yet.*"),
            gr.update(value="### 🍎 Snack\n*No plan generated yet.*"),
        ]
        empty_cbs = [
            gr.update(choices=[], value=[]),
            gr.update(choices=[], value=[]),
            gr.update(choices=[], value=[]),
            gr.update(choices=[], value=[]),
        ]
        if uid is None:
            return (empty_mds + empty_cbs +
                    [{}, {}, [], "⚠️ Please log in first."])

        plan, cands, bl, err = gen_plan_existing(uid)
        if err or plan is None:
            return (empty_mds + empty_cbs +
                    [{}, {}, [], err or "⚠️ Could not generate plan."])

        mds = [
            gr.update(value=_meal_section_md("breakfast", plan.get("breakfast", []))),
            gr.update(value=_meal_section_md("lunch",     plan.get("lunch",     []))),
            gr.update(value=_meal_section_md("dinner",    plan.get("dinner",    []))),
            gr.update(value=_meal_section_md("snack",     plan.get("snack",     []))),
        ]
        cbs = [
            gr.update(choices=_cb_labels(plan.get("breakfast", [])), value=[]),
            gr.update(choices=_cb_labels(plan.get("lunch",     [])), value=[]),
            gr.update(choices=_cb_labels(plan.get("dinner",    [])), value=[]),
            gr.update(choices=_cb_labels(plan.get("snack",     [])), value=[]),
        ]
        return (mds + cbs +
                [plan, cands, bl or [],
                 "✅ Plan generated! Select foods to replace, then click *Try New Plan*."])

    btn_mp_gen.click(
        do_gen_plan,
        inputs=[cur_uid],
        outputs=[mp_b_md, mp_l_md, mp_d_md, mp_s_md,
                 mp_b_cb, mp_l_cb, mp_d_cb, mp_s_cb,
                 plan_state, cand_state, bl_state, mp_status],
    )

    # =========================================================
    # TRY NEW PLAN
    # =========================================================

    def do_try_new(plan, cands, bl, sel_b, sel_l, sel_d, sel_s):
        if not plan:
            return ([gr.update()] * 4 + [gr.update()] * 4 +
                    [plan, cands, bl, "⚠️ Generate a plan first."])

        new_plan, new_cands, new_bl, warn = apply_try_new(
            plan, cands, bl, sel_b, sel_l, sel_d, sel_s)

        mds = [
            gr.update(value=_meal_section_md("breakfast", new_plan.get("breakfast", []))),
            gr.update(value=_meal_section_md("lunch",     new_plan.get("lunch",     []))),
            gr.update(value=_meal_section_md("dinner",    new_plan.get("dinner",    []))),
            gr.update(value=_meal_section_md("snack",     new_plan.get("snack",     []))),
        ]
        cbs = [
            gr.update(choices=_cb_labels(new_plan.get("breakfast", [])), value=[]),
            gr.update(choices=_cb_labels(new_plan.get("lunch",     [])), value=[]),
            gr.update(choices=_cb_labels(new_plan.get("dinner",    [])), value=[]),
            gr.update(choices=_cb_labels(new_plan.get("snack",     [])), value=[]),
        ]
        return (mds + cbs +
                [new_plan, new_cands, new_bl,
                 warn or "✅ Plan updated!"])

    btn_mp_try.click(
        do_try_new,
        inputs=[plan_state, cand_state, bl_state,
                mp_b_cb, mp_l_cb, mp_d_cb, mp_s_cb],
        outputs=[mp_b_md, mp_l_md, mp_d_md, mp_s_md,
                 mp_b_cb, mp_l_cb, mp_d_cb, mp_s_cb,
                 plan_state, cand_state, bl_state, mp_status],
    )

    # =========================================================
    # SAVE PLAN
    # =========================================================

    def do_save_plan(uid, plan):
        if uid is None:
            return "⚠️ Not logged in."
        if not plan:
            return "⚠️ Generate a plan first."
        try:
            saved = _rjson(SAVED_PLAN_FILE, {})
            saved[str(int(uid))] = {
                "plan":     plan_to_md(plan),
                "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
            _wjson(SAVED_PLAN_FILE, saved)
            return "✅ Plan saved to your profile!"
        except Exception as e:
            return f"❌ Save error: {e}"

    btn_mp_save.click(
        do_save_plan,
        inputs=[cur_uid, plan_state],
        outputs=[mp_status],
    )

    # =========================================================
    # FOOD SEARCH
    # =========================================================

    def do_food_search(query, meal_f, diet_f, cal_max, prot_min):
        return search_food(query, meal_f, diet_f, cal_max, prot_min)

    btn_fe_srch.click(
        do_food_search,
        inputs=[fe_query, fe_meal_f, fe_diet_f, fe_cal_max, fe_prot_min],
        outputs=[fe_table, fe_status],
    )
    fe_query.submit(
        do_food_search,
        inputs=[fe_query, fe_meal_f, fe_diet_f, fe_cal_max, fe_prot_min],
        outputs=[fe_table, fe_status],
    )
    for _filter_inp in [fe_meal_f, fe_diet_f, fe_cal_max, fe_prot_min]:
        _filter_inp.change(
            do_food_search,
            inputs=[fe_query, fe_meal_f, fe_diet_f, fe_cal_max, fe_prot_min],
            outputs=[fe_table, fe_status],
        )

    # =========================================================
    # BMI CHART
    # =========================================================

    def do_load_chart(uid, view):
        if uid is None:
            return _empty_fig("Please log in first.")
        try:
            return build_bmi_chart(int(uid), view)
        except Exception as e:
            return _empty_fig(f"Error: {e}")

    btn_pr_load.click(
        do_load_chart,
        inputs=[cur_uid, pr_view],
        outputs=[pr_chart],
    )
    pr_view.change(
        do_load_chart,
        inputs=[cur_uid, pr_view],
        outputs=[pr_chart],
    )

# =========================================================
# LAUNCH
# =========================================================

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)