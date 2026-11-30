"""CAPTCHA Strength Auditor and Bot Detector - Streamlit app.

Run from the project root:   python -m streamlit run app/streamlit_app.py
Defensive use only: the app attacks only CAPTCHAs it generates itself or ones you upload.
"""
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src import app_core as core
from src import auth_db as db
from src import config as C
from src import radar
from src.generator import make_captcha

st.set_page_config(page_title="CAPTCHA Auditor", page_icon="🛡️", layout="wide")
db.init_db()


# ============================================================ authentication
def auth_screen():
    st.title("🛡️ CAPTCHA Strength Auditor & Bot Detector")
    st.caption("A defensive decision-support tool for website owners. "
               "Only CAPTCHAs generated here or uploaded by you are ever attacked.")
    t_login, t_reg = st.tabs(["Log in", "Register"])
    with t_login:
        with st.form("login_form"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", type="primary"):
                uid = db.verify_user(u, p)
                if uid is None:
                    st.error("Invalid username or password.")
                else:
                    st.session_state.update(user_id=uid, username=u.strip())
                    st.rerun()
    with t_reg:
        with st.form("register_form"):
            u = st.text_input("Choose a username")
            p1 = st.text_input("Choose a password (min 8 characters)", type="password")
            p2 = st.text_input("Repeat password", type="password")
            if st.form_submit_button("Create account"):
                if p1 != p2:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = db.create_user(u, p1)
                    (st.success if ok else st.error)(msg)


# ============================================================ CAPTCHA auditor
def show_grid(grays, texts, preds, n=8):
    cols = st.columns(4)
    for i in range(min(n, len(grays))):
        cap = (f"true: {texts[i]} | " if texts else "") + " | ".join(
            f"{k}: {v[i]}" for k, v in preds.items())
        cols[i % 4].image(grays[i], caption=cap, width="stretch")


def render_audit(v):
    res = v["res"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Strength score", f"{v['strength']:.1f} / 100",
              help="100 x (1 - full-string accuracy of the best of three solvers)")
    c2.metric("Best solver", res["best_solver"])
    c3.metric("Full-CAPTCHA solve rate", f"{res['string_acc']:.1%}")
    c4.metric("Per-character accuracy", f"{res['char_acc']:.1%}")
    st.caption(f"Measured on {len(res['descriptors'])} CAPTCHAs; 95% interval for the strength score: "
               f"{v['ci_low']:.1f} to {v['ci_high']:.1f}. The best of three solvers is picked on the same "
               "sample, which slightly favours the attacker.")
    st.dataframe(res["table"].round(3), hide_index=True, width="stretch")
    bench = core.benchmark()
    if v.get("level") and bench is not None and (bench.level == v["level"]).any():
        b = bench[bench.level == v["level"]].iloc[0]
        st.caption(f"Reference: Level {v['level']} scored {b.strength:.1f} on this project's held-out test set.")
    if v["source"] == "uploaded":
        st.warning("The solvers were trained on this project's own generated CAPTCHAs. On the Kaggle CAPTCHA "
                   "set they solved almost nothing until retrained (0% vs about 26% after retraining), so a "
                   "high strength for an uploaded design may reflect a style mismatch and not true strength. "
                   "Treat uploaded-image scores as optimistic for the defender.")
    show_grid(v["grays"], v.get("texts"), res["predictions"])
    st.subheader("Recommendations")
    show_recs(core.recommend(v["strength"], factors=v.get("factors"),
                             descriptors=v.get("desc_df")))


def audit_generated():
    level = st.selectbox("Difficulty level", sorted(C.DIFFICULTY), index=2,
                         format_func=lambda l: f"Level {l}")
    st.dataframe(pd.DataFrame([C.DIFFICULTY[level]]), hide_index=True)
    n = st.slider("Number of CAPTCHAs to attack", 20, 300, 100, step=20)
    seed = st.number_input("Random seed", 0, 1_000_000, 42)
    if st.button("Run audit", type="primary"):
        with st.spinner("Generating CAPTCHAs and running the three solvers..."):
            rng = random.Random(int(seed))
            samples = [make_captcha(level, rng=rng) for _ in range(n)]
            texts = [t for t, _ in samples]
            grays = [np.asarray(im) for _, im in samples]
            res = core.audit_images(grays, [len(t) for t in texts], texts)
        view = dict(res=res, texts=texts, grays=grays, source="generated", measured=True, level=level,
                    strength=res["strength"], ci_low=res["ci_low"], ci_high=res["ci_high"],
                    factors=C.DIFFICULTY[level])
        st.session_state["audit_view"] = view
        db.save_audit(st.session_state.user_id, "generated", level, n, res["string_acc"], res["char_acc"],
                      res["strength"], res["ci_low"], res["ci_high"], res["best_solver"], True,
                      dict(factors=C.DIFFICULTY[level], seed=int(seed)))


def audit_uploaded():
    st.write("Upload CAPTCHA images **named with their correct text**, e.g. `7GCPH.png` or `12_7gcph.jpeg`. "
             "The answer is needed to measure how often the solvers succeed; without it no honest strength "
             "score can be computed.")
    files = st.file_uploader("CAPTCHA images (PNG/JPG, up to 200)", type=["png", "jpg", "jpeg"],
                             accept_multiple_files=True)
    if st.button("Run audit", type="primary", disabled=not files):
        grays, texts, skipped = [], [], 0
        for f in files[:200]:
            t = core.parse_label(f.name)
            if not t:
                skipped += 1
                continue
            grays.append(core.to_gray(Image.open(f))[0])
            texts.append(t)
        if skipped:
            st.warning(f"{skipped} file(s) skipped: no text answer could be read from the file name.")
        if not grays:
            st.error("No usable images.")
            return
        with st.spinner("Running the three solvers..."):
            res = core.audit_images(grays, [len(t) for t in texts], texts)
        desc = res["descriptors"]
        means = desc[["natural_segmentation", "overlap_ratio", "noise_pixel_ratio"]].astype(float).mean().to_dict()
        st.session_state["audit_view"] = dict(
            res=res, texts=texts, grays=grays, source="uploaded", measured=True, level=None,
            strength=res["strength"], ci_low=res["ci_low"], ci_high=res["ci_high"], desc_df=desc)
        db.save_audit(st.session_state.user_id, "uploaded", None, len(grays), res["string_acc"],
                      res["char_acc"], res["strength"], res["ci_low"], res["ci_high"],
                      res["best_solver"], True, dict(descriptors=means))


def page_auditor():
    st.header("CAPTCHA Auditor")
    st.write("Measure how easily classical machine-learning solvers (SVM, k-NN, Random Forest) break a "
             "CAPTCHA design. Solvers are told the CAPTCHA length, a deliberately conservative assumption.")
    mode = st.radio("Source", ["Generate samples", "Upload images"], horizontal=True)
    (audit_generated if mode == "Generate samples" else audit_uploaded)()
    if "audit_view" in st.session_state:
        st.divider()
        render_audit(st.session_state["audit_view"])


# ============================================================ bot detector
def page_bot():
    st.header("Bot Detector")
    st.write("Upload a CSV of **session-level features** (one row per visitor session, in the format of the "
             "Zenodo web-robot dataset). The app returns a bot probability per session. "
             "Raw access logs are not parsed: sessions must already be summarised into features.")
    with st.expander("Required columns"):
        st.code(", ".join(core.required_columns()))
        st.caption("Other dataset columns are optional. If your file has a ROBOT column (0/1) the app also "
                   "reports accuracy.")
    up = st.file_uploader("Session features (CSV)", type="csv")
    if st.button("Use demo sessions"):
        st.session_state["use_demo"] = True
    df = None
    if up is not None:
        df = pd.read_csv(up, nrows=50_000)
    elif st.session_state.get("use_demo"):
        df = core.demo_sessions(500)
        if df is None:
            st.error("Demo data not found (data/raw/simple_features.csv).")
        else:
            st.info("Using 500 random sessions from the held-out test split of the Zenodo dataset.")
    c1, c2 = st.columns(2)
    model = c1.selectbox("Model", list(core.BOT_FILES), help="Random Forest was the best model in testing.")
    thr = c2.slider("Flag sessions with bot probability at least", 0.05, 0.95, 0.50, 0.05)
    if df is not None and st.button("Run detection", type="primary"):
        try:
            p = core.predict_sessions(df, model)
        except ValueError as e:
            st.error(str(e))
            return
        out = pd.DataFrame({"session": df["ID"] if "ID" in df.columns else df.index,
                            "bot_probability": np.round(p, 4), "flagged": p >= thr})
        if "ROBOT" in df.columns:
            out["actual_bot"] = df["ROBOT"].values
        st.session_state["bot_view"] = dict(out=out, model=model, thr=thr)
        db.save_bot_run(st.session_state.user_id, model, thr, p)
    v = st.session_state.get("bot_view")
    if v:
        out, thr = v["out"], v["thr"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Sessions analysed", f"{len(out):,}")
        m2.metric("Flagged as bots", f"{int(out.flagged.sum()):,}  ({out.flagged.mean():.1%})")
        m3.metric("Mean bot probability", f"{out.bot_probability.mean():.3f}")
        fig, ax = plt.subplots(figsize=(9, 3.4))
        ax.hist(out.bot_probability, bins=20, color="#4c78a8")
        ax.axvline(thr, color="#e45756", ls="--", label=f"threshold {thr:.2f}")
        ax.set(xlabel="Bot probability", ylabel="Sessions", title="Bot-probability distribution")
        ax.legend()
        chart_col, _ = st.columns([3, 1])
        chart_col.pyplot(fig)
        plt.close(fig)
        if "actual_bot" in out:
            y, pr = out.actual_bot.astype(int), out.flagged.astype(int)
            st.write(f"Against the ROBOT labels in your file: accuracy {accuracy_score(y, pr):.3f}, "
                     f"precision {precision_score(y, pr, zero_division=0):.3f}, "
                     f"recall {recall_score(y, pr, zero_division=0):.3f}, "
                     f"F1 {f1_score(y, pr, zero_division=0):.3f}.")
        st.subheader("Most bot-like sessions")
        st.dataframe(out.sort_values("bot_probability", ascending=False).head(100),
                     hide_index=True, width="stretch")
        st.download_button("Download all predictions (CSV)", out.to_csv(index=False).encode(),
                           "bot_predictions.csv", "text/csv")


# ============================================================ dashboard
@st.cache_data(ttl=3600, show_spinner=False)
def cached_radar(token, days, location):
    return radar.fetch_bot_class(token, days, location)


def page_dashboard():
    st.header("Dashboard")
    uid = st.session_state.user_id
    audit, run = db.latest_audit(uid), db.latest_bot_run(uid)
    st.subheader("Combined risk")
    st.caption("Risk = bot probability x (1 - strength / 100). A weak CAPTCHA facing heavy bot traffic scores "
               "high. Bands (Low < 0.10, Medium < 0.30, High) are heuristic cut-offs, not validated.")
    c1, c2 = st.columns(2)
    s0 = float(audit["strength"]) if audit else 50.0
    p0 = float(run["mean_prob"]) if run else 0.20
    strength = c1.slider("CAPTCHA strength", 0.0, 100.0, s0, key=f"s_{audit['id'] if audit else 0}_{s0:.1f}",
                         help="Defaults to your latest audit" if audit else "No audit yet: placeholder value")
    prob = c2.slider("Mean bot probability", 0.0, 1.0, p0, 0.01, key=f"p_{run['id'] if run else 0}_{p0:.3f}",
                     help="Defaults to your latest bot-detector run" if run else "No run yet: placeholder value")
    if not audit or not run:
        st.info("Sliders start from placeholder values for whatever you have not run yet. "
                "Run the CAPTCHA Auditor and the Bot Detector to use your own results.")
    risk, band = core.combined_risk(prob, strength)
    r1, r2 = st.columns(2)
    r1.metric(f"Combined risk ({band})", f"{risk:.3f}")
    r2.progress(min(risk / 0.5, 1.0), text=f"{band} risk (scale 0 to 0.5)")

    left, right = st.columns(2)
    with left:
        st.subheader("Strength by difficulty level")
        bench = core.benchmark()
        if bench is None:
            st.info("reports/strength_scores.csv not found.")
        else:
            fig, ax = plt.subplots(figsize=(5.5, 3.4))
            err = [np.clip(bench.strength - bench.strength_ci_low, 0, None),
                   np.clip(bench.strength_ci_high - bench.strength, 0, None)]
            ax.bar(bench.level, bench.strength, yerr=err, capsize=3, color="#4c78a8")
            ax.axhline(strength, color="#e45756", ls="--", label=f"your strength ({strength:.0f})")
            ax.set(xlabel="Difficulty level", ylabel="Strength score", ylim=(0, 105), xticks=bench.level)
            ax.legend(fontsize=8)
            st.pyplot(fig)
            plt.close(fig)
    with right:
        st.subheader("Bot-probability distribution")
        if run:
            fig, ax = plt.subplots(figsize=(5.5, 3.4))
            ax.hist(run["probs"], bins=20, color="#e45756")
            ax.set(xlabel="Bot probability", ylabel="Sessions",
                   title=f"{run['n_sessions']:,} sessions, {run['model']}")
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No bot-detector run yet.")

    st.subheader("Cloudflare Radar: share of automated traffic")
    with st.expander("Load Radar trends", expanded=False):
        st.caption("Needs a free Cloudflare API token with Radar read access. Global trend context only: "
                   "it is not your site's traffic and is not used by the models.")
        token = st.text_input("API token", type="password",
                              value=os.environ.get("CLOUDFLARE_API_TOKEN", ""))
        k1, k2 = st.columns(2)
        days = k1.selectbox("Period (days)", [7, 14, 28], index=2)
        loc = k2.text_input("Country code (optional, e.g. PK)", "")
        if st.button("Load trends"):
            df, msg = cached_radar(token, int(days), loc)
            if df is None:
                st.error(f"Could not load Radar data: {msg}")
            else:
                st.line_chart(df.set_index("timestamp")[["bot_pct", "human_pct"]],
                              y_label="% of HTTP requests")
                st.caption(f"Source: Cloudflare Radar, likely automated vs likely human. {msg}")

    st.subheader("History")
    h1, h2 = st.columns(2)
    h1.write("CAPTCHA audits")
    h1.dataframe(pd.DataFrame(db.audit_history(uid)), hide_index=True, width="stretch")
    h2.write("Bot-detector runs")
    h2.dataframe(pd.DataFrame(db.bot_history(uid)), hide_index=True, width="stretch")


# ============================================================ recommendations
ICON = {"high": st.error, "medium": st.warning, "info": st.info}


def show_recs(recs):
    for prio, title, text in recs:
        ICON.get(prio, st.info)(f"**{title}.** {text}")
    st.caption("Rule-based advice. Thresholds come from this project's five difficulty levels, where several "
               "factors rise together, so the separate effect of each factor has not been isolated.")


def page_recs():
    st.header("Recommendations")
    uid = st.session_state.user_id
    audit, run = db.latest_audit(uid), db.latest_bot_run(uid)
    if not audit:
        st.info("Run the CAPTCHA Auditor first; recommendations are based on your latest audit.")
        return
    d = audit["details"]
    desc = pd.DataFrame([d["descriptors"]]) if "descriptors" in d else None
    if desc is not None:                                     # rule code expects a per-image table
        desc = desc.rename(columns={"natural_segmentation": "natural_segmentation"})
    st.write(f"Latest audit: **{audit['source']}**, strength **{audit['strength']:.1f}** "
             f"({'measured' if audit['measured'] else 'estimated'}), {audit['created_at']} UTC.")
    show_recs(core.recommend(audit["strength"], factors=d.get("factors"), descriptors=desc,
                             bot_prob=run["mean_prob"] if run else None))


# ============================================================ main
def main():
    if "user_id" not in st.session_state:
        auth_screen()
        return
    with st.sidebar:
        st.write(f"Signed in as **{st.session_state.username}**")
        page = st.radio("Go to", ["CAPTCHA Auditor", "Bot Detector", "Dashboard", "Recommendations"])
        if st.button("Log out"):
            st.session_state.clear()
            st.rerun()
        st.caption("Defensive use only.")
    try:
        {"CAPTCHA Auditor": page_auditor, "Bot Detector": page_bot,
         "Dashboard": page_dashboard, "Recommendations": page_recs}[page]()
    except FileNotFoundError as e:
        st.error(str(e))


main()