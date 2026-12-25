"""NetGuard: flow-level network anomaly detection (XGBoost trained on CIC-IDS2017 + 2018)."""
import io
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

HERE = Path(__file__).parent
BLUE, ORANGE, RED = "#338ced", "#d95926", "#eb6263"
MODEL_FILES = ["model.json", "preprocess.json"]

st.set_page_config(page_title="NetGuard | Network Anomaly Detection", page_icon="🛡️", layout="wide")


# ---------------------------------------------------------------- model
@st.cache_resource
def load_model():
    if not all((HERE / f).exists() for f in MODEL_FILES):
        return None
    meta = json.loads((HERE / "preprocess.json").read_text())
    booster = xgb.Booster()
    booster.load_model(HERE / "model.json")
    return booster, meta


@st.cache_data
def load_results():
    return pd.read_csv(HERE / "results.csv", dtype={"train": str, "test": str})


@st.cache_data(show_spinner="Reading file...")
def read_csv(data: bytes, max_rows: int):
    return pd.read_csv(io.BytesIO(data), nrows=max_rows, low_memory=False, encoding_errors="replace")


def clean(df, meta):
    """Accept 2017 or 2018 column names; drop rows that cannot be scored."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.rename(columns=meta["rename_2018"])
    missing = [c for c in meta["features"] if c not in df.columns]
    if missing:
        raise ValueError(
            f"This file is missing {len(missing)} of the {len(meta['features'])} required CICFlowMeter "
            f"columns, for example: {', '.join(missing[:5])}"
        )
    df[meta["features"]] = df[meta["features"]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    good = df[meta["features"]].notna().all(axis=1)
    return df[good].reset_index(drop=True), int((~good).sum())


def transform(df, meta):
    """Same steps as the training notebook: log1p, standard scaling, clip."""
    x = df[meta["features"]].astype(float).copy()
    logc = meta["log_features"]
    x[logc] = np.log1p(x[logc].clip(lower=0))
    x = (x.to_numpy() - np.array(meta["mean"])) / np.array(meta["scale"])
    return np.clip(x, -10, 10).astype("float32")


def true_labels(df):
    """Ground truth, if the file has it."""
    if "Label" in df.columns:
        s = df["Label"].astype(str).str.strip()
        return s.mask(s.str.lower().isin(["benign", "normal", "0"]), "Benign")
    if "y" in df.columns:
        return pd.Series(np.where(df["y"].astype(int) == 0, "Benign", "Attack"), index=df.index)
    return None


# ---------------------------------------------------------------- charts
def score_histogram(scores, is_attack, threshold, legend_title):
    edges = np.histogram_bin_edges(scores, bins=40)
    normal, _ = np.histogram(scores[~is_attack], bins=edges)
    attack, _ = np.histogram(scores[is_attack], bins=edges)
    data = pd.concat([  # attack bars sit on top of the normal bars
        pd.DataFrame({"start": edges[:-1], "end": edges[1:], "low": 0, "high": normal, "flows": normal, "class": "Normal"}),
        pd.DataFrame({"start": edges[:-1], "end": edges[1:], "low": normal, "high": normal + attack, "flows": attack,
                      "class": "Attack"}),
    ])
    bars = alt.Chart(data[data.flows > 0]).mark_rect(stroke="#111318", strokeWidth=1).encode(
        x=alt.X("start:Q", title="Model score (higher = more suspicious)"),
        x2="end:Q",
        y=alt.Y("low:Q", title="Flows"),
        y2="high:Q",
        color=alt.Color("class:N", title=legend_title, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Normal", "Attack"], range=[BLUE, RED])),
        tooltip=["class:N", alt.Tooltip("start:Q", format=".2f"), alt.Tooltip("end:Q", format=".2f"), "flows:Q"],
    )
    line = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(strokeDash=[6, 4], strokeWidth=2, color="#efefef").encode(x="t:Q")
    return (bars + line).properties(height=300)


def flagged_by_type(actual, flagged):
    data = pd.DataFrame({"type": actual, "flagged": flagged}).groupby("type")["flagged"].agg(["mean", "size"]).reset_index()
    data = data.nlargest(12, "size")
    base = alt.Chart(data).encode(
        y=alt.Y("type:N", sort="-x", title=None),
        x=alt.X("mean:Q", title="Share flagged as attack", scale=alt.Scale(domain=[0, 1.12]),
                axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1])),
        tooltip=["type:N", alt.Tooltip("mean:Q", format=".1%", title="flagged"), alt.Tooltip("size:Q", title="flows")],
    )
    bars = base.mark_bar(color=BLUE, cornerRadiusEnd=4, height=18)
    text = base.mark_text(align="left", dx=5, color="#efefef").encode(text=alt.Text("mean:Q", format=".0%"))
    return (bars + text).properties(height=300)


# ---------------------------------------------------------------- page
st.title("🛡️ NetGuard")
st.caption("Network intrusion detection on traffic flows (CICFlowMeter features), powered by XGBoost.")

loaded = load_model()
results = load_results()

with st.sidebar:
    st.header("Traffic to analyze")
    source = st.radio("Source", ["Demo: 2017 traffic", "Demo: 2018 traffic", "Upload a CSV"], label_visibility="collapsed")
    upload = st.file_uploader("CICFlowMeter CSV", type="csv") if source == "Upload a CSV" else None
    max_rows = st.number_input("Max rows to read", 100, 100_000, 5000, step=500)
    if loaded:
        default_thr = float(loaded[1]["threshold"])
        st.header("Sensitivity")
        threshold = st.slider("Alarm threshold", default_thr - 6, default_thr + 6, default_thr, 0.1,
                              help="Lower catches more attacks but raises more false alarms.")
        st.caption(f"Calibrated default: {default_thr:.2f} (95th percentile of normal validation traffic).")

tab_detect, tab_models, tab_about = st.tabs(["🔍 Detection", "📊 Model comparison", "ℹ️ About"])


def detection():
    if loaded is None:
        st.warning("Model files are missing. Run the export cell in the notebook, then place "
                   "`model.json`, `preprocess.json` and the two `demo_*.csv` files next to `app.py`.")
        return
    booster, meta = loaded

    if source.startswith("Demo"):
        path = HERE / ("demo_2017.csv" if "2017" in source else "demo_2018.csv")
        if not path.exists():
            st.warning(f"`{path.name}` is missing. Run the export cell in the notebook to create it.")
            return
        raw = read_csv(path.read_bytes(), int(max_rows))
    elif upload is None:
        st.info("Upload a CSV from the sidebar, or pick one of the demo sources to see how it works.")
        return
    else:
        try:
            raw = read_csv(upload.getvalue(), int(max_rows))
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
            st.error(f"Could not read this file as CSV: {e}")
            return

    try:
        df, dropped = clean(raw, meta)
    except ValueError as e:
        st.error(str(e))
        return
    if df.empty:
        st.error("No usable rows: every row had missing or infinite values.")
        return
    if dropped:
        st.caption(f"Rows skipped because of missing or infinite values: {dropped:,}")

    x = transform(df, meta)
    scores = booster.predict(xgb.DMatrix(x), output_margin=True)
    flagged = scores > threshold
    actual = true_labels(df)

    c = st.columns(3)
    c[0].metric("Flows analyzed", f"{len(df):,}", border=True)
    c[1].metric("Flagged as attack", f"{int(flagged.sum()):,}", border=True)
    c[2].metric("Share flagged", f"{flagged.mean():.1%}", border=True)

    if actual is not None:
        attack = (actual != "Benign").to_numpy()
        recall = f"{flagged[attack].mean():.1%}" if attack.any() else "n/a"
        false_alarm = f"{flagged[~attack].mean():.1%}" if (~attack).any() else "n/a"
        precision = f"{attack[flagged].mean():.1%}" if flagged.any() else "n/a"
        st.caption("This file has true labels, so we can check the model:")
        c = st.columns(3)
        c[0].metric("Attacks caught (recall)", recall, border=True)
        c[1].metric("False alarms on normal traffic", false_alarm, border=True)
        c[2].metric("Alarms that were real (precision)", precision, border=True)
        left, right = st.columns(2)
        with left:
            st.subheader("Score distribution")
            st.altair_chart(score_histogram(scores, attack, threshold, "True class"), width="stretch")
        with right:
            st.subheader("Flagged, by true traffic type")
            st.altair_chart(flagged_by_type(actual.to_numpy(), flagged), width="stretch")
    else:
        st.subheader("Score distribution")
        st.altair_chart(score_histogram(scores, flagged, threshold, "Verdict"), width="stretch")

    st.subheader("Most suspicious flows")
    table = pd.DataFrame({"Flow #": df.index + 1, "Verdict": np.where(flagged, "🔴 Attack", "🟢 Normal"),
                          "Score": scores.round(2)})
    if actual is not None:
        table["True type"] = actual
    for col in ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Flow Bytes/s", "Flow Packets/s"]:
        if col in df.columns:
            table[col] = df[col]
    table = table.sort_values("Score", ascending=False)
    st.dataframe(table.head(200), hide_index=True, width="stretch", height=300)

    export = df.copy()
    export.insert(0, "Prediction", np.where(flagged, "Attack", "Normal"))
    export.insert(1, "Score", scores.round(4))
    st.download_button("⬇️ Download all results (CSV)", export.to_csv(index=False), "netguard_results.csv", "text/csv")

    st.subheader("Why was a flow scored this way?")
    order = table["Flow #"].head(100).tolist()
    pick = st.selectbox("Flow", order, format_func=lambda n: f"Flow #{n}  (score {scores[n - 1]:.2f})")
    contrib = booster.predict(xgb.DMatrix(x[[pick - 1]]), pred_contribs=True)[0][:-1]
    top = np.argsort(np.abs(contrib))[::-1][:8]
    why = pd.DataFrame({
        "feature": [f"{meta['features'][i]} = {df[meta['features'][i]].iloc[pick - 1]:,.6g}" for i in top],
        "effect": contrib[top],
        "direction": np.where(contrib[top] > 0, "Toward attack", "Toward normal"),
    })
    chart = alt.Chart(why).mark_bar(cornerRadius=4, height=18).encode(
        y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=420, labelOverlap=False)),
        x=alt.X("effect:Q", title="Contribution to the score (SHAP)"),
        color=alt.Color("direction:N", title=None,
                        scale=alt.Scale(domain=["Toward attack", "Toward normal"], range=[RED, BLUE]),
                        legend=alt.Legend(orient="top")),
        tooltip=["feature:N", alt.Tooltip("effect:Q", format="+.3f")],
    ).properties(height=alt.Step(32))
    st.altair_chart(chart, width="stretch")


def comparison():
    st.subheader(f"{results.model.nunique()} models, same data, same splits")
    metric = st.segmented_control("Metric", ["auc", "f1", "tpr", "fpr"], default="auc",
                                  format_func=str.upper) or "auc"
    lower_better = metric == "fpr"
    st.caption("Lower is better." if lower_better else "Higher is better.")

    e1 = results[results.experiment == "E1"]
    order = e1.groupby("model")[metric].mean().sort_values(ascending=lower_better).index.tolist()

    st.markdown("**Experiment 1: train and test on the same benchmark**")
    bars = alt.Chart(e1).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("model:N", sort=order, title=None),
        yOffset=alt.YOffset("test:N"),
        x=alt.X(f"{metric}:Q", title=metric.upper(), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("test:N", title=None, scale=alt.Scale(domain=["NSL-KDD", "UNSW-NB15"], range=[BLUE, ORANGE]),
                        legend=alt.Legend(orient="top")),
        tooltip=["model:N", "test:N", alt.Tooltip(f"{metric}:Q", format=".3f")],
    ).properties(height=alt.Step(11))
    st.altair_chart(bars, width="stretch")

    st.markdown("**Cross-year: does a model still work on a different year?**")
    cic = results[results.experiment == "CIC"].copy()
    cic["scenario"] = cic["train"].str.replace("train ", "") + " → " + cic["test"]
    base = alt.Chart(cic).encode(
        x=alt.X("scenario:N", title="trained on → tested on", sort=None,
                axis=alt.Axis(labelAngle=-40, labelLimit=260, labelOverlap=False)),
        y=alt.Y("model:N", sort=order, title=None),
        tooltip=["model:N", "scenario:N", alt.Tooltip(f"{metric}:Q", format=".3f")],
    )
    cells = base.mark_rect(stroke="#111318", strokeWidth=2).encode(
        color=alt.Color(f"{metric}:Q", title=metric.upper(), scale=alt.Scale(domain=[0, 1], range=["#1b2533", "#338ced"])))
    text = base.mark_text(fontSize=11, color="#ffffff").encode(text=alt.Text(f"{metric}:Q", format=".2f"))
    st.altair_chart((cells + text).properties(height=alt.Step(24)), width="stretch")

    with st.expander("All raw results"):
        st.dataframe(results, hide_index=True, width="stretch")


def about():
    xgb_cic = results[(results.model == "XGBoost") & (results.experiment == "CIC")].set_index(["train", "test"])
    both17, both18 = xgb_cic.loc[("train both", "2017")], xgb_cic.loc[("train both", "2018")]
    unseen = xgb_cic.loc[("train 2017", "2018")]
    st.markdown(f"""
### How it works
1. Each row is one network flow described by CICFlowMeter statistics (packet sizes, timing, TCP flags).
2. The features are log-scaled and standardized with values learned from the training data only.
3. XGBoost gives each flow a score. Scores above the threshold raise an alarm.

### The deployed model
XGBoost trained on **CIC-IDS2017 + CSE-CIC-IDS2018**. On held-out test data (from the project report):

| Test year | ROC-AUC | Recall | False alarm rate |
|---|---|---|---|
| 2017 | {both17.auc:.3f} | {both17.tpr:.1%} | {both17.fpr:.1%} |
| 2018 | {both18.auc:.3f} | {both18.tpr:.1%} | {both18.fpr:.1%} |

### Limitations
* **New environments are hard.** Trained on 2017 only, the same model drops to AUC {unseen.auc:.3f} on 2018.
  Expect to retrain with local traffic before trusting it on a new network.
* It analyzes flow files. It does not capture packets live from a network card.
* Attack types that were not in training (for example PortScan) may be missed.
""")


with tab_detect:
    detection()
with tab_models:
    comparison()
with tab_about:
    about()
