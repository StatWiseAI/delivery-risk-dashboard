"""
streamlit_app.py
-----------------
Delivery Risk Dashboard + AI Agent
====================================
This is the deliverable app: a BI dashboard (filters, KPIs, charts) sitting
alongside a Claude-powered AI Agent chat panel that answers manager
questions grounded in the live filtered data and the trained model's
metrics.

STUDENTS: this file already works end-to-end. Your job is the dashboard
design and storytelling layer:
  - Rearrange / restyle the KPI cards and charts
  - Add filters relevant to your business narrative
  - Improve the layout, color palette, and copy
  - Extend agent.py's SYSTEM_PROMPT if you want the agent to reason about
    new KPIs you add
You are NOT expected to modify src/train_model.py or the ML logic.

Run locally:
    streamlit run app/streamlit_app.py

Deploy: push this repo to GitHub, then deploy directly from
https://share.streamlit.io (see STUDENT_GUIDE.md, Step 7).
"""
import html
import json
import os
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

def _safe_has_secret(key):
    try:
        return key in st.secrets
    except Exception:
        return False


BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
sys.path.insert(0, BASE_DIR)
from predict import load_artifacts, predict_dataframe  # noqa: E402
import statwise_theme as swt  # noqa: E402
import statwise_ai as sw  # noqa: E402
from data_preprocessing import build_target, engineer_features, clean  # noqa: E402

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "model_ready_data.csv")
METRICS_PATH = os.path.join(BASE_DIR, "outputs", "metrics_summary.json")

swt.apply_skin("Delivery Risk Dashboard", "📦")

# Streamlit Cloud: read the API key from st.secrets if present
if _safe_has_secret("ANTHROPIC_API_KEY") if hasattr(st, "secrets") else False:
    os.environ["ANTHROPIC_API_KEY"] = st.secrets["ANTHROPIC_API_KEY"]


@st.cache_data
def load_scored_data() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_PATH)
    X = df.drop(columns=["Delivery_Risk_Category"])
    model_bundle, preprocessor = load_artifacts()
    scored = predict_dataframe(X, model_bundle, preprocessor)
    scored["Actual_Risk"] = df["Delivery_Risk_Category"]
    return scored


@st.cache_data
def load_metrics() -> dict:
    with open(METRICS_PATH) as f:
        return json.load(f)


def kpi_card(col, label, value, help_text=None):
    col.metric(label, value, help=help_text)


REQUIRED_RAW_COLUMNS = [
    "Days for shipping (real)", "Days for shipment (scheduled)",
    "order date (DateOrders)", "Order Item Total", "Order Item Discount Rate",
    "Order Item Profit Ratio", "Order Item Quantity", "Shipping Mode",
    "Order Region", "Customer Segment", "Order Status",
]


def read_uploaded_csv(file):
    file.seek(0)
    try:
        return pd.read_csv(file)
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, encoding="ISO-8859-1")


def score_uploaded_data(file):
    """Validate + score an uploaded raw DataCo-format CSV.
    Returns (scored_df, error_message). Never raises."""
    try:
        raw = read_uploaded_csv(file)
    except Exception as exc:
        return None, f"Could not read the file as CSV ({exc})."
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in raw.columns]
    if missing:
        return None, ("The uploaded file is missing required columns: "
                      + ", ".join(f"`{c}`" for c in missing)
                      + ". See the 📖 Data Structure tab for the expected format "
                        "and a template CSV.")
    try:
        df = clean(engineer_features(build_target(raw)))
        X = df.drop(columns=["Delivery_Risk_Category"])
        model_bundle, preprocessor = load_artifacts()
        scored = predict_dataframe(X, model_bundle, preprocessor)
        scored["Actual_Risk"] = df["Delivery_Risk_Category"]
        return scored, None
    except Exception as exc:
        return None, f"The upload could not be scored: {exc}"


def main():
    st.title("📦 Delivery Risk Dashboard")
    st.caption(
        "Predicts SKU-level delivery risk (High / Medium / Low) for the DataCo Global "
        "supply chain so operations managers can act before delays happen — instead of "
        "reacting after a shipment is already late."
    )

    metrics = load_metrics()

    # ---------------- data source: bundled example or user upload ----------
    with st.sidebar:
        st.header("Data source")
        source = st.radio("Choose a dataset", ["📖 Example dataset", "📤 Upload my data"])
        df = None
        if source == "📤 Upload my data":
            upload = st.file_uploader("Upload a raw DataCo-format CSV", type=["csv"])
            if upload is not None:
                with st.spinner("Validating and scoring your data…"):
                    up_df, up_err = score_uploaded_data(upload)
                if up_err:
                    st.error(up_err)
                else:
                    df = up_df
                    st.success(f"Loaded {len(up_df):,} scored orders from your file.")
            if df is None:
                swt.note("Upload a CSV to score <b>your</b> data — the example "
                         "dataset is shown in the meantime.", warn=True)
        if df is None:
            df = load_scored_data()

    # ---------------------------------------------------------------- Filters
    with st.sidebar:
        st.header("Filters")
        regions = ["All"] + sorted(df["Order Region"].dropna().unique().tolist()) if "Order Region" in df else ["All"]
        region = st.selectbox("Order Region", regions)
        modes = ["All"] + sorted(df["Shipping Mode"].dropna().unique().tolist()) if "Shipping Mode" in df else ["All"]
        mode = st.selectbox("Shipping Mode", modes)
        risk_filter = st.multiselect(
            "Predicted Risk", ["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk", "Medium Risk", "Low Risk"],
        )
        st.divider()
        st.caption(f"Best model: **{metrics['best_model']}**")
        st.caption(f"Trained on {metrics['n_rows']:,} orders")

    filtered = df.copy()
    if region != "All":
        filtered = filtered[filtered["Order Region"] == region]
    if mode != "All":
        filtered = filtered[filtered["Shipping Mode"] == mode]
    filtered = filtered[filtered["Predicted_Risk"].isin(risk_filter)]

    # ---------------------------------------------------------------- KPIs
    c1, c2, c3, c4 = st.columns(4)
    kpi_card(c1, "Orders in view", f"{len(filtered):,}")
    high_risk_pct = (filtered["Predicted_Risk"] == "High Risk").mean() * 100 if len(filtered) else 0
    kpi_card(c2, "High-risk orders", f"{high_risk_pct:.1f}%")
    accuracy = (filtered["Predicted_Risk"] == filtered["Actual_Risk"]).mean() * 100 if len(filtered) else 0
    kpi_card(c3, "Prediction accuracy (this view)", f"{accuracy:.1f}%")
    best_f1 = metrics["all_results"][metrics["best_model"]]["f1_weighted"]
    kpi_card(c4, "Model F1 (weighted)", f"{best_f1:.2f}")

    st.divider()

    tab1, tab2, tab_ds, tab_ai, tab3 = st.tabs(
        ["📊 Overview", "🌍 Regional & Shipping", "📖 Data Structure",
         "✨ AI Insights", "🤖 AI Agent"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            risk_counts = filtered["Predicted_Risk"].value_counts().reset_index()
            risk_counts.columns = ["Risk", "Count"]
            fig = px.bar(risk_counts, x="Risk", y="Count", color="Risk",
                         color_discrete_map={"High Risk": "#dc2626", "Medium Risk": "#f59e0b", "Low Risk": "#16a34a"},
                         title="Predicted Delivery Risk Distribution")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            if "Order_Month" in filtered.columns:
                monthly = filtered.groupby("Order_Month")["Predicted_Risk"].apply(
                    lambda s: (s == "High Risk").mean() * 100
                ).reset_index(name="High_Risk_Pct")
                fig2 = px.line(monthly, x="Order_Month", y="High_Risk_Pct", markers=True,
                                title="High-Risk Rate by Order Month (%)")
                st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Sample of scored orders")
        show_cols = [c for c in ["Order Region", "Shipping Mode", "Customer Segment",
                                  "Order_Value", "Predicted_Risk", "Recommended_Action"] if c in filtered.columns]
        st.dataframe(filtered[show_cols].head(200), use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            if "Order Region" in filtered.columns:
                region_risk = filtered.groupby("Order Region")["Predicted_Risk"].apply(
                    lambda s: (s == "High Risk").mean() * 100
                ).sort_values(ascending=False).reset_index(name="High_Risk_Pct")
                fig3 = px.bar(region_risk, x="Order Region", y="High_Risk_Pct",
                              title="High-Risk Rate by Region (%)")
                fig3.update_layout(xaxis_tickangle=-40)
                st.plotly_chart(fig3, use_container_width=True)
        with col2:
            if "Shipping Mode" in filtered.columns:
                mode_risk = filtered.groupby("Shipping Mode")["Predicted_Risk"].apply(
                    lambda s: (s == "High Risk").mean() * 100
                ).sort_values(ascending=False).reset_index(name="High_Risk_Pct")
                fig4 = px.bar(mode_risk, x="Shipping Mode", y="High_Risk_Pct",
                              title="High-Risk Rate by Shipping Mode (%)")
                st.plotly_chart(fig4, use_container_width=True)

        st.subheader("Top drivers of delivery risk (model feature importance)")
        top_features = pd.Series(metrics["top_features"]).sort_values(ascending=True)
        fig5 = px.bar(top_features, orientation="h", title="Feature Importance (Top 10)")
        fig5.update_layout(showlegend=False, yaxis_title="", xaxis_title="Importance")
        st.plotly_chart(fig5, use_container_width=True)

    with tab_ds:
        st.subheader("📖 Data Structure")
        st.caption("Variable dictionary for the data this app expects "
                   "(from `data/DATA_DICTIONARY.md`).")
        dict_md_path = os.path.join(BASE_DIR, "data", "DATA_DICTIONARY.md")
        if os.path.exists(dict_md_path):
            with open(dict_md_path) as f:
                st.markdown(f.read())
        else:
            st.info("`data/DATA_DICTIONARY.md` not found in this repo.")
        st.divider()
        st.markdown("**⬇ Template CSV** — first 5 rows of the bundled example "
                    "dataset (raw DataCo format):")
        template = pd.read_csv(
            os.path.join(BASE_DIR, "data", "sample", "DataCoSupplyChain_sample.csv"),
            nrows=5)
        st.download_button("⬇ Download template CSV",
                           template.to_csv(index=False).encode("utf-8"),
                           "delivery_risk_template.csv", "text/csv",
                           key="dl_template")

    with tab_ai:
        ctx = sw.profile_summary(df)
        fallback_html = ("<div class='sw-note'><b>Analytical summary of the active dataset</b>"
                         " (aggregates only):<br><br><pre style='white-space:pre-wrap'>"
                         + html.escape(ctx) + "</pre></div>")
        sw.ai_tab(ctx, fallback_html, "delivery_risk")

    with tab3:
        st.subheader("🤖 Ask the Delivery Risk Assistant")
        st.caption(
            "Powered by the Anthropic API (Claude). Answers are grounded in the current "
            "filtered view and the trained model's metrics -- try asking about high-risk "
            "regions, what drives risk, or what action to take for a shipment."
        )

        if not os.environ.get("ANTHROPIC_API_KEY"):
            st.warning(
                "No ANTHROPIC_API_KEY found. Add it to a local `.env` file "
                "(see `.env.example`) or to Streamlit Cloud secrets to enable the agent."
            )
        else:
            if "chat_history" not in st.session_state:
                st.session_state.chat_history = []

            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            prompt = st.chat_input("e.g. Which region has the highest delivery risk right now?")
            if prompt:
                st.session_state.chat_history.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            from agent import chat as agent_chat
                            api_history = [
                                {"role": m["role"], "content": m["content"]}
                                for m in st.session_state.chat_history[:-1]
                            ]
                            reply = agent_chat(prompt, metrics, filtered, history=api_history)
                        except Exception as exc:
                            reply = f"⚠️ Agent error: {exc}"
                        st.markdown(reply)
                st.session_state.chat_history.append({"role": "assistant", "content": reply})

            with st.expander("💡 Try asking..."):
                st.markdown(
                    "- Which region has the highest delivery risk right now?\n"
                    "- What are the top 3 drivers of delivery risk?\n"
                    "- Should we expedite orders shipped Standard Class this month?\n"
                    "- Compare model performance across the four algorithms we tested."
                )


if __name__ == "__main__":
    main()


st.markdown("<div style='text-align:center;color:#8899a6;font-size:.8rem;padding:10px 0 20px'>📊 Built by <b>StatWise AI</b> · statwiseai.com · Business analytics &amp; AI agents</div>", unsafe_allow_html=True)
