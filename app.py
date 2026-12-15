from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ChurnScope · Customer Churn Predictor",
                   page_icon="📞", layout="wide")


@st.cache_resource
def load_model():
    # Saved scikit-learn Pipeline: StandardScaler + KNN (k=5). Loaded once, never retrained.
    return joblib.load(Path(__file__).parent / "model.joblib")


model = load_model()

# ---------- Style ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

body, p, li, label, h1, h2, h3, h4, input, textarea, button p,
[data-testid="stMarkdownContainer"], [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
    font-family: 'Inter', sans-serif !important;
}
.stApp {background: #F6F7FB;}
.block-container {max-width: 100%; padding: 5.5rem 3.5rem 2rem 3.5rem;}
[data-testid="stAppDeployButton"] {display: none;}

/* ---- Header / navigation ---- */
[data-testid="stHeader"] {
    background: rgba(255, 255, 255, .96); border-bottom: 1px solid #E6E8F0;
    height: 64px; backdrop-filter: blur(8px);
}
[data-testid="stHeader"] > div {height: 64px;}
[data-testid="stTopNav"] {padding-left: 1.5rem;}
[data-testid="stTopNav"]::before {
    content: "ChurnScope"; font-weight: 800; font-size: 1.2rem; color: #111827;
    letter-spacing: -.02em; margin-right: 2.5rem; align-self: center; white-space: nowrap;
}
[data-testid="stTopNavLinkContainer"] {margin-right: 4px;}
[data-testid="stTopNavLink"] {
    background: transparent !important; border-radius: 0 !important;
    height: 64px; display: flex !important; align-items: center;
    padding: 0 16px !important; border-bottom: 2px solid transparent !important;
}
[data-testid="stTopNavLink"] p {
    font-size: 1rem !important; font-weight: 500 !important; color: #6B7280 !important;
}
[data-testid="stTopNavLink"]:hover p {color: #111827 !important;}
[data-testid="stTopNavLink"][aria-current="page"] {border-bottom-color: #4F46E5 !important;}
[data-testid="stTopNavLink"][aria-current="page"] p {color: #111827 !important; font-weight: 600 !important;}

/* ---- Hero ---- */
.hero {
    background: #0F172A; border-radius: 20px; padding: 44px 48px; margin-bottom: 28px;
    background-image: radial-gradient(circle at 85% 20%, rgba(99,102,241,.45), transparent 45%),
                      radial-gradient(circle at 10% 110%, rgba(236,72,153,.25), transparent 40%);
    display: flex; justify-content: space-between; align-items: flex-end; gap: 32px; flex-wrap: wrap;
}
.hero .eyebrow {color: #A5B4FC; font-size: .8rem; font-weight: 600; letter-spacing: .12em;
                text-transform: uppercase; margin-bottom: 10px;}
.hero h1 {color: #FFFFFF; font-size: 2.6rem; font-weight: 800; letter-spacing: -.03em;
          line-height: 1.1; margin: 0 0 12px 0; padding: 0;}
.hero p {color: #CBD5E1; font-size: 1.05rem; line-height: 1.6; margin: 0; max-width: 620px;}
.kpis {display: flex; gap: 36px;}
.kpi .v {color: #FFFFFF; font-size: 1.9rem; font-weight: 700; letter-spacing: -.02em;}
.kpi .l {color: #94A3B8; font-size: .8rem; text-transform: uppercase; letter-spacing: .08em;}

/* ---- Page headings ---- */
.page-head {margin: 0 0 24px 0;}
.page-head .eyebrow {color: #4F46E5; font-size: .8rem; font-weight: 600; letter-spacing: .12em;
                     text-transform: uppercase; margin-bottom: 6px;}
.page-head h1 {font-size: 2.2rem; font-weight: 800; letter-spacing: -.03em; color: #111827;
               margin: 0 0 6px 0; padding: 0;}
.page-head p {color: #6B7280; font-size: 1.05rem; margin: 0;}
.h2 {font-size: 1.15rem; font-weight: 700; color: #111827; margin: 6px 0 12px 0; letter-spacing: -.01em;}
.muted {color: #6B7280; font-size: .9rem;}

/* ---- Panels ---- */
[data-testid="stForm"], .panel {
    background: #FFFFFF; border: 1px solid #E6E8F0; border-radius: 16px;
    box-shadow: 0 1px 2px rgba(16, 24, 40, .04);
}
[data-testid="stForm"] {padding: 28px 30px 22px 30px;}
.panel {padding: 24px 26px; margin-bottom: 18px;}
.panel h3 {font-size: 1rem; font-weight: 700; color: #111827; margin: 0 0 8px 0; padding: 0;}
.panel p, .panel li {color: #4B5563; font-size: .95rem; line-height: 1.6; margin: 0;}
.form-section {font-size: .78rem; font-weight: 700; color: #4F46E5; letter-spacing: .1em;
               text-transform: uppercase; margin: 4px 0 10px 0;}
.form-gap {height: 10px;}

/* ---- Result ---- */
.result-empty {
    border: 1.5px dashed #CBD2E1; border-radius: 16px; padding: 40px 26px; text-align: center;
    color: #6B7280; background: #FBFBFE; margin-bottom: 18px;
}
.result-empty .t {font-weight: 600; color: #111827; font-size: 1.05rem; margin-bottom: 6px;}
.result {border-radius: 16px; padding: 28px 28px; margin-bottom: 18px; border: 1px solid;}
.result.churn {background: #FEF2F2; border-color: #FECACA;}
.result.stay {background: #ECFDF5; border-color: #A7F3D0;}
.result .tag {display: inline-block; font-size: .75rem; font-weight: 700; letter-spacing: .1em;
              text-transform: uppercase; padding: 4px 10px; border-radius: 999px; margin-bottom: 12px;}
.result.churn .tag {background: #DC2626; color: white;}
.result.stay .tag {background: #059669; color: white;}
.result .big {font-size: 1.6rem; font-weight: 800; letter-spacing: -.02em; color: #111827; margin: 0 0 4px 0;}
.result .pct {font-size: 3rem; font-weight: 800; letter-spacing: -.03em; margin: 8px 0 0 0;}
.result.churn .pct {color: #DC2626;}
.result.stay .pct {color: #059669;}
.result .sub {color: #4B5563; font-size: .92rem; margin: 0;}
.bar {height: 8px; background: rgba(17,24,39,.08); border-radius: 6px; margin: 14px 0 12px 0;}
.result.churn .bar > div {height: 8px; background: #DC2626; border-radius: 6px;}
.result.stay .bar > div {height: 8px; background: #059669; border-radius: 6px;}

/* ---- Buttons ---- */
.stButton button, [data-testid="stFormSubmitButton"] button {
    border-radius: 10px; min-height: 46px; font-weight: 600;
}
[data-testid="stFormSubmitButton"] button {font-size: 1.02rem;}

@media (max-width: 760px) {
    .block-container {padding: 5rem 1rem 2rem 1rem;}
    .hero {padding: 28px 24px;}
    .hero h1 {font-size: 2rem;}
    .kpis {gap: 20px; flex-wrap: wrap;}
    .kpi .v {font-size: 1.5rem;}
    [data-testid="stTopNav"]::before {display: none;}
}
.footer {text-align: center; color: #9CA3AF; font-size: .82rem; margin-top: 40px;
         padding-top: 20px; border-top: 1px solid #E6E8F0;}
</style>
""", unsafe_allow_html=True)

# Age groups in the dataset map one-to-one to these ages
AGE_GROUPS = {1: 15, 2: 25, 3: 30, 4: 45, 5: 55}
AGE_LABELS = {1: "1 (youngest, ~15)", 2: "2 (~25)", 3: "3 (~30)",
              4: "4 (~45)", 5: "5 (oldest, ~55)"}

# Two ready examples for the live demo
EXAMPLES = {
    "loyal": dict(call_failure=8, complains="No", sub_len=38, charge=0,
                  seconds=4370, freq=71, sms=5, distinct=17, age_group=3,
                  tariff="Pay as you go", status="Active", value=197.64),
    "risky": dict(call_failure=10, complains="Yes", sub_len=35, charge=0,
                  seconds=600, freq=12, sms=2, distinct=5, age_group=3,
                  tariff="Pay as you go", status="Non-active", value=30.0),
}
for k, v in EXAMPLES["loyal"].items():
    st.session_state.setdefault(k, v)


def load_example(name):
    for k, v in EXAMPLES[name].items():
        st.session_state[k] = v


def page_head(eyebrow, title, sub):
    st.markdown(f'<div class="page-head"><div class="eyebrow">{eyebrow}</div>'
                f'<h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


# ---------- Predict ----------
def predict_page():
    st.markdown("""
    <div class="hero">
      <div>
        <div class="eyebrow">Team 36 · Customer retention</div>
        <h1>Will this customer leave?</h1>
        <p>Enter a telecom customer's profile and 9 months of usage. Our model compares them
        with similar customers and predicts whether they will churn or stay.</p>
      </div>
      <div class="kpis">
        <div class="kpi"><div class="v">94.2%</div><div class="l">Test accuracy</div></div>
        <div class="kpi"><div class="v">0.82</div><div class="l">F1 (churn)</div></div>
        <div class="kpi"><div class="v">KNN</div><div class="l">k = 5</div></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.75, 1], gap="large")

    with left:
        form = st.form("customer", border=False)
        form.markdown('<div class="form-section">Customer profile</div>', unsafe_allow_html=True)
        p1, p2, p3 = form.columns(3)
        with p1:
            complains = st.selectbox("Has the customer complained?", ["No", "Yes"], key="complains")
            age_group = st.selectbox("Age group", list(AGE_GROUPS), key="age_group",
                                     format_func=lambda g: AGE_LABELS[g])
        with p2:
            status = st.selectbox("Status", ["Active", "Non-active"], key="status")
            sub_len = st.slider("Subscription length (months)", 3, 47, key="sub_len")
        with p3:
            tariff = st.selectbox("Tariff plan", ["Pay as you go", "Contractual"], key="tariff")
            charge = st.slider("Charge amount (0 to 10)", 0, 10, key="charge")

        form.markdown('<div class="form-gap"></div><div class="form-section">Usage over 9 months</div>',
                      unsafe_allow_html=True)
        u1, u2, u3 = form.columns(3)
        with u1:
            seconds = st.number_input("Total seconds of calls", 0, 20000, step=100, key="seconds")
            sms = st.number_input("Number of SMS", 0, 600, key="sms")
        with u2:
            freq = st.number_input("Number of calls", 0, 300, key="freq")
            call_failure = st.number_input("Call failures", 0, 40, key="call_failure")
        with u3:
            distinct = st.number_input("Distinct numbers called", 0, 100, key="distinct")
            value = st.number_input("Customer value", 0.0, 2500.0, step=10.0, key="value")

        form.markdown('<div class="form-gap"></div>', unsafe_allow_html=True)
        predict = form.form_submit_button("Predict", type="primary", width="stretch")

    with right:
        if predict:
            # Same feature engineering and encoding as in our Week 2/3 notebooks
            X = pd.DataFrame([{
                "Call Failure": call_failure,
                "Complains": 1 if complains == "Yes" else 0,
                "Subscription Length": sub_len,
                "Charge Amount": charge,
                "Seconds of Use": seconds,
                "Frequency of use": freq,
                "Frequency of SMS": sms,
                "Distinct Called Numbers": distinct,
                "Age Group": age_group,
                "Tariff Plan": 1 if tariff == "Contractual" else 0,
                "Status": 1 if status == "Non-active" else 0,
                "Age": AGE_GROUPS[age_group],
                "Customer Value": value,
                "Sec per Call": seconds / freq if freq > 0 else 0,
            }])
            pred = model.predict(X)[0]
            proba = model.predict_proba(X)[0][1]

            if pred == 1:
                css, tag, title = "churn", "Prediction: Churn", "This customer is likely to leave"
            else:
                css, tag, title = "stay", "Prediction: Stay", "This customer is likely to stay"
            st.markdown(f"""
            <div class="result {css}">
              <span class="tag">{tag}</span>
              <p class="big">{title}</p>
              <p class="pct">{proba:.0%}</p>
              <p class="sub">churn probability</p>
              <div class="bar"><div style="width:{max(proba, 0.02) * 100:.0f}%"></div></div>
              <p class="sub">{round(proba * 5)} of the 5 most similar customers in the
              training data churned.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result-empty">
              <div class="t">No prediction yet</div>
              Fill in the customer details and press <b>Predict</b>,
              or load one of the examples below.
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="h2">Try an example</div>', unsafe_allow_html=True)
        st.button("Loyal customer", on_click=load_example, args=("loyal",), width="stretch")
        st.button("Unhappy customer", on_click=load_example, args=("risky",), width="stretch")
        st.markdown("""
        <div class="panel" style="margin-top:18px">
          <h3>How it works</h3>
          <p>The inputs are scaled with StandardScaler, then the K-Nearest Neighbors model finds
          the 5 most similar customers in our training data. If most of them churned, the
          prediction is <b>Churn</b>.</p>
        </div>
        """, unsafe_allow_html=True)


# ---------- About the model ----------
# Results copied from our Week 3 notebook (test set: 570 customers, 89 churners)
COMPARISON = pd.DataFrame({
    "Model": ["Logistic Regression", "KNN (k=5), chosen", "Decision Tree"],
    "Accuracy": [0.9035, 0.9421, 0.9404],
    "Precision": [0.8269, 0.8111, 0.7957],
    "Recall": [0.4831, 0.8202, 0.8315],
    "F1-Score": [0.6099, 0.8156, 0.8132],
    "CV F1 (mean)": [0.5877, 0.8417, 0.8198],
    "CV F1 (std)": [0.0443, 0.0178, 0.0258],
})
TREE_IMPORTANCE = pd.DataFrame({
    "Feature": ["Complains", "Seconds of Use", "Status", "Subscription Length",
                "Sec per Call", "Customer Value", "Call Failure", "Age",
                "Frequency of use", "Distinct Called Numbers"],
    "Importance": [0.288, 0.145, 0.129, 0.111, 0.088, 0.078, 0.053, 0.031, 0.031, 0.026],
})


def panel(title, body):
    return f'<div class="panel"><h3>{title}</h3><p>{body}</p></div>'


def about_page():
    page_head("Model", "About the model", "How we built it and how well it works.")

    c1, c2, c3 = st.columns(3, gap="medium")
    c1.markdown(panel("Data", "Iranian Customer Churn (UCI): 3,150 customers and 13 features "
                      "collected over 9 months. 300 duplicate rows removed, so 2,850 customers "
                      "were used. About 16% of them churned."), unsafe_allow_html=True)
    c2.markdown(panel("Preprocessing", "New feature <b>Sec per Call</b> (seconds / calls). "
                      "Tariff Plan and Status encoded as 0/1. <b>StandardScaler</b> on numeric "
                      "features, fitted on the training data only."), unsafe_allow_html=True)
    c3.markdown(panel("Model", "<b>K-Nearest Neighbors, k=5</b>, inside a scikit-learn Pipeline. "
                      "80/20 stratified train/test split with random_state=42, "
                      "plus 5-fold cross-validation."), unsafe_allow_html=True)

    st.markdown('<div class="h2">Model comparison</div>', unsafe_allow_html=True)
    st.dataframe(COMPARISON, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in COMPARISON.columns if c != "Model"})
    st.markdown('<p class="muted">Only 16% of customers churn, so always predicting "stay" '
                'already gives 84% accuracy. That is why we chose the model by Recall and F1 '
                'for the churn class.</p>', unsafe_allow_html=True)

    left, right = st.columns([1, 1.3], gap="large")
    with left:
        st.markdown('<div class="h2">KNN confusion matrix (570 test customers)</div>',
                    unsafe_allow_html=True)
        cm = pd.DataFrame({
            "Actual": ["Stayed", "Stayed", "Churned", "Churned"],
            "Predicted": ["Stay", "Churn", "Stay", "Churn"],
            "Customers": [464, 17, 16, 73],
        })
        base = alt.Chart(cm).encode(
            x=alt.X("Predicted:N", sort=["Stay", "Churn"], axis=alt.Axis(labelAngle=0, orient="top")),
            y=alt.Y("Actual:N", sort=["Stayed", "Churned"]),
        )
        heat = base.mark_rect(cornerRadius=6).encode(
            color=alt.Color("Customers:Q", scale=alt.Scale(scheme="purples", type="log"), legend=None))
        text = base.mark_text(fontSize=22, fontWeight="bold").encode(
            text="Customers:Q",
            color=alt.condition("datum.Customers > 100", alt.value("white"), alt.value("#111827")))
        st.altair_chart((heat + text).properties(height=260), width="stretch")
        st.markdown('<p class="muted">17 false alarms and 16 missed churners.</p>',
                    unsafe_allow_html=True)
    with right:
        st.markdown('<div class="h2">Most important features (from our Decision Tree)</div>',
                    unsafe_allow_html=True)
        chart = alt.Chart(TREE_IMPORTANCE).mark_bar(cornerRadiusEnd=4, color="#6366F1").encode(
            x=alt.X("Importance:Q", title="Importance"),
            y=alt.Y("Feature:N", sort="-x", title=None),
            tooltip=["Feature", "Importance"],
        ).properties(height=300)
        st.altair_chart(chart, width="stretch")

    s1, s2 = st.columns(2, gap="medium")
    s1.markdown(panel("Strength", "Finds about 82% of the customers who really leave, with "
                      "stable cross-validation results (F1 0.84 ± 0.02)."), unsafe_allow_html=True)
    s2.markdown(panel("Limitation", "Still misses about 1 in 5 churners. We did not tune k "
                      "and did not handle the class imbalance."), unsafe_allow_html=True)


# ---------- Data insights ----------
@st.cache_data
def load_data():
    df = pd.read_csv(Path(__file__).parent / "Customer Churn.csv")
    df.columns = df.columns.str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.drop_duplicates().reset_index(drop=True)
    df["Churned"] = df["Churn"].map({0: "Stayed", 1: "Churned"})
    return df


COLORS = alt.Scale(domain=["Stayed", "Churned"], range=["#6366F1", "#F43F5E"])


def rate_chart(data, x, title, sort=None):
    return alt.Chart(data).mark_bar(cornerRadiusEnd=4, color="#F43F5E").encode(
        x=alt.X(f"{x}:N", title=title, sort=sort, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Churn rate:Q", axis=alt.Axis(format="%"), title="Churn rate"),
        tooltip=[x, alt.Tooltip("Churn rate:Q", format=".1%")],
    ).properties(height=280)


def insights_page():
    page_head("Data", "Data insights",
              "What our exploratory analysis showed (2,850 customers after removing duplicates).")
    df = load_data()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers", f"{len(df):,}")
    k2.metric("Churned", f"{df['Churn'].sum():,}")
    k3.metric("Churn rate", f"{df['Churn'].mean():.1%}")
    k4.metric("Features used", "14")

    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        st.markdown('<div class="h2">Complaints</div>', unsafe_allow_html=True)
        d = df.groupby("Complains")["Churn"].mean().reset_index(name="Churn rate")
        d["Complains"] = d["Complains"].map({0: "No complaint", 1: "Complained"})
        st.altair_chart(rate_chart(d, "Complains", None), width="stretch")
        st.markdown('<p class="muted">82.6% of customers who complained left, '
                    'vs 9.8% of the others.</p>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="h2">Account status</div>', unsafe_allow_html=True)
        d = df.groupby("Status")["Churn"].mean().reset_index(name="Churn rate")
        d["Status"] = d["Status"].map({1: "Active", 2: "Non-active"})
        st.altair_chart(rate_chart(d, "Status", None), width="stretch")
        st.markdown('<p class="muted">Non-active customers churn much more often.</p>',
                    unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="h2">Usage quartile</div>', unsafe_allow_html=True)
        q = pd.qcut(df["Seconds of Use"], 4,
                    labels=["Lowest 25%", "25–50%", "50–75%", "Top 25%"])
        d = df.groupby(q, observed=True)["Churn"].mean().reset_index(name="Churn rate")
        d["Seconds of Use"] = d["Seconds of Use"].astype(str)
        st.altair_chart(rate_chart(d, "Seconds of Use", None,
                                   sort=["Lowest 25%", "25–50%", "50–75%", "Top 25%"]),
                        width="stretch")
        st.markdown('<p class="muted">The less a customer calls, the more likely they leave.</p>',
                    unsafe_allow_html=True)

    st.markdown('<div class="h2">Call usage (seconds) by churn</div>', unsafe_allow_html=True)
    box = alt.Chart(df).mark_boxplot(size=70, extent=1.5).encode(
        y=alt.Y("Churned:N", title=None, sort=["Stayed", "Churned"]),
        x=alt.X("Seconds of Use:Q", title="Seconds of Use"),
        color=alt.Color("Churned:N", scale=COLORS, legend=None),
    ).properties(height=240)
    st.altair_chart(box, width="stretch")
    st.markdown('<p class="muted">Churned customers use the phone much less. Nobody with more '
                'than 6,500 seconds of calls churned.</p>', unsafe_allow_html=True)


pg = st.navigation([
    st.Page(predict_page, title="Predict", default=True),
    st.Page(about_page, title="About the model", url_path="about"),
    st.Page(insights_page, title="Data insights", url_path="insights"),
], position="top")
pg.run()

st.markdown("""
<div class="footer">Team 36 · The Retention Analysts · Introduction to Machine Learning ·
Dataset: Iranian Customer Churn (UCI)</div>
""", unsafe_allow_html=True)
