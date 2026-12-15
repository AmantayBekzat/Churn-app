from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📞",
                   layout="centered")


@st.cache_resource
def load_model():
    # Saved scikit-learn Pipeline: StandardScaler + KNN (k=5). Loaded once, never retrained.
    return joblib.load(Path(__file__).parent / "model.joblib")


model = load_model()

# ---------- Style ----------
st.markdown("""
<style>
.block-container {padding-top: 3.5rem; max-width: 820px;}
.hero {
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 55%, #DB2777 100%);
    border-radius: 18px; padding: 28px 30px; color: white; margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(79, 70, 229, .25);
}
.hero h1 {color: white; font-size: 2.1rem; margin: 0 0 6px 0; padding: 0;}
.hero p {color: rgba(255,255,255,.92); font-size: 1.02rem; margin: 0;}
.stats {display: flex; flex-wrap: wrap; gap: 12px; margin: 6px 0 22px 0;}
.stat {
    flex: 1 1 150px; background: white; border-radius: 14px; padding: 14px 16px;
    border: 1px solid #E5E7F5; box-shadow: 0 2px 8px rgba(30, 27, 75, .05);
}
.stat .label {font-size: .78rem; color: #6B7280; text-transform: uppercase; letter-spacing: .04em;}
.stat .value {font-size: 1.45rem; font-weight: 700; color: #1E1B4B;}
.section-title {font-weight: 700; font-size: 1.05rem; margin: 4px 0 8px 0; color: #312E81;}
[data-testid="stForm"] {
    background: white; border-radius: 16px; border: 1px solid #E5E7F5;
    box-shadow: 0 2px 10px rgba(30, 27, 75, .06); padding: 22px 22px 12px 22px;
}
.result {
    border-radius: 16px; padding: 22px 24px; margin-top: 18px; color: white;
    box-shadow: 0 10px 26px rgba(0,0,0,.12);
}
.result.churn {background: linear-gradient(135deg, #DC2626, #F97316);}
.result.stay {background: linear-gradient(135deg, #059669, #10B981);}
.result .big {font-size: 1.9rem; font-weight: 800; margin: 0;}
.result .sub {font-size: 1rem; opacity: .95; margin: 4px 0 0 0;}
.bar {height: 10px; background: rgba(255,255,255,.35); border-radius: 6px; margin-top: 14px;}
.bar > div {height: 10px; background: white; border-radius: 6px;}
.page-title {font-size: 1.9rem; font-weight: 800; color: #1E1B4B; margin: 0 0 4px 0;}
.page-sub {color: #4B5563; margin: 0 0 18px 0;}
.card {
    background: white; border-radius: 14px; border: 1px solid #E5E7F5;
    box-shadow: 0 2px 8px rgba(30, 27, 75, .05); padding: 16px 18px; margin-bottom: 12px;
}
.card h4 {margin: 0 0 6px 0; padding: 0; color: #312E81; font-size: 1.05rem;}
.card p, .card li {color: #374151; margin: 0;}
.footer {text-align: center; color: #6B7280; font-size: .82rem; margin-top: 28px;}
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



def predict_page():
    # ---------- Header ----------
    st.markdown("""
    <div class="hero">
      <h1>📞 Customer Churn Predictor</h1>
      <p>Predicts whether a customer of an Iranian telecom company will <b>leave (churn)</b>
      or <b>stay</b>, based on 9 months of their usage data.</p>
    </div>
    <div class="stats">
      <div class="stat"><div class="label">Model</div><div class="value">KNN, k=5</div></div>
      <div class="stat"><div class="label">Test accuracy</div><div class="value">94.2%</div></div>
      <div class="stat"><div class="label">F1 (churn)</div><div class="value">0.82</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Try a ready example</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.button("🙂 Loyal customer", on_click=load_example, args=("loyal",), width="stretch")
    c2.button("😠 Unhappy customer", on_click=load_example, args=("risky",), width="stretch")

    # ---------- Inputs ----------
    form = st.form("customer")
    form.markdown('<div class="section-title">👤 Customer profile</div>', unsafe_allow_html=True)
    p1, p2 = form.columns(2)
    with p1:
        complains = st.selectbox("Has the customer complained?", ["No", "Yes"], key="complains")
        status = st.selectbox("Status", ["Active", "Non-active"], key="status")
        tariff = st.selectbox("Tariff plan", ["Pay as you go", "Contractual"], key="tariff")
    with p2:
        age_group = st.selectbox("Age group", list(AGE_GROUPS), key="age_group",
                                 format_func=lambda g: AGE_LABELS[g])
        sub_len = st.slider("Subscription length (months)", 3, 47, key="sub_len")
        charge = st.slider("Charge amount (0 = lowest, 10 = highest)", 0, 10, key="charge")

    form.markdown('<div class="section-title">📊 Usage over 9 months</div>', unsafe_allow_html=True)
    u1, u2 = form.columns(2)
    with u1:
        seconds = st.number_input("Total seconds of calls", 0, 20000, step=100, key="seconds")
        freq = st.number_input("Number of calls", 0, 300, key="freq")
        sms = st.number_input("Number of SMS", 0, 600, key="sms")
    with u2:
        distinct = st.number_input("Distinct numbers called", 0, 100, key="distinct")
        call_failure = st.number_input("Call failures", 0, 40, key="call_failure")
        value = st.number_input("Customer value", 0.0, 2500.0, step=10.0, key="value")

    predict = form.form_submit_button("🔮 Predict", type="primary", width="stretch")

    # ---------- Prediction ----------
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
            css, title, text = "churn", "⚠️ Prediction: CHURN", "The customer is likely to leave."
        else:
            css, title, text = "stay", "✅ Prediction: STAY", "The customer is likely to stay."
        st.markdown(f"""
        <div class="result {css}">
          <p class="big">{title}</p>
          <p class="sub">{text} Churn probability: <b>{proba:.0%}</b>
          ({round(proba * 5)} of the 5 most similar customers in the training data churned).</p>
          <div class="bar"><div style="width:{max(proba, 0.02) * 100:.0f}%"></div></div>
        </div>
        """, unsafe_allow_html=True)


# ---------- About the model ----------
# Results copied from our Week 3 notebook (test set: 570 customers, 89 churners)
COMPARISON = pd.DataFrame({
    "Model": ["Logistic Regression", "KNN (k=5)  ✅ chosen", "Decision Tree"],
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


def about_page():
    st.markdown('<div class="page-title">🧠 About the model</div>'
                '<div class="page-sub">How we built it and how good it is.</div>',
                unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    c1.markdown("""<div class="card"><h4>📁 Data</h4><p>Iranian Customer Churn (UCI):
    3,150 customers, 13 features collected over 9 months. 300 duplicate rows removed,
    so 2,850 customers were used. Only about 16% of them churned.</p></div>""",
                unsafe_allow_html=True)
    c2.markdown("""<div class="card"><h4>⚙️ Pipeline</h4><p>New feature <b>Sec per Call</b>,
    Tariff Plan and Status encoded as 0/1, <b>StandardScaler</b> on numeric features,
    then <b>KNN with k=5</b>. 80/20 stratified split, random_state=42.</p></div>""",
                unsafe_allow_html=True)

    st.markdown('<div class="section-title">📈 Model comparison (test set + 5-fold CV)</div>',
                unsafe_allow_html=True)
    st.dataframe(COMPARISON, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in COMPARISON.columns if c != "Model"})
    st.caption("Because only 16% of customers churn, always predicting 'stay' already gives "
               "84% accuracy, so we chose the model by Recall and F1 for the churn class.")

    st.markdown('<div class="section-title">🎯 KNN confusion matrix (570 test customers)</div>',
                unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    m1.markdown("""<div class="card"><h4>✅ Correct</h4><p>
    Stayed and predicted stay: <b>464</b><br>Churned and predicted churn: <b>73</b></p></div>""",
                unsafe_allow_html=True)
    m2.markdown("""<div class="card"><h4>❌ Mistakes</h4><p>
    False alarms (stayed, predicted churn): <b>17</b><br>
    Missed churners (churned, predicted stay): <b>16</b></p></div>""",
                unsafe_allow_html=True)

    st.markdown('<div class="section-title">🔑 Most important features '
                '(from our Decision Tree)</div>', unsafe_allow_html=True)
    chart = alt.Chart(TREE_IMPORTANCE).mark_bar(cornerRadiusEnd=4, color="#6366F1").encode(
        x=alt.X("Importance:Q", title="Importance"),
        y=alt.Y("Feature:N", sort="-x", title=None),
        tooltip=["Feature", "Importance"],
    ).properties(height=300)
    st.altair_chart(chart, width="stretch")

    s1, s2 = st.columns(2)
    s1.markdown("""<div class="card"><h4>👍 Strength</h4><p>Finds about 82% of the customers
    who really leave, with stable cross-validation results (F1 0.84 ± 0.02).</p></div>""",
                unsafe_allow_html=True)
    s2.markdown("""<div class="card"><h4>⚠️ Limitation</h4><p>Still misses about 1 in 5 churners,
    and hyperparameters (k) were not tuned. Class imbalance was not handled.</p></div>""",
                unsafe_allow_html=True)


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
    ).properties(height=260)


def insights_page():
    st.markdown('<div class="page-title">📊 Data insights</div>'
                '<div class="page-sub">What our exploratory analysis showed '
                '(2,850 customers after removing duplicates).</div>',
                unsafe_allow_html=True)
    df = load_data()

    k1, k2, k3 = st.columns(3)
    k1.metric("Customers", f"{len(df):,}")
    k2.metric("Churned", f"{df['Churn'].sum():,}")
    k3.metric("Churn rate", f"{df['Churn'].mean():.1%}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-title">Customers who complained</div>',
                    unsafe_allow_html=True)
        d = df.groupby("Complains")["Churn"].mean().reset_index(name="Churn rate")
        d["Complains"] = d["Complains"].map({0: "No complaint", 1: "Complained"})
        st.altair_chart(rate_chart(d, "Complains", None), width="stretch")
        st.caption("82.6% of customers who complained left, vs 9.8% of the others.")
    with c2:
        st.markdown('<div class="section-title">Account status</div>', unsafe_allow_html=True)
        d = df.groupby("Status")["Churn"].mean().reset_index(name="Churn rate")
        d["Status"] = d["Status"].map({1: "Active", 2: "Non-active"})
        st.altair_chart(rate_chart(d, "Status", None), width="stretch")
        st.caption("Non-active customers churn much more often.")

    st.markdown('<div class="section-title">Call usage (seconds) by churn</div>',
                unsafe_allow_html=True)
    box = alt.Chart(df).mark_boxplot(size=60, extent=1.5).encode(
        x=alt.X("Churned:N", title=None, sort=["Stayed", "Churned"], axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Seconds of Use:Q", title="Seconds of Use"),
        color=alt.Color("Churned:N", scale=COLORS, legend=None),
    ).properties(height=300)
    st.altair_chart(box, width="stretch")
    st.caption("Churned customers use the phone much less. Nobody with more than "
               "6,500 seconds of calls churned.")

    st.markdown('<div class="section-title">Churn rate by usage quartile</div>',
                unsafe_allow_html=True)
    q = pd.qcut(df["Seconds of Use"], 4,
                labels=["Lowest 25%", "25–50%", "50–75%", "Top 25%"])
    d = df.groupby(q, observed=True)["Churn"].mean().reset_index(name="Churn rate")
    d["Seconds of Use"] = d["Seconds of Use"].astype(str)
    st.altair_chart(rate_chart(d, "Seconds of Use", "Usage group",
                               sort=["Lowest 25%", "25–50%", "50–75%", "Top 25%"]),
                    width="stretch")


pg = st.navigation([
    st.Page(predict_page, title="Predict", icon="🔮", default=True),
    st.Page(about_page, title="About the model", icon="🧠", url_path="about"),
    st.Page(insights_page, title="Data insights", icon="📊", url_path="insights"),
], position="top")
pg.run()

st.markdown("""
<div class="footer">Team 36 · The Retention Analysts · Introduction to Machine Learning<br>
Dataset: Iranian Customer Churn (3,150 customers, UCI)</div>
""", unsafe_allow_html=True)
