import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📞")


@st.cache_resource
def load_model():
    # Saved scikit-learn Pipeline: StandardScaler + KNN (k=5). Loaded once, never retrained.
    return joblib.load("model.joblib")


model = load_model()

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
DEFAULTS = EXAMPLES["loyal"]
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def load_example(name):
    for k, v in EXAMPLES[name].items():
        st.session_state[k] = v


st.title("📞 Customer Churn Predictor")
st.write(
    "This app predicts whether a customer of an Iranian telecom company will "
    "**leave (churn)** or **stay**, based on 9 months of their usage data. "
    "Model: K-Nearest Neighbors (k=5) inside a scikit-learn Pipeline, "
    "test accuracy 94.2%, F1-score for churn 0.82."
)

c1, c2 = st.columns(2)
c1.button("Example 1: loyal customer", on_click=load_example, args=("loyal",),
          use_container_width=True)
c2.button("Example 2: unhappy customer", on_click=load_example, args=("risky",),
          use_container_width=True)

st.subheader("Customer information")
left, right = st.columns(2)
with left:
    complains = st.selectbox("Has the customer complained?", ["No", "Yes"], key="complains")
    status = st.selectbox("Status", ["Active", "Non-active"], key="status")
    tariff = st.selectbox("Tariff plan", ["Pay as you go", "Contractual"], key="tariff")
    age_group = st.selectbox("Age group", list(AGE_GROUPS), key="age_group",
                             format_func=lambda g: AGE_LABELS[g])
    sub_len = st.slider("Subscription length (months)", 3, 47, key="sub_len")
    charge = st.slider("Charge amount (0 = lowest, 10 = highest)", 0, 10, key="charge")
with right:
    seconds = st.number_input("Total seconds of calls", 0, 20000, step=100, key="seconds")
    freq = st.number_input("Number of calls", 0, 300, key="freq")
    sms = st.number_input("Number of SMS", 0, 600, key="sms")
    distinct = st.number_input("Distinct numbers called", 0, 100, key="distinct")
    call_failure = st.number_input("Call failures", 0, 40, key="call_failure")
    value = st.number_input("Customer value", 0.0, 2500.0, step=10.0, key="value")

if st.button("Predict", type="primary", use_container_width=True):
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
        st.error(f"Prediction: **CHURN** (the customer is likely to leave). "
                 f"Churn probability: {proba:.0%}")
    else:
        st.success(f"Prediction: **STAY** (the customer is likely to stay). "
                   f"Churn probability: {proba:.0%}")
    st.caption(f"{round(proba * 5)} of the 5 most similar customers in the training data churned.")

st.divider()
st.caption("Team 36: The Retention Analysts · Introduction to Machine Learning · "
           "Dataset: Iranian Customer Churn (3,150 customers, UCI)")
