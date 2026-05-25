from __future__ import annotations

import streamlit as st

from src.predict import predict_churn_probability


st.set_page_config(page_title="Customer Churn Scoring", layout="centered")

st.title("Customer Churn Scoring")
st.write("Score a customer profile and estimate churn probability.")

with st.form("scoring_form"):
    tenure_months = st.slider("Tenure months", 1, 60, 18)
    monthly_spend = st.slider("Monthly spend", 15.0, 130.0, 68.0, step=1.0)
    active_days_30d = st.slider("Active days in last 30 days", 0, 30, 12)
    support_tickets_90d = st.slider("Support tickets in last 90 days", 0, 12, 2)
    plan = st.selectbox("Plan", ["starter", "growth", "enterprise"])
    submitted = st.form_submit_button("Score customer")

if submitted:
    probability = predict_churn_probability(
        {
            "tenure_months": tenure_months,
            "monthly_spend": monthly_spend,
            "active_days_30d": active_days_30d,
            "support_tickets_90d": support_tickets_90d,
            "plan": plan,
        }
    )
    st.metric("Churn probability", f"{probability:.1%}")
    if probability >= 0.60:
        st.warning("High churn risk. Prioritize retention outreach.")
    elif probability >= 0.35:
        st.info("Medium churn risk. Monitor and consider proactive support.")
    else:
        st.success("Low churn risk.")
