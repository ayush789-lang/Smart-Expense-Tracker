import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Financial Intelligence System", layout="centered")

# ------------------- ANIMATED BACKGROUND -------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(-45deg, #1f1c2c, #928dab, #2b5876, #4e4376);
    background-size: 400% 400%;
    animation: gradient 12s ease infinite;
    color: white;
}
@keyframes gradient {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}
h1, h2, h3 {color: white;}
</style>
""", unsafe_allow_html=True)

st.title("🧠 Personal Financial Intelligence System")

# ------------------- FILE SETUP -------------------
FILE = "expenses.csv"

if not os.path.exists(FILE):
    df = pd.DataFrame(columns=["Date","Amount","Category"])
    df.to_csv(FILE,index=False)

df = pd.read_csv(FILE)

# ------------------- ADD EXPENSE -------------------
st.sidebar.header("➕ Add Expense")

date = st.sidebar.date_input("Date", datetime.today())
amount = st.sidebar.number_input("Amount", min_value=0.0)
category = st.sidebar.selectbox("Category",
                                ["Food","Travel","Shopping","Bills","Other"])

if st.sidebar.button("Add Expense"):
    new = pd.DataFrame([[date,amount,category]],
                       columns=["Date","Amount","Category"])
    df = pd.concat([df,new],ignore_index=True)
    df.to_csv(FILE,index=False)
    st.sidebar.success("Expense Added")

df = pd.read_csv(FILE)

if not df.empty:

    df["Date"] = pd.to_datetime(df["Date"])

    # ------------------- CUSTOM FILTERS -------------------
    st.sidebar.header("🔎 Filters")

    quick_filter = st.sidebar.selectbox(
        "Quick Select",
        ["Custom", "This Month", "Last Month", "This Year"]
    )

    today = pd.to_datetime(datetime.today())

    if quick_filter == "This Month":
        start_date = today.replace(day=1)
        end_date = today

    elif quick_filter == "Last Month":
        first_day = today.replace(day=1)
        last_month_end = first_day - pd.Timedelta(days=1)
        start_date = last_month_end.replace(day=1)
        end_date = last_month_end

    elif quick_filter == "This Year":
        start_date = today.replace(month=1, day=1)
        end_date = today

    else:
        start_date = st.sidebar.date_input("From Date", df["Date"].min())
        end_date = st.sidebar.date_input("To Date", df["Date"].max())
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)

    category_filter = st.sidebar.selectbox(
        "Category",
        ["All"] + list(df["Category"].unique())
    )

    filtered = df[
        (df["Date"] >= start_date) &
        (df["Date"] <= end_date)
    ]

    if category_filter != "All":
        filtered = filtered[filtered["Category"] == category_filter]

    # ------------------- TABS -------------------
    tab1, tab2, tab3 = st.tabs(["📊 Overview", "📈 Analysis", "📋 Report"])

    # ===================== TAB 1 OVERVIEW =====================
    with tab1:
        st.subheader("Key Metrics")

        total = filtered["Amount"].sum()
        avg = filtered["Amount"].mean()
        transactions = len(filtered)

        col1,col2,col3 = st.columns(3)
        col1.metric("Total Expense", f"₹ {total:.2f}")
        col2.metric("Average Expense", f"₹ {avg:.2f}")
        col3.metric("Transactions", transactions)

        # Delete Feature
        st.subheader("Delete Transaction")
        if not filtered.empty:
            delete_index = st.selectbox(
                "Select Transaction Index to Delete",
                filtered.index
            )
            if st.button("Delete Selected"):
                df = df.drop(delete_index)
                df.to_csv(FILE,index=False)
                st.success("Transaction Deleted")
                st.experimental_rerun()

    # ===================== TAB 2 ANALYSIS =====================
    with tab2:
        st.subheader("Category Distribution")

        cat_sum = filtered.groupby("Category")["Amount"].sum()

        fig1, ax1 = plt.subplots(figsize=(5,3))
        cat_sum.plot(kind="bar", ax=ax1)
        st.pyplot(fig1)

        st.subheader("Monthly Trend")

        filtered["Month"] = filtered["Date"].dt.to_period("M")
        monthly = filtered.groupby("Month")["Amount"].sum()

        fig2, ax2 = plt.subplots(figsize=(5,3))
        monthly.plot(marker='o', ax=ax2)

        if len(monthly) >= 3:
            monthly.rolling(3).mean().plot(ax=ax2)

        st.pyplot(fig2)

        # Forecast
        if len(monthly) >= 2:
            x = np.arange(len(monthly)).reshape(-1,1)
            y = monthly.values
            model = LinearRegression()
            model.fit(x,y)
            pred = model.predict([[len(monthly)]])
            st.warning(f"Predicted Next Month Expense: ₹ {pred[0]:.2f}")

    # ===================== TAB 3 REPORT =====================
    with tab3:
        st.subheader("Financial Health Report")

        income = st.number_input("Enter Monthly Income", min_value=0.0)

        if income > 0:
            savings = income - total
            savings_rate = (savings/income)*100

            st.write(f"Savings: ₹ {savings:.2f}")
            st.write(f"Savings Rate: {savings_rate:.2f}%")

            if savings_rate > 20:
                st.success("Healthy Financial Status 🟢")
            elif savings_rate > 10:
                st.warning("Moderate Financial Status 🟡")
            else:
                st.error("Financial Risk 🔴")

        # Download Filtered Data
        st.download_button(
            "Download Filtered Report (CSV)",
            filtered.to_csv(index=False),
            "financial_report.csv",
            "text/csv"
        )

else:
    st.info("Add expenses to begin analysis.")
