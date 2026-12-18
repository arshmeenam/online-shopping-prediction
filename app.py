
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Online Shopping Prediction",
    page_icon="🛒",
    layout="wide"
)

import os

model = joblib.load(
    os.path.join(os.path.dirname(__file__),
    "online_shopping_knn_model.pkl")
)

st.title("🛒 Online Shopping Purchase Prediction")
st.write("Predict customer purchase intent using KNN Machine Learning.")

st.divider()

st.subheader("Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    visitor_type = st.selectbox("Visitor Type", ["New", "Returning"])
    device = st.selectbox("Device", ["Mobile", "Desktop", "Tablet"])
    traffic = st.selectbox(
        "Traffic Source",
        ["Organic", "Social Media", "Paid Ads", "Direct", "Referral"]
    )
    pages = st.number_input("Pages Viewed", 1, 100, 10)
    session = st.number_input("Session Minutes", 0.0, 100.0, 5.0)
    products = st.number_input("Products Viewed", 0, 100, 5)
    cart = st.number_input("Cart Additions", 0, 100, 2)

with col2:
    items = st.number_input("Items In Cart", 0, 100, 2)
    discount = st.selectbox("Discount Used", ["Yes", "No"])
    orders = st.number_input("Previous Orders", 0, 100, 1)
    day = st.selectbox("Day Type", ["Weekday", "Weekend"])
    hour = st.slider("Visit Hour", 0, 23, 14)
    price = st.number_input("Average Product Price", 0.0, 10000.0, 50.0)
    rating = st.slider("Customer Rating", 1.0, 5.0, 4.0)

if st.button("Predict Purchase Intent"):

    data = pd.DataFrame([{
        "Visitor_Type": visitor_type,
        "Device": device,
        "Traffic_Source": traffic,
        "Pages_Viewed": pages,
        "Session_Minutes": session,
        "Products_Viewed": products,
        "Cart_Additions": cart,
        "Items_In_Cart": items,
        "Discount_Used": discount,
        "Previous_Orders": orders,
        "Day_Type": day,
        "Visit_Hour": hour,
        "Average_Product_Price_USD": price,
        "Customer_Rating": rating
    }])

    prediction = model.predict(data)[0]
    probabilities = model.predict_proba(data)[0]

    st.subheader("Prediction Result")

    if prediction == "Yes":
        st.success("Customer is likely to purchase!")
    else:
        st.warning("Customer is unlikely to purchase.")

    st.write("Prediction Confidence")

    result = pd.DataFrame({
        "Purchase Intent": model.classes_,
        "Probability": probabilities * 100
    })

    st.bar_chart(result.set_index("Purchase Intent"))

st.caption("Developed using Python, Streamlit and KNN Algorithm.")
