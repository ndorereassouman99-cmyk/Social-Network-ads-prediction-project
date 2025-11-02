# -*- coding: utf-8 -*-
"""
Created on Sun Nov  2 19:23:55 2025

@author: user
"""

import streamlit as st
import pickle

model = pickle.load(open("social_ads_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("🧠 Social Network Ads Purchase Prediction")

age = st.slider("Select Age", 18, 60, 30)
salary = st.number_input("Estimated Salary", 15000, 150000, 50000)

if st.button("Predict"):
    scaled_data = scaler.transform([[age, salary]])
    result = model.predict(scaled_data)
    if result == 1:
        st.success("✅ This person is likely to purchase the product!")
    else:
        st.error("❌ This person is unlikely to purchase the product.")
