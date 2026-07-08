import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

df = pd.read_csv("product_returns.csv")

X = df[['Product_Price', 'Delivery_Days', 'Customer_Rating', 'Purchase_Count']]
y = df['Return_Status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

st.title("📦 Product Return Prediction System")

price = st.number_input("Enter Product Price:", min_value=100, max_value=10000, step=100)
days = st.number_input("Enter Delivery Days:", min_value=1, max_value=30, step=1)
rating = st.slider("Customer Rating (1-5):", 1, 5, 3)
count = st.number_input("Purchase Count:", min_value=1, max_value=50, step=1)

if st.button("Predict Return Status"):
    input_data = [[price, days, rating, count]]
    prediction = model.predict(input_data)[0]

    if prediction == 0:
        st.success("✅ Product Will Not Be Returned")
    else:
        st.warning("🔄 Product Will Be Returned")
