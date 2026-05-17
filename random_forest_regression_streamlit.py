
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Title
st.title("Random Forest Regression")

# Load Dataset
df = pd.read_csv("housing.csv")

st.subheader("Dataset Preview")
st.write(df.head())

# Missing Values
st.subheader("Missing Values")
st.write(df.isnull().sum())

# Remove Missing Values and Duplicates
df = df.dropna()
df = df.drop_duplicates()

# Feature Selection
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

# Convert categorical columns
X = pd.get_dummies(X, drop_first=True)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Metrics
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.subheader("Model Performance")
st.write("Mean Squared Error:", mse)
st.write("R2 Score:", r2)

# Prediction Section
st.subheader("Sample Predictions")
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

st.write(results.head(10))


st.subheader("Data Visualization")

# Correlation Heatmap
st.write("Correlation Heatmap")

plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
st.pyplot(plt)

# Actual vs Predicted Plot
st.write("Actual vs Predicted Values")

fig, ax = plt.subplots(figsize=(8,5))
ax.scatter(y_test, y_pred)

ax.set_xlabel("Actual Values")
ax.set_ylabel("Predicted Values")
ax.set_title("Actual vs Predicted")

st.pyplot(fig)

