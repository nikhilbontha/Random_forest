
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Title
st.title("Random Forest Classification")

# Load Dataset
df = pd.read_csv("Iris.csv")

st.subheader("Dataset Preview")
st.write(df.head())

# Missing Values
st.subheader("Missing Values")
st.write(df.isnull().sum())

# Remove Duplicates
df = df.drop_duplicates()

# Encode Target Column
le = LabelEncoder()
df["Species"] = le.fit_transform(df["Species"])

# Feature Selection
X = df.drop("Species", axis=1)
y = df["Species"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

st.subheader("Model Accuracy")
st.write("Accuracy:", accuracy)

# Classification Report
st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred))

# Confusion Matrix
st.subheader("Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)
st.write(cm)

# Prediction Results
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

st.subheader("Sample Predictions")
st.write(results.head(10))



st.subheader("Data Visualization")

# Species Count Plot
st.write("Species Distribution")

fig1, ax1 = plt.subplots(figsize=(6,4))

sns.countplot(
    x=df["Species"],
    ax=ax1
)

ax1.set_title("Species Count")

st.pyplot(fig1)

# Correlation Heatmap
st.write("Correlation Heatmap")

plt.figure(figsize=(8,5))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

st.pyplot(plt)

# Confusion Matrix Heatmap
st.write("Confusion Matrix Heatmap")

fig2, ax2 = plt.subplots(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap="Blues",
    ax=ax2
)

ax2.set_xlabel("Predicted")
ax2.set_ylabel("Actual")
ax2.set_title("Confusion Matrix")

st.pyplot(fig2)

# Feature Importance
st.write("Feature Importance")

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

fig3, ax3 = plt.subplots(figsize=(8,5))

sns.barplot(
    x="Importance",
    y="Feature",
    data=feature_importance,
    ax=ax3
)

ax3.set_title("Feature Importance")

st.pyplot(fig3)