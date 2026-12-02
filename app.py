import os
import urllib.request
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import joblib

st.set_page_config(page_title="Mall Customer Segmentation", page_icon="🛍️", layout="wide")
st.title("🛍️ Retail Mall Customer Segmentation")
st.write("This app groups mall customers using annual income and spending score.")

DATA_PATH = "data/Mall_Customers.csv"
DATA_URL = "https://raw.githubusercontent.com/iamctodd/datasets/main/mall_customers.csv"

@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        df = pd.read_csv(DATA_URL)
    df.columns = [c.strip() for c in df.columns]
    # Some copies call the Gender column 'Genre'; standardize it.
    if "Genre" in df.columns and "Gender" not in df.columns:
        df = df.rename(columns={"Genre": "Gender"})
    return df

try:
    df = load_data()
except Exception as e:
    st.error("Dataset could not be loaded. Put Mall_Customers.csv inside the data folder. Details: " + str(e))
    st.stop()

required = ["Annual Income (k$)", "Spending Score (1-100)"]
if not all(c in df.columns for c in required):
    st.error("Dataset columns do not match the expected Mall Customers dataset.")
    st.stop()

df = df.drop_duplicates().copy()
df[required] = df[required].apply(pd.to_numeric, errors="coerce")
df = df.dropna(subset=required)

st.sidebar.header("Model settings")
k = st.sidebar.slider("Number of customer groups (K)", 2, 8, 5)
features = df[required]
scaler = StandardScaler()
scaled = scaler.fit_transform(features)
model = KMeans(n_clusters=k, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(scaled)
score = silhouette_score(scaled, df["Cluster"]) if k < len(df) else 0

c1, c2, c3 = st.columns(3)
c1.metric("Total customers", f"{len(df)}")
c2.metric("Number of groups", f"{k}")
c3.metric("Silhouette score", f"{score:.3f}")

st.subheader("Customer groups")
fig, ax = plt.subplots()
scatter = ax.scatter(df[required[0]], df[required[1]], c=df["Cluster"], cmap="viridis", s=55)
ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score (1-100)")
ax.set_title("K-Means Customer Segments")
fig.colorbar(scatter, ax=ax, label="Cluster")
st.pyplot(fig)

st.subheader("Average profile of each group")
summary = df.groupby("Cluster")[required].mean().round(2)
st.dataframe(summary, use_container_width=True)

st.subheader("Customer records with group labels")
st.dataframe(df, use_container_width=True)

# Save a reusable model bundle when the user clicks.
if st.button("Save trained model"):
    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler, "features": required}, "models/kmeans_model.joblib")
    st.success("Model saved to models/kmeans_model.joblib")

csv = df.to_csv(index=False).encode("utf-8")
st.download_button("Download customers with cluster labels", csv, "segmented_customers.csv", "text/csv")
st.divider()

st.header("🔍 New Customer Prediction")
st.write("Enter the details of a new customer to predict their customer group.")

income = st.number_input(
    "Annual Income (k$)",
    min_value=0.0,
    max_value=200.0,
    value=50.0
)

spending = st.number_input(
    "Spending Score (1-100)",
    min_value=1.0,
    max_value=100.0,
    value=50.0
)

if st.button("Predict Customer Group"):
    new_customer = pd.DataFrame(
        [[income, spending]],
        columns=required
    )

    new_scaled = scaler.transform(new_customer)
    prediction = model.predict(new_scaled)[0]

    st.success(f"This customer belongs to Cluster {prediction}")
st.caption("Educational demonstration. Clusters are patterns in this dataset, not fixed labels for real people.")