import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
@st.cache_data
def load_data():
    return pd.read_csv("clustered_data.csv")

df = load_data()

kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")

st.title("Facebook Engagement Clustering Dashboard")

st.write("Clustered Dataset Preview")
st.dataframe(df.head())
st.subheader("K-Means Clusters (PCA View)")

fig, ax = plt.subplots()

scatter = ax.scatter(
    df["PCA1"],
    df["PCA2"],
    c=df["kmeans_cluster"],
    cmap="viridis"
)

ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")

st.pyplot(fig)
st.subheader("DBSCAN Clusters (-1 = Noise)")

fig, ax = plt.subplots()

scatter = ax.scatter(
    df["PCA1"],
    df["PCA2"],
    c=df["dbscan_cluster"],
    cmap="tab10"
)

ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")

st.pyplot(fig)



st.sidebar.header("Add New Post Engagement")

num_reactions = st.sidebar.number_input("Reactions", 0, 2000, 100)
num_comments = st.sidebar.number_input("Comments", 0, 2000, 10)
num_shares = st.sidebar.number_input("Shares", 0, 2000, 5)
num_likes = st.sidebar.number_input("Likes", 0, 2000, 80)
num_loves = st.sidebar.number_input("Loves", 0, 2000, 5)
num_wows = st.sidebar.number_input("Wows", 0, 500, 0)
num_hahas = st.sidebar.number_input("Hahas", 0, 500, 0)
num_sads = st.sidebar.number_input("Sads", 0, 500, 0)
num_angrys = st.sidebar.number_input("Angrys", 0, 500, 0)

status_type = st.sidebar.selectbox("Post Type", ["photo", "video"])


new_data = pd.DataFrame([{
    "status_type": 0 if status_type == "photo" else 1,
    "num_reactions": num_reactions,
    "num_comments": num_comments,
    "num_shares": num_shares,
    "num_likes": num_likes,
    "num_loves": num_loves,
    "num_wows": num_wows,
    "num_hahas": num_hahas,
    "num_sads": num_sads,
    "num_angrys": num_angrys
}])


new_scaled = scaler.transform(new_data)
new_cluster = kmeans.predict(new_scaled)[0]

st.success(f"📌 K-Means Assigned Cluster: {new_cluster}")


new_pca = pca.transform(new_scaled)

st.subheader("Clustering with New Data Point")

fig, ax = plt.subplots()

# Existing points
ax.scatter(
    df["PCA1"],
    df["PCA2"],
    c=df["kmeans_cluster"],
    cmap="viridis",
    alpha=0.6
)

# New point
ax.scatter(
    new_pca[0, 0],
    new_pca[0, 1],
    color="red",
    s=200,
    marker="X",
    label="New Data"
)

ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")
ax.legend()

st.pyplot(fig)

st.subheader("DBSCAN Behavior")

st.info("""
DBSCAN does not support direct prediction.
To include a new data point, the model must be retrained.
This may change clusters or mark the new point as noise (-1).
""")

