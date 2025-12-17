import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage

st.set_page_config(page_title="Mall Customer Hierarchical Clustering")

st.title("🛍️ Mall Customer Hierarchical Clustering")

# Upload CSV
uploaded_file = st.file_uploader("Upload Mall Customer CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # Encode categorical columns
    df['Gender_Code'] = df['Gender_Code'].map({'Female': 0, 'Male': 1})
    df['Region'] = df['Region'].map({'Rural': 0, 'Urban': 1})

    # Select features
    features = st.multiselect(
        "Select features for clustering",
        ['Gender_Code', 'Region', 'Income', 'Spending'],
        default=['Income', 'Spending']
    )

    if len(features) >= 2:
        X = df[features]

        st.subheader("Dendrogram")
        linked = linkage(X, method='ward')

        fig, ax = plt.subplots(figsize=(8, 5))
        dendrogram(linked, ax=ax)
        ax.set_xlabel("Customers")
        ax.set_ylabel("Distance")

        st.pyplot(fig)
    else:
        st.warning("Please select at least 2 features.")
