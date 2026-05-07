import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Streamlit App
st.set_page_config(page_title="AI vs Human Code Analysis", layout="wide")
st.title("AI vs Human Code Dataset Analysis")

# Load CSV directly
df = pd.read_csv("cleanData.csv")

st.subheader("Raw Data")
st.dataframe(df.head(10))

st.subheader("Dataset Info")
import io

st.subheader("Dataset Info")
buffer = io.StringIO()
df.info(buf=buffer)
s = buffer.getvalue()
st.text(s)


st.subheader("Summary Statistics")
st.dataframe(df.describe())

# Data cleaning
st.subheader("Data Cleaning")
df["ai_confidence_score"] = pd.to_numeric(df["ai_confidence_score"], errors="coerce")
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
st.success("Data cleaned successfully!")
st.dataframe(df.head())

# Download cleaned data
st.subheader("Download Cleaned Data")
csv = df.to_csv(index=False).encode('utf-8')
st.download_button(label="Download CSV", data=csv, file_name="cleanData.csv", mime="text/csv")

# Analysis Plots
st.subheader("Plots & Analysis")
sample_df = df.sample(frac=0.3, random_state=1)

# Functionality Score vs Code Type
st.write("### Functionality Score vs Code Type")
fig, ax = plt.subplots()
sample_df.groupby("code_type")["functionality_score"].mean().plot(kind='bar', ax=ax, color='red')
ax.set_ylabel("Functionality Score")
ax.set_xlabel("Code Type")
st.pyplot(fig)

# Memory Usage vs Code Type
st.write("### Memory Usage vs Code Type")
fig, ax = plt.subplots()
sample_df.groupby("code_type")["memory_usage"].mean().plot(kind='bar', ax=ax, color='green')
ax.set_ylabel("Memory Usage")
ax.set_xlabel("Code Type")
st.pyplot(fig)

# Readability vs Functionality
st.write("### Readability Score vs Functionality Score")
fig, ax = plt.subplots()
ax.scatter(df["readability_score"], df["functionality_score"], color='red')
ax.set_xlabel("Readability Score")
ax.set_ylabel("Functionality Score")
st.pyplot(fig)

# Correlation Heatmap
st.write("### Correlation Heatmap")
df_numeric = df.select_dtypes(include='number')
corr = df_numeric.corr()
fig, ax = plt.subplots()
cax = ax.matshow(corr, cmap='coolwarm')
fig.colorbar(cax)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
plt.yticks(range(len(corr.columns)), corr.columns)
st.pyplot(fig)
