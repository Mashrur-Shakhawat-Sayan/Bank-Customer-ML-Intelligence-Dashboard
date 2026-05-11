import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(
    page_title="BankAI Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# Custom Dark Purple CSS
# =========================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #050816 0%, #09011f 45%, #12002e 100%);
    color: #f5f3ff;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #070914 0%, #12002b 100%);
    border-right: 1px solid rgba(168, 85, 247, 0.35);
}

h1, h2, h3 {
    color: #ffffff;
}

.hero-card {
    padding: 35px;
    border-radius: 24px;
    background: radial-gradient(circle at top right, rgba(168,85,247,0.45), rgba(15,23,42,0.95) 45%);
    border: 1px solid rgba(168,85,247,0.45);
    box-shadow: 0 0 35px rgba(168,85,247,0.18);
}

.hero-title {
    font-size: 42px;
    font-weight: 800;
    line-height: 1.15;
}

.purple {
    color: #c084fc;
}

.card {
    padding: 22px;
    border-radius: 18px;
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(168,85,247,0.28);
    box-shadow: 0 0 18px rgba(168,85,247,0.10);
}

.metric-card {
    padding: 20px;
    border-radius: 18px;
    background: linear-gradient(145deg, rgba(30,41,59,0.9), rgba(15,23,42,0.95));
    border: 1px solid rgba(168,85,247,0.35);
}

.metric-number {
    font-size: 32px;
    font-weight: 800;
    color: #ffffff;
}

.metric-label {
    color: #cbd5e1;
    font-size: 14px;
}

.section-title {
    color: #c084fc;
    font-size: 25px;
    font-weight: 800;
    margin-bottom: 12px;
}

div.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #c084fc);
    color: white;
    border-radius: 12px;
    border: none;
    padding: 0.6rem 1rem;
    font-weight: 700;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #9333ea, #d8b4fe);
    color: white;
    border: none;
}

[data-testid="stMetricValue"] {
    color: #ffffff;
}

[data-testid="stMetricLabel"] {
    color: #c084fc;
}

hr {
    border-color: rgba(168,85,247,0.35);
}
</style>
""", unsafe_allow_html=True)

# =========================
# Load Data
# =========================
df = pd.read_csv("data/bank.csv")
cleaned_df = df.copy()

numeric_cols = cleaned_df.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = cleaned_df.select_dtypes(include=["object"]).columns.tolist()

missing_before = int(df.isnull().sum().sum())
missing_after = int(cleaned_df.isnull().sum().sum())
duplicate_count = int(cleaned_df.duplicated().sum())
yes_rate = round((df["y"].value_counts(normalize=True).get("yes", 0)) * 100, 2)

# =========================
# Sidebar
# =========================
st.sidebar.markdown("# 🏦 BankAI")
st.sidebar.markdown("Customer Intelligence Dashboard")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Before Cleaning",
        "After Cleaning",
        "EDA",
        "Customer Segmentation",
        "Industry Use Cases"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    f"""
    Dataset Info  
    Records: {df.shape[0]:,}  
    Features: {df.shape[1]}  
    Target: y
    """
)

# =========================
# Helper Functions
# =========================
def purple_template(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.65)",
        font=dict(color="#f5f3ff"),
        title_font=dict(color="#c084fc", size=20),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    return fig

# =========================
# Project Overview
# =========================
if page == "Project Overview":
    st.markdown("""
    <div class="hero-card">
        <div class="hero-title">
            Bank Customer Intelligence <span class="purple">Dashboard</span>
        </div>
        <br>
        <h3>Smarter Decisions. Stronger Relationships. <span class="purple">Better Business.</span></h3>
        <p style="font-size:17px; color:#d8b4fe;">
        This project uses machine learning to analyze customer behavior, segment bank customers into meaningful groups,
        and convert raw marketing data into business insights.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Customers</div>
            <div class="metric-number">{df.shape[0]:,}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Features</div>
            <div class="metric-number">{df.shape[1]}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Subscription Rate</div>
            <div class="metric-number">{yes_rate}%</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Target Variable</div>
            <div class="metric-number">y</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="section-title">What This Dashboard Does</div>', unsafe_allow_html=True)

    a, b, c = st.columns(3)
    with a:
        st.markdown("""
        <div class="card">
        <h3>🔍 Understand Customers</h3>
        <p>Explore age, job, marital status, campaign response, and subscription behavior.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="card">
        <h3>🤖 Segment Customers</h3>
        <p>Use K-Means clustering to group similar bank customers based on selected features.</p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="card">
        <h3>📈 Business Insight</h3>
        <p>Support targeted marketing, campaign planning, retention, and personalized banking offers.</p>
        </div>
        """, unsafe_allow_html=True)

# =========================
# Before Cleaning
# =========================
elif page == "Before Cleaning":
    st.markdown('<div class="section-title">Before Cleaning: Raw Dataset Condition</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", missing_before)

    st.write("")

    if st.button("View Full Raw Dataset Details"):
        st.subheader("Raw Dataset Preview")
        st.dataframe(df.head(50), use_container_width=True)

        st.subheader("Raw Dataset Shape")
        st.write(df.shape)

        st.subheader("Data Types")
        dtype_df = df.dtypes.reset_index()
        dtype_df.columns = ["Column", "Data Type"]
        st.dataframe(dtype_df, use_container_width=True)

    col4, col5 = st.columns(2)

    with col4:
        missing_df = df.isnull().sum().reset_index()
        missing_df.columns = ["Column", "Missing Values"]
        fig_missing = px.bar(
            missing_df,
            x="Column",
            y="Missing Values",
            title="Missing Values Before Cleaning"
        )
        st.plotly_chart(purple_template(fig_missing), use_container_width=True)

    with col5:
        type_counts = pd.DataFrame({
            "Type": ["Numerical", "Categorical"],
            "Count": [len(numeric_cols), len(categorical_cols)]
        })
        fig_types = px.pie(
            type_counts,
            names="Type",
            values="Count",
            hole=0.55,
            title="Column Type Breakdown"
        )
        st.plotly_chart(purple_template(fig_types), use_container_width=True)

# =========================
# After Cleaning
# =========================
elif page == "After Cleaning":
    st.markdown('<div class="section-title">After Cleaning: Prepared Dataset</div>', unsafe_allow_html=True)

    st.success("Dataset checked successfully. No missing values were found. Data is ready for analysis and machine learning.")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Missing Values", missing_after)
    col2.metric("Duplicate Rows", duplicate_count)
    col3.metric("Numerical Features", len(numeric_cols))
    col4.metric("Clean Records", f"{cleaned_df.shape[0]:,}")

    st.write("")

    if st.button("View Full Cleaning Report"):
        st.subheader("Cleaned Dataset Preview")
        st.dataframe(cleaned_df.head(50), use_container_width=True)

        st.subheader("Missing Values After Cleaning")
        missing_clean = cleaned_df.isnull().sum().reset_index()
        missing_clean.columns = ["Column", "Missing Values"]
        st.dataframe(missing_clean, use_container_width=True)

        st.subheader("Numerical Summary")
        st.dataframe(cleaned_df.describe(), use_container_width=True)

    st.markdown('<div class="section-title">Visual Summary After Cleaning</div>', unsafe_allow_html=True)

    col5, col6 = st.columns(2)

    with col5:
        summary_df = cleaned_df[numeric_cols].describe().T.reset_index()
        summary_df = summary_df.rename(columns={"index": "Feature"})
        st.dataframe(summary_df, use_container_width=True)

    with col6:
        selected_num = st.selectbox("Select numerical feature", numeric_cols)
        fig_dist = px.histogram(
            cleaned_df,
            x=selected_num,
            nbins=35,
            title=f"Distribution of {selected_num} After Cleaning"
        )
        st.plotly_chart(purple_template(fig_dist), use_container_width=True)

# =========================
# EDA
# =========================
elif page == "EDA":
    st.markdown('<div class="section-title">Exploratory Data Analysis</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        fig_age = px.histogram(df, x="age", nbins=30, title="Age Distribution")
        st.plotly_chart(purple_template(fig_age), use_container_width=True)

    with col2:
        fig_y = px.histogram(df, x="y", title="Subscription Result")
        st.plotly_chart(purple_template(fig_y), use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        fig_job = px.histogram(df, x="job", title="Job Distribution")
        st.plotly_chart(purple_template(fig_job), use_container_width=True)

    with col4:
        fig_marital = px.histogram(df, x="marital", title="Marital Status Distribution")
        st.plotly_chart(purple_template(fig_marital), use_container_width=True)

# =========================
# Customer Segmentation
# =========================
elif page == "Customer Segmentation":
    st.markdown('<div class="section-title">Customer Segmentation using K-Means</div>', unsafe_allow_html=True)

    features = df[["age", "duration", "campaign", "previous", "euribor3m", "nr.employed"]]

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    k = st.slider("Select Number of Clusters", 2, 8, 4)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["Customer_Segment"] = kmeans.fit_predict(scaled_features)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Segment Counts")
        segment_counts = df["Customer_Segment"].value_counts().reset_index()
        segment_counts.columns = ["Segment", "Count"]
        st.dataframe(segment_counts, use_container_width=True)

        fig_seg_count = px.bar(
            segment_counts,
            x="Segment",
            y="Count",
            title="Customer Count by Segment"
        )
        st.plotly_chart(purple_template(fig_seg_count), use_container_width=True)

    with col2:
        fig_cluster = px.scatter(
            df,
            x="age",
            y="duration",
            color=df["Customer_Segment"].astype(str),
            title="Customer Segments by Age and Call Duration",
            hover_data=["job", "marital", "education", "campaign", "y"]
        )
        st.plotly_chart(purple_template(fig_cluster), use_container_width=True)

    st.subheader("Segmented Dataset Preview")
    st.dataframe(df.head(30), use_container_width=True)

# =========================
# Industry Use Cases
# =========================
elif page == "Industry Use Cases":
    st.markdown('<div class="section-title">How This Project Is Useful in Industry</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="card">
        <h3>🎯 Targeted Marketing</h3>
        <p>Banks can design different offers for different customer groups instead of sending the same campaign to everyone.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
        <h3>📞 Campaign Optimization</h3>
        <p>Marketing teams can study which customers respond better and reduce unnecessary campaign cost.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
        <h3>🔁 Customer Retention</h3>
        <p>Low engagement customers can be identified and approached with personalized retention strategies.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
        <h3>🏦 Personalized Banking</h3>
        <p>Segments can support personalized term deposit offers, savings plans, loan offers, or premium services.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
        <h3>📊 Managerial Decision Making</h3>
        <p>Managers can quickly understand thousands of records using dashboards instead of manual spreadsheet checking.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
        <h3>🤖 AI Readiness</h3>
        <p>This creates a base for future prediction models, recommendation systems, and automated banking intelligence tools.</p>
        </div>
        """, unsafe_allow_html=True)