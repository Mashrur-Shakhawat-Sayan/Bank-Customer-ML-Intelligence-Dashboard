# Bank Customer ML Intelligence Dashboard

An interactive Machine Learning dashboard for customer analytics, segmentation, and business intelligence using the Bank Marketing Dataset. This project combines Exploratory Data Analysis (EDA), data visualization, and K-Means Clustering to uncover hidden customer segments and provide valuable insights that can support data-driven banking and marketing strategies.

---

## Overview

Banks collect large volumes of customer data every day. Analyzing this information can reveal valuable insights into customer demographics, behavior, and campaign performance.

This project demonstrates how Machine Learning can be used to:

- Analyze customer demographics
- Explore banking campaign data
- Discover hidden customer groups
- Visualize customer behavior
- Segment customers using K-Means Clustering
- Support business intelligence and targeted marketing

---

## Features

- Interactive customer analytics dashboard
- Exploratory Data Analysis (EDA)
- Customer demographic visualization
- Customer behavior analysis
- Subscription trend analysis
- K-Means customer segmentation
- Elbow Method for selecting the optimal number of clusters
- Trained Machine Learning model
- Modular project structure for future expansion

---

# Dashboard Insights

## Customer Segmentation

| Customer Segments | Optimal Clusters (Elbow Method) |
|-------------------|---------------------------------|
| ![](images/customer_segments.png) | ![](images/elbow_method.png) |

---

## Customer Demographics

| Age Distribution | Job Distribution |
|------------------|------------------|
| ![](images/age_distribution.png) | ![](images/job_distribution.png) |

---

## Customer Behavior

| Marital Status | Subscription Distribution |
|----------------|---------------------------|
| ![](images/marital_distribution.png) | ![](images/subscription_distribution.png) |

---

## Dataset

This project uses the **Bank Marketing Dataset**, one of the most widely used datasets for customer analytics and machine learning.

The dataset contains customer demographic information, marketing campaign details, and banking-related attributes.

### Sample Features

- Age
- Job
- Marital Status
- Education
- Housing Loan
- Personal Loan
- Contact Type
- Campaign Information
- Previous Campaign Outcome
- Subscription Result

---

## Machine Learning Workflow

```text
Bank Marketing Dataset
          │
          ▼
Data Cleaning & Preprocessing
          │
          ▼
Exploratory Data Analysis
          │
          ▼
Feature Scaling
          │
          ▼
Elbow Method
          │
          ▼
K-Means Clustering
          │
          ▼
Customer Segmentation
          │
          ▼
Business Insights
```

---

## Technologies Used

| Category | Technologies |
|----------|--------------|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Storage | Joblib |
| Dashboard | Streamlit |

---

## Project Structure

```text
Bank-Customer-ML-Intelligence-Dashboard
│
├── data/
│   └── Bank Marketing Dataset
│
├── images/
│   ├── age_distribution.png
│   ├── customer_segments.png
│   ├── elbow_method.png
│   ├── job_distribution.png
│   ├── marital_distribution.png
│   └── subscription_distribution.png
│
├── models/
│   └── Trained K-Means Model
│
├── src/
│   └── Source Code
│
├── app.py
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/Mashrur-Shakhawat-Sayan/Bank-Customer-ML-Intelligence-Dashboard.git
```

Navigate into the project directory

```bash
cd Bank-Customer-ML-Intelligence-Dashboard
```

Install the required dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Dashboard

Launch the Streamlit application

```bash
streamlit run app.py
```

The dashboard will automatically open in your web browser.

---

## Project Outputs

The project generates:

- Customer demographic analysis
- Customer behavior insights
- Customer segmentation visualization
- Elbow Method graph
- Clustered customer groups
- Trained K-Means clustering model
- Business intelligence visualizations

---

## Business Applications

This project demonstrates how Machine Learning can support banking organizations by enabling:

- Customer segmentation
- Targeted marketing campaigns
- Customer profiling
- Marketing strategy optimization
- Customer analytics
- Business intelligence
- Campaign performance analysis

---

## Future Improvements

Potential enhancements include:

- Customer churn prediction
- Loan approval prediction
- Customer lifetime value estimation
- Interactive dashboard filtering
- Real-time customer analytics
- Additional clustering algorithms such as DBSCAN and Hierarchical Clustering
- Cloud deployment
- Model comparison dashboard

---

## Author

**Mashrur Shakhawat Sayan**

Machine Learning • Artificial Intelligence • Data Science

GitHub:
https://github.com/Mashrur-Shakhawat-Sayan

LinkedIn:
https://www.linkedin.com/in/mashrur-shakhawat-0b628127a/

---

## License

This project is intended for educational, research, and portfolio purposes.

Feel free to fork the repository, explore the implementation, and contribute improvements through pull requests.
