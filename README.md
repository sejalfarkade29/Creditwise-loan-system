# 💳 Credit Wise – Loan Approval Prediction System

![Python](https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge\&logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-black?style=for-the-badge\&logo=pandas)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange?style=for-the-badge\&logo=scikitlearn)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge\&logo=jupyter)

## 📌 Project Overview

**Credit Wise** is a Machine Learning project that predicts whether a loan application is likely to be approved based on an applicant's financial and personal details.

The project demonstrates a complete end-to-end Machine Learning workflow, including data preprocessing, exploratory data analysis (EDA), feature engineering, model training, evaluation, and comparison of multiple classification algorithms.

This project was developed to gain practical experience with supervised machine learning and understand how real-world data is prepared before building predictive models.

---

# 🎯 Project Objective

Financial institutions receive thousands of loan applications every day. Manually evaluating every application is time-consuming and prone to human error.

The objective of this project is to build a Machine Learning model that predicts whether a customer's loan application will be approved based on available applicant information.

---

# 📂 Dataset Features

The dataset contains information related to loan applicants, including financial and demographic details.

Some important features include:

* Applicant Income
* Co-applicant Income
* Credit Score
* Loan Amount
* Loan Term
* Debt-to-Income Ratio (DTI)
* Employment Status
* Marital Status
* Property Area
* Existing Loan History
* Loan Purpose
* Loan Approval Status (Target Variable)

---

# 🛠️ Technologies Used

* Python
* Jupyter Notebook
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

---

# 📊 Machine Learning Workflow

```
Dataset
   │
   ▼
Data Cleaning
   │
   ▼
Handling Missing Values
   │
   ▼
Exploratory Data Analysis (EDA)
   │
   ▼
Feature Encoding
   │
   ▼
Feature Engineering
   │
   ▼
Train-Test Split
   │
   ▼
Feature Scaling
   │
   ▼
Model Training
   │
   ▼
Model Evaluation
   │
   ▼
Model Comparison
```

---

# 🚀 Step 1 – Import Libraries

The required Python libraries are imported.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```

Additional libraries from Scikit-learn are used for preprocessing, feature engineering, model building, and evaluation.

---

# 📥 Step 2 – Load Dataset

The dataset is loaded into a Pandas DataFrame.

```python
df = pd.read_csv("loan_approval_data.csv")
```

After loading the dataset, the following operations are performed:

* Display first few rows
* Check dataset shape
* Check column names
* View data types
* Statistical summary
* Identify missing values

Functions used:

```python
head()
info()
describe()
isnull().sum()
```

---

# 🧹 Step 3 – Data Preprocessing

Real-world datasets often contain missing or incomplete values.

Missing values are handled using **SimpleImputer**.

### Numerical Features

Missing values are replaced using the **Mean**.

```python
SimpleImputer(strategy="mean")
```

### Categorical Features

Missing values are replaced using the **Most Frequent** value.

```python
SimpleImputer(strategy="most_frequent")
```

This ensures that no important records are removed from the dataset.

---

# 📈 Step 4 – Exploratory Data Analysis (EDA)

EDA helps understand the dataset before training the model.

The following visualizations are created:

### Loan Approval Distribution

Shows the balance between approved and rejected applications.

### Gender Distribution

Analyzes the gender distribution of applicants.

### Income Distribution

Histogram showing applicant and co-applicant incomes.

### Boxplots

Used to detect outliers in:

* Applicant Income
* Loan Amount
* Credit Score

### Credit Score Analysis

Shows how credit score impacts loan approval.

### Correlation Heatmap

Displays relationships between numerical features.

Purpose:

* Identify highly correlated features
* Understand feature relationships

---

# 🔤 Step 5 – Feature Encoding

Machine Learning models require numerical input.

Categorical variables are converted into numbers using:

## Label Encoding

Used for binary categorical columns.

Example:

```
Male → 1
Female → 0
```

## One-Hot Encoding

Used for columns containing multiple categories such as:

* Employment Status
* Property Area
* Loan Purpose
* Marital Status

This prevents introducing false ordinal relationships.

---

# ⚙️ Step 6 – Feature Engineering

New features are created to improve model performance.

### Debt-to-Income Ratio Square

```python
DTI_Ratio_sq = DTI_Ratio ** 2
```

Purpose:

Captures nonlinear relationships between debt and approval probability.

---

### Credit Score × Income

A combined feature created using:

```
Credit Score × Income
```

Purpose:

Applicants with strong credit scores and higher incomes generally have better approval chances.

Feature engineering helps improve predictive performance.

---

# ✂️ Step 7 – Train-Test Split

The dataset is divided into training and testing sets.

```python
train_test_split()
```

Typical split:

* 80% Training Data
* 20% Testing Data

Training data is used for learning patterns, while testing data evaluates model performance on unseen data.

---

# 📏 Step 8 – Feature Scaling

Features are standardized using:

```python
StandardScaler()
```

Benefits:

* Places all numerical features on the same scale
* Improves model performance
* Speeds up model convergence

Scaling is particularly useful for algorithms like Logistic Regression and K-Nearest Neighbors.

---

# 🤖 Step 9 – Model Training

Three classification algorithms are trained and evaluated.

## Logistic Regression

A simple linear classification algorithm suitable for binary classification problems.

**Advantages**

* Fast
* Easy to interpret
* Performs well on linearly separable data

---

## K-Nearest Neighbors (KNN)

Predicts the class of a sample based on its nearest neighbors.

**Advantages**

* Simple
* Works well for nonlinear data

**Disadvantages**

* Sensitive to feature scaling
* Computationally expensive for large datasets

---

## Gaussian Naive Bayes

A probabilistic classifier based on Bayes' Theorem.

**Advantages**

* Fast
* Efficient
* Performs well on smaller datasets

---

# 📊 Step 10 – Model Evaluation

Each model is evaluated using multiple performance metrics.

Evaluation metrics include:

* Accuracy
* Precision
* Confusion Matrix
* Classification Report

These metrics help determine which model performs best on unseen data.

---

# 🏆 Best Performing Model

Based on the notebook, **Gaussian Naive Bayes** achieved the best precision score among the trained models, making it the preferred model for this dataset.

---

# 📚 What I Learned

Through this project, I learned:

### Data Analysis

* Loading datasets using Pandas
* Understanding data types
* Handling missing values
* Exploring datasets

### Data Visualization

* Histograms
* Count plots
* Boxplots
* Correlation heatmaps

### Data Preprocessing

* Missing value imputation
* Label Encoding
* One-Hot Encoding
* Feature Scaling

### Feature Engineering

* Creating meaningful features
* Improving model performance

### Machine Learning

* Logistic Regression
* K-Nearest Neighbors
* Gaussian Naive Bayes

### Model Evaluation

* Accuracy
* Precision
* Confusion Matrix
* Classification Report
* Model Comparison

---

# 📁 Project Structure

```
Credit-Wise/
│
├── credit_wise.ipynb
├── loan_approval_data.csv
├── README.md
├── requirements.txt
└── images/
```

---

# 🔮 Future Improvements

* Hyperparameter tuning
* Cross-validation
* Random Forest Classifier
* XGBoost Classifier
* Model deployment using Streamlit or Flask
* Interactive dashboard
* SHAP or LIME for explainable AI

---

# ▶️ How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/your-username/Credit-Wise.git
```

2. Navigate to the project folder:

```bash
cd Credit-Wise
```

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Open the Jupyter Notebook:

```bash
jupyter notebook credit_wise.ipynb
```

5. Run all notebook cells sequentially.

---

# 📌 Conclusion

Credit Wise is an end-to-end Machine Learning project for predicting loan approval decisions. The project covers every major stage of the machine learning pipeline—from data preprocessing and exploratory analysis to feature engineering, model training, evaluation, and comparison. It provided practical experience in building predictive models and strengthened my understanding of how data preparation and algorithm selection affect overall model performance.

---

## 👨‍💻 Author

**Sejal**

B.Tech Computer Science Engineering Student

Learning Machine Learning, Data Science, and AI through hands-on projects.
