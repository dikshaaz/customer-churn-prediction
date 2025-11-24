Customer Churn Prediction Using Machine Learning

This project predicts whether a telecom customer is likely to churn using machine learning techniques.
Multiple models were trained and evaluated, and the best-performing model was selected based on performance metrics.

 Project Overview

Customer churn prediction helps companies identify customers who are likely to leave and take preventive actions.
This project follows a complete machine learning workflow:

- Data collection
- Data cleaning & preprocessing
- Model training
- Model comparison
- Best model selection
- Model saving 


Dataset

Source: Kaggle (Telecom Customer Churn dataset)
Total Rows: ~7,000+
Target Feature: Churn (Yes/No)
The dataset includes demographic data, service type, tenure, payment method, billing, and more.


Technologies Used

Component	Tools
Language	Python
ML Models	Logistic Regression, Decision Tree, Random Forest
Libraries	Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib


Workflow

1️ Data Cleaning & Preprocessing
-Removing duplicates & missing values
-Encoding categorical features using One-Hot Encoding
-Scaling numerical columns using StandardScaler

2️ Model Training
-Three ML models were trained and tested:
-Logistic Regression
-Decision Tree Classifier
-Random Forest Classifier


3 Model Evaluation
-Models were compared using:
Accuracy
Precision
Recall
F1-Score
Confusion Matrix
ROC-AUC Score

Model Comparison Results
 Based on the evaluation metrics, Logistic Regression performed the best and was selected as the final model.



 Model Saving

The final model was saved using Joblib:
churn_model.pkl

This allows the model to be reused without retraining.


Dataset

The dataset used for model training and forecasting is publicly available.

Dataset Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

 Note: The dataset is not included in this repository due to file size restrictions.  
 To run this project, please download the dataset from Kaggle and place it inside the /dataset directory.