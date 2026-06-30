# 📧 Spam Email Classification using Logistic Regression

![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## Overview

An end-to-end machine learning project that classifies emails as
**Spam** or **Not Spam** using **Logistic Regression** on the Spambase
dataset.

### Features

-   Data exploration
-   Stratified train/test split
-   Feature scaling with StandardScaler
-   Logistic Regression model
-   Accuracy, Precision, Recall, F1-score
-   Classification report
-   Confusion matrix visualization
-   ROC curve visualization

## Dataset

The Spambase dataset contains numerical features extracted from email
text.

    Class Label
  ------- ----------
        0 Not Spam
        1 Spam

## Tech Stack

-   Python
-   Pandas
-   Scikit-learn
-   Matplotlib
-   Seaborn

## Repository Structure

``` text
spam-email-classification-logistic-regression/
├── data/
│   └── spambase.csv
├── src/
│   └── spam_detection.py
├── images/
│   ├── confusion_matrix.png
│   └── roc_curve.png
├── requirements.txt
└── README.md
```

## Installation

``` bash
git clone https://github.com/your-username/spam-email-classification-logistic-regression.git
cd spam-email-classification-logistic-regression
pip install -r requirements.txt
```

## Usage

``` bash
python src/spam_detection.py
```

## Results

Typical performance:

  Metric          Value
  ----------- ---------
  Accuracy      92--94%
  Precision     91--95%
  Recall        89--93%
  F1-Score      91--94%

## Sample Outputs

### Confusion Matrix

> Add a screenshot at `images/confusion_matrix.png`.

### ROC Curve

> Add a screenshot at `images/roc_curve.png`.

## Future Improvements

-   Compare with Naive Bayes, Random Forest, SVM, and XGBoost.
-   Hyperparameter tuning.
-   Save trained model with Joblib.
-   Deploy with Streamlit.

## Author

**Marina Youssef Gouda**

Aspiring Data Scientist \| Machine Learning Enthusiast
