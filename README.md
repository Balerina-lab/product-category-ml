# Product Category Prediction from Product Title

## Overview

This project builds a Machine Learning model that predicts a product category using only the product title.  
It is a multi-class text classification problem solved using TF-IDF vectorization and classical ML algorithms.

---

## Dataset

- Source file: `data/IMLP4_TASK_03-products.csv`
- Feature column: `Product Title`
- Target column: `Category Label`
- Initial size: 35,311 rows
- After cleaning: 35,096 rows
- Final number of categories: 10

---

## Data Cleaning & Preprocessing

### 1. Missing values
Rows with missing:
- Product Title
- Category Label  
were removed.

### 2. Label standardization

Some categories had inconsistent naming:

| Original | Standardized |
|----------|-------------|
| CPU | CPUs |
| Mobile Phone | Mobile Phones |
| fridge | Fridges |

After standardization: **10 clean categories**

---

## Models Used

Two models were trained and compared:

### 1️⃣ TF-IDF + Logistic Regression (Final Model)
- ngram_range=(1,2)
- max_features=50,000
- Stratified 80/20 train-test split

Accuracy: **~0.96**

### 2️⃣ TF-IDF + Multinomial Naive Bayes
Accuracy: **~0.95**

Logistic Regression was selected as the final model due to slightly better accuracy and more stable per-class performance.

---

## Evaluation

Metrics used:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Final Logistic Regression accuracy:
~0.9607
Weighted F1-score:
~0.96

## Project Structure

product-category-ml/
├── data/
│ └── IMLP4_TASK_03-products.csv
├── notebooks/
│ └── 01_eda_and_cleaning.ipynb
├── models/
│ └── product_category_model.pkl
├── train_model.py
├── predict_category.py
├── requirements.txt
└── README.md

## Installation
Clone the repository:
git clone https://github.com/Balerina-lab/product-category-ml.git

cd product-category-ml

Create virtual environment:
python -m venv venv
venv\Scripts\activate # Windows

Install dependencies:
pip install -r requirements.txt


---

## Train the Model
python train_model.py


Model will be saved to:models/product_category_model.pkl


---

## Predict Product Category

Run interactive prediction:
python predict_category.py


Example:

iphone 7 32gb gold
Predikovana kategorija: Mobile Phones

bosch wap28390gb 8kg 1400 spin
Predikovana kategorija: Washing Machines



---

## Notebook

The notebook `01_eda_and_cleaning.ipynb` contains:

- Data exploration
- Missing value analysis
- Label distribution analysis
- Label standardization
- Model training
- Evaluation
- Confusion matrix visualization

---

## Conclusion

The final model achieves approximately **96% accuracy** on unseen test data and performs well across all product categories.

This project demonstrates:

- Text preprocessing
- TF-IDF feature engineering
- Multi-class classification
- Model comparison
- Model serialization
- CLI deployment
