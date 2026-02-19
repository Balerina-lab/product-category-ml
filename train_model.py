import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def train_and_save_model():

    df = pd.read_csv("data/IMLP4_TASK_03-products.csv")
    df.columns = df.columns.str.strip()

    df = df[['Product Title', 'Category Label']].dropna()

    df['Category Label'] = df['Category Label'].replace({
        'CPU': 'CPUs',
        'Mobile Phone': 'Mobile Phones',
        'fridge': 'Fridges'
    })

    X = df['Product Title']
    y = df['Category Label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1,2),
            max_features=50000
        )),
        ("clf", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    joblib.dump(model, "models/product_category_model.pkl")

    print("Model sacuvan u models/product_category_model.pkl")

if __name__ == "__main__":
    train_and_save_model()
