import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import urllib.request
from io import StringIO

def train_and_save():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_dir = os.path.join(base_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    
    data_url = "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"
    
    print("Downloading dataset...")
    response = urllib.request.urlopen(data_url)
    csv_data = response.read().decode('utf-8')
    df = pd.read_csv(StringIO(csv_data))
    
    print("Processing data...")
    X = df['text'].fillna('')
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
    
    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print("Training Logistic Regression...")
    model = LogisticRegression(random_state=42, max_iter=200)
    model.fit(X_train_vec, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    
    artifacts = {
        'model': model,
        'vectorizer': vectorizer,
        'accuracy': float(acc)
    }
    
    joblib.dump(artifacts, os.path.join(model_dir, "fakenews_artifacts.pkl"))
    print("Model and artifacts saved successfully to models/fakenews_artifacts.pkl")

if __name__ == "__main__":
    train_and_save()
