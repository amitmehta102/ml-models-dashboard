import os
import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def train_and_save():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(base_dir, "customerchurnprediction", "employee_attrition.csv")
    model_dir = os.path.join(base_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    
    print("Loading data...")
    df = pd.read_csv(data_path)
    
    df.drop(['EmployeeNumber','Over18','StandardHours','EmployeeCount'], axis=1, inplace=True)
    
    if 'Attrition' in df.columns:
        df['Churn'] = df['Attrition'].map({'Yes':1, 'No':0})
        df.drop('Attrition', axis=1, inplace=True)
    elif 'Churn' in df.columns:
        df['Churn'] = df['Churn'].map({'Yes':1, 'No':0})
    
    df = pd.get_dummies(df, drop_first=True)
    
    for col in df.columns:
        if df[col].dtype == 'bool':
            df[col] = df[col].astype(int)

    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    medians = X.median().to_dict()
    feature_columns = X.columns.tolist()
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Applying SMOTE...")
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    
    print("Training XGBoost model...")
    model = XGBClassifier(
        n_estimators=200, 
        max_depth=6, 
        learning_rate=0.05, 
        random_state=42, 
        n_jobs=-1
    )
    model.fit(X_train_res, y_train_res)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    
    print(f"ROC AUC: {auc:.4f}")
    
    artifacts = {
        'model': model,
        'feature_columns': feature_columns,
        'medians': medians,
        'evaluation': {
            'report': report,
            'cm': cm,
            'auc': float(auc)
        }
    }
    
    joblib.dump(artifacts, os.path.join(model_dir, "churn_artifacts.pkl"))
    print("Model and artifacts saved successfully to models/churn_artifacts.pkl")

if __name__ == "__main__":
    train_and_save()
