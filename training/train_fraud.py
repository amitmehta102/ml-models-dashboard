import os
import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def train_and_save():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(base_dir, "Credit Card Detection", "creditcard.csv")
    model_dir = os.path.join(base_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    
    print("Loading data...")
    df = pd.read_csv(data_path)
    
    print("Scaling features...")
    amount_mean = df['Amount'].mean()
    amount_std = df['Amount'].std()
    time_mean = df['Time'].mean()
    time_std = df['Time'].std()
    
    df['Amount_Scaled'] = (df['Amount'] - amount_mean) / amount_std
    df['Time_Scaled'] = (df['Time'] - time_mean) / time_std
    df.drop(['Amount', 'Time'], axis=1, inplace=True)
    
    X = df.drop('Class', axis=1)
    y = df['Class']
    feature_columns = X.columns.tolist()
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Applying SMOTE...")
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    
    print("Training XGBoost model...")
    model = XGBClassifier(
        n_estimators=100, 
        max_depth=6, 
        learning_rate=0.1, 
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
        'scaling_stats': {
            'amount_mean': float(amount_mean),
            'amount_std': float(amount_std),
            'time_mean': float(time_mean),
            'time_std': float(time_std)
        },
        'evaluation': {
            'report': report,
            'cm': cm,
            'auc': float(auc)
        }
    }
    
    joblib.dump(artifacts, os.path.join(model_dir, "fraud_artifacts.pkl"))
    print("Model and artifacts saved successfully to models/fraud_artifacts.pkl")

if __name__ == "__main__":
    train_and_save()
