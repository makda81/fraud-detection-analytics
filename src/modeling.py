import joblib, os
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score

def train_and_evaluate(X_train, y_train, X_test, y_test, model_type='xgb'):
    if model_type == 'lr':
        model = LogisticRegression(max_iter=1000, random_state=42)
    else:
        scale_pos = len(y_train[y_train==0]) / len(y_train[y_train==1])
        model = XGBClassifier(n_estimators=100, max_depth=6, scale_pos_weight=scale_pos, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, {'precision': precision_score(y_test, y_pred), 'recall': recall_score(y_test, y_pred), 'f1': f1_score(y_test, y_pred), 'auc_pr': average_precision_score(y_test, y_pred)}

def train_all_models_fraud(X_train, y_train, X_test, y_test):
    os.makedirs('models', exist_ok=True)
    lr_model, lr_metrics = train_and_evaluate(X_train, y_train, X_test, y_test, 'lr')
    joblib.dump(lr_model, 'models/lr_fraud.pkl')
    xgb_model, xgb_metrics = train_and_evaluate(X_train, y_train, X_test, y_test, 'xgb')
    joblib.dump(xgb_model, 'models/xgb_fraud.pkl')
    return {'Logistic Regression': lr_metrics, 'XGBoost': xgb_metrics}