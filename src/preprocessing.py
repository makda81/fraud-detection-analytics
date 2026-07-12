import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE

def preprocess_fraud(df, target='class', test_size=0.2, random_state=42):
    os.makedirs('models', exist_ok=True)
    cat_cols = ['source','browser','sex','country']
    num_cols = ['purchase_value','age','time_since_signup','hour_of_day','day_of_week','velocity']
    X = df[num_cols + cat_cols]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ])
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    smote = SMOTE(random_state=random_state)
    X_train_res, y_train_res = smote.fit_resample(X_train_processed, y_train)
    joblib.dump(preprocessor, 'models/preprocessor_fraud.pkl')
    return X_train_res, y_train_res, X_test_processed, y_test

def preprocess_credit(df, target='Class', test_size=0.2, random_state=42):
    os.makedirs('models', exist_ok=True)
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
    scaler = StandardScaler()
    X_train[['Amount','Time']] = scaler.fit_transform(X_train[['Amount','Time']])
    X_test[['Amount','Time']] = scaler.transform(X_test[['Amount','Time']])
    smote = SMOTE(random_state=random_state)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    joblib.dump(scaler, 'models/scaler_credit.pkl')
    return X_train_res, y_train_res, X_test, y_test