import pandas as pd

def load_fraud_data(filepath):
    df = pd.read_csv(filepath)
    df = df.dropna(subset=['class', 'purchase_value', 'age'])
    if 'sex' in df.columns:
        df['sex'] = df['sex'].fillna(df['sex'].mode()[0])
    return df.drop_duplicates()

def load_credit_data(filepath):
    return pd.read_csv(filepath).drop_duplicates()

def load_ip_range(filepath):
    df = pd.read_csv(filepath)
    df.columns = ['lower_bound_ip_address', 'upper_bound_ip_address', 'country']
    df['lower_bound_ip_address'] = df['lower_bound_ip_address'].astype(int)
    df['upper_bound_ip_address'] = df['upper_bound_ip_address'].astype(int)
    return df