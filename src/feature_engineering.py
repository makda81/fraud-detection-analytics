import pandas as pd

def engineer_fraud_features(df):
    df['signup_time'] = pd.to_datetime(df['signup_time'])
    df['purchase_time'] = pd.to_datetime(df['purchase_time'])
    df['time_since_signup'] = (df['purchase_time'] - df['signup_time']).dt.total_seconds() / 3600
    df['hour_of_day'] = df['purchase_time'].dt.hour
    df['day_of_week'] = df['purchase_time'].dt.dayofweek
    df['purchase_hour'] = df['purchase_time'].dt.floor('h')
    velocity = df.groupby(['user_id','purchase_hour']).size().reset_index(name='velocity')
    df = df.merge(velocity, on=['user_id','purchase_hour'], how='left')
    df['velocity'] = df['velocity'].fillna(0)
    df.drop(['ip_address','signup_time','purchase_time','purchase_hour','user_id','device_id'], axis=1, inplace=True, errors='ignore')
    return df