import pandas as pd

def ip_to_int(ip):
    try:
        if pd.isna(ip): return 0
        ip = str(ip).strip()
        parts = ip.split('.')
        if len(parts) != 4: return 0
        return (int(parts[0]) << 24) + (int(parts[1]) << 16) + (int(parts[2]) << 8) + int(parts[3])
    except:
        return 0

def add_country_to_fraud(df, ip_range):
    df['ip_int'] = df['ip_address'].astype(float).astype(int)
    ip_range_sorted = ip_range.sort_values('lower_bound_ip_address')
    df_sorted = df.sort_values('ip_int')
    merged = pd.merge_asof(df_sorted, ip_range_sorted, left_on='ip_int', right_on='lower_bound_ip_address', direction='forward')
    merged = merged[merged['ip_int'] <= merged['upper_bound_ip_address']]
    return merged[['user_id','signup_time','purchase_time','purchase_value','device_id','source','browser','sex','age','ip_address','class','country']]