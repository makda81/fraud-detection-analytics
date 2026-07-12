import sys, logging, os
from data_loader import load_fraud_data, load_ip_range
from geolocation import add_country_to_fraud
from feature_engineering import engineer_fraud_features
from preprocessing import preprocess_fraud
from modeling import train_all_models_fraud
from explainability import generate_fraud_shap_plots

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_fraud_pipeline():
    logger.info("Loading data...")
    df = load_fraud_data('data/raw/Fraud_Data.csv')
    ip = load_ip_range('data/raw/IpAddress_to_Country.csv')
    df = add_country_to_fraud(df, ip)
    df = engineer_fraud_features(df)
    X_train, y_train, X_test, y_test = preprocess_fraud(df)
    results = train_all_models_fraud(X_train, y_train, X_test, y_test)
    logger.info(f"Fraud results: {results}")
    generate_fraud_shap_plots(X_test, y_test, 'models/preprocessor_fraud.pkl', 'models/xgb_fraud.pkl')
    logger.info("Fraud pipeline complete.")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == 'fraud':
        run_fraud_pipeline()
    else:
        print("Usage: python src/pipeline.py fraud")