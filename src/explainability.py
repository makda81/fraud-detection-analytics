import shap, numpy as np, matplotlib.pyplot as plt, joblib, os

def generate_fraud_shap_plots(X_test, y_test, preprocessor_path, model_path, output_dir='images/'):
    os.makedirs(output_dir, exist_ok=True)
    preprocessor = joblib.load(preprocessor_path)
    model = joblib.load(model_path)
    feature_names = preprocessor.get_feature_names_out()
    idx = np.random.choice(len(X_test), min(100, len(X_test)), replace=False)
    X_sample = X_test[idx]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    plt.figure(figsize=(10,8))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/shap_summary_fraud.png', bbox_inches='tight', dpi=300)
    plt.close()