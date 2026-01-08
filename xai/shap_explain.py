import matplotlib
matplotlib.use('Agg')
import shap
import matplotlib.pyplot as plt

def shap_explanation(model, X_train, X_test):
    explainer = shap.KernelExplainer(model.predict_proba, X_train[:100])
    shap_values = explainer.shap_values(X_test[:10])
    shap.summary_plot(shap_values, X_test[:10], show=False)
    plt.savefig("shap_explanation.png")
    plt.close()
    print("SHAP explanation saved to shap_explanation.png")
