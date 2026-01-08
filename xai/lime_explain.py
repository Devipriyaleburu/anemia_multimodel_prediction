from lime.lime_tabular import LimeTabularExplainer

def lime_explanation(model, X_train, X_test):
    explainer = LimeTabularExplainer(X_train, feature_names=[f"feature_{i}" for i in range(X_train.shape[1])], class_names=['class_0', 'class_1'], discretize_continuous=True)
    exp = explainer.explain_instance(X_test[0], model.predict_proba, num_features=10)
    exp.show_in_notebook()
