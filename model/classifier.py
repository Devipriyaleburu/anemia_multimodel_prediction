import os
import pickle
import json
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score, f1_score

def train_classifier(X_train, X_test, y_train, y_test):
    """
    Train a Gradient Boosting classifier on the fused features.
    """
    model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"Accuracy: {accuracy}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1 Score: {f1}")
    print(classification_report(y_test, y_pred))

    # Save metrics to JSON
    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }
    with open("saved_model/metrics.json", "w") as f:
        json.dump(metrics, f)

    # Save model
    os.makedirs("saved_model", exist_ok=True)
    with open("saved_model/anaemia_model.pkl", "wb") as f:
        pickle.dump(model, f)

    return model
