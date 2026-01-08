import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from model.classifier import train_classifier
from xai.shap_explain import shap_explanation
from xai.lime_explain import lime_explanation
from gan.clinical_ctgan import generate_clinical
from gan.genotype_ctgan import generate_genotype
from gan.image_gan import generate_image_features

# Load data
clinical = pd.read_csv("data/clinical_data.csv")
genotype = pd.read_csv("data/genotype_data.csv")
image_features = np.load("data/image_features.npy")
labels = np.load("data/labels.npy")

print(f"Clinical shape: {clinical.shape}")
print(f"Genotype shape: {genotype.shape}")
print(f"Image features shape: {image_features.shape}")
print(f"Labels shape: {labels.shape}")

# Use only real data
clinical_all = clinical.values
genotype_all = genotype.values
image_all = image_features
labels_all = labels

print(f"Combined clinical shape: {clinical_all.shape}")
print(f"Combined genotype shape: {genotype_all.shape}")
print(f"Combined image shape: {image_all.shape}")
print(f"Combined labels shape: {labels_all.shape}")

# Multimodal fusion to create one combined dataset
from model.fusion_model import fuse_features

X_fused = fuse_features(clinical_all, genotype_all, image_all)

print(f"Fused dataset shape: {X_fused.shape}")

# Train/Test split on the fused dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_fused, labels_all, test_size=0.2, random_state=42
)

# Train Gradient Boosting model
model = train_classifier(X_train, X_test, y_train, y_test)

# XAI explanations
print("Generating SHAP explanations...")
shap_explanation(model, X_train, X_test)
print("Generating LIME explanations...")
lime_explanation(model, X_train, X_test)
