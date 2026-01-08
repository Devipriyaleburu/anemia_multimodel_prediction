import numpy as np

def generate_image_features(real_features, n_samples):
    # For image features, use simple augmentation since CTGAN is for tabular data
    idx = np.random.choice(len(real_features), n_samples, replace=True)
    noise = np.random.normal(0, 0.05, real_features.shape[1])
    return real_features[idx] + noise
