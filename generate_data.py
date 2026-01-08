import numpy as np

# Generate dummy image_features.npy
image_features = np.random.rand(4, 128)  # 4 samples, 128 features
np.save('data/image_features.npy', image_features)

# Generate dummy labels.npy
labels = np.array([0, 1, 0, 1])  # 0: Non-Anaemic, 1: Anaemic
np.save('data/labels.npy', labels)

print("Data files generated successfully.")
