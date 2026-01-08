import numpy as np
from sklearn.preprocessing import StandardScaler

def fuse_features(clinical, genotype, images):
    sc1, sc2 = StandardScaler(), StandardScaler()
    clinical = sc1.fit_transform(clinical)
    genotype = sc2.fit_transform(genotype)
    fused = np.concatenate([clinical, genotype, images], axis=1)
    return fused
