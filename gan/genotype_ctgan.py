import numpy as np
import pandas as pd
from ctgan import CTGAN

def generate_genotype(real_data, n_samples):
    # Convert to DataFrame if needed
    if not isinstance(real_data, pd.DataFrame):
        real_data = pd.DataFrame(real_data)
    
    # Initialize CTGAN
    ctgan = CTGAN(epochs=50, verbose=True)
    
    # Fit the model
    ctgan.fit(real_data)
    
    # Generate synthetic data
    synthetic_data = ctgan.sample(n_samples)
    
    return synthetic_data.values
