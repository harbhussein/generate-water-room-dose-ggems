"""
Anode Heel Effect Model

This module implements the anode heel effect in X-ray tubes using a pre-trained
machine learning model. The anode heel effect causes spatial variation in X-ray
intensity across the beam profile due to the oblique angle of the anode target.

The model predicts the angular distribution (phi_weights and phi_angles) of X-ray
intensity as a function of the X-ray tube energy (kVp).

Example:
    >>> from anode_heel_effect_model import get_phi_distribution
    >>> phi_weights, phi_angles = get_phi_distribution(kvp=100)
    >>> print(f"Weights shape: {phi_weights.shape}, Angles shape: {phi_angles.shape}")

References:
    - Anode Heel Effect: The variation in X-ray intensity across the useful beam
    - Application: Medical imaging simulations with realistic beam characteristics
"""

import numpy as np
import pandas as pd
import pathlib
import joblib

from scipy.interpolate import interp1d


def get_phi_distribution(kvp):
    """
    Generate the angular X-ray intensity distribution based on tube energy.

    This function computes the anode heel effect by:
    1. Loading a pre-trained Gradient Boosting Regressor model
    2. Predicting intensity weights at discrete angle positions
    3. Interpolating to finer angular resolution (0.1 degree steps)
    4. Adjusting angles to the simulation coordinate system

    Args:
        kvp (float): X-ray tube operating voltage (kVp). Typical range: 40-150 kVp
                     for medical imaging applications.

    Returns:
        tuple: Two numpy arrays:
            - phi_weights (ndarray): Relative X-ray intensity weights at each angle.
                  Shape (190,). Values represent intensity distribution (normalized).
            - phi_angles (ndarray): Angular positions in radians corresponding to weights.
                  Shape (190,). Range approximately [-90°, +90°] (adjusted).

    Notes:
        - Model predictions are based on training data with specific geometry assumptions
        - Hardcoded parameters:
            * SOURCE_DISTANCE_CM: 70 cm (angle calculation baseline)
            * MEAN_DOSERATE: 0.00418 (dataset mean, used for feature scaling)
        - Output angles are shifted by 90° for simulation coordinate compatibility

    Raises:
        FileNotFoundError: If model or scaler files not found in ./data/ directory.
        RuntimeError: If model prediction fails.
    """
    # Load the pre-trained model and scaler from data directory
    current_path = pathlib.Path(__file__).parent.resolve()
    scaler = joblib.load(current_path / "./data/scaler.pkl")
    gbr_model = joblib.load(current_path / "./data/gbr_model.pkl")

    # Define discrete angle sampling points
    distances = np.arange(-9, 10, 1)  # cm, relative to beam axis
    phi_angles = np.arctan(distances / 70)  # Convert to angles (70 cm source distance)

    # Mean dose rate from training dataset (used for consistent feature scaling)
    mean_doserate = 0.004181104805128205

    # Create input DataFrame with all required features for model prediction
    input_data = pd.DataFrame({
        'Distance': distances,
        'DoseRate': mean_doserate,
        'Energy': kvp,
        'Theta': phi_angles,
        'ThetaDegrees': np.degrees(phi_angles)
    })

    # Scale input data using pre-fitted scaler
    input_data_scaled = scaler.transform(input_data)

    # Predict X-ray intensity weights at discrete angles
    phi_weights = gbr_model.predict(input_data_scaled)

    # Interpolate to finer angular resolution (0.1 degree increments)
    fine_distances = np.arange(-9, 9.01, 0.1)
    fine_phi_angles = np.arctan(fine_distances / 70)

    # Linear interpolation function for smooth weight distribution
    interp_function = interp1d(distances, phi_weights, kind='linear')

    # Interpolate weights at finer resolution
    fine_phi_weights = interp_function(fine_distances)
    fine_phi_weights[0] = 0  # Zero intensity at extreme angle

    # Adjust angles by 90 degrees for simulation coordinate system compatibility
    for i in range(len(fine_phi_angles)):
        fine_phi_angles[i] = fine_phi_angles[i] + 90 * np.pi / 180

    return fine_phi_weights, fine_phi_angles
