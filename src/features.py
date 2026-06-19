import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from scipy.fft import fft

def sliding_window(data: np.ndarray, window_size: int, overlap: float = 0.5) -> np.ndarray:
    """
    Apply sliding window to 2D numpy array.
    
    Args:
        data: shape (n_samples, n_channels)
        window_size: number of timesteps per window
        overlap: fraction of overlap between consecutive windows (0 to 1)
        
    Returns:
        numpy array of shape (n_windows, window_size, n_channels)
    """
    if len(data) < window_size:
        return np.array([])
        
    step = max(1, int(window_size * (1 - overlap)))
    windows = []
    
    for start in range(0, len(data) - window_size + 1, step):
        windows.append(data[start:start + window_size])
        
    return np.array(windows)

def extract_features(window: np.ndarray, channel_names: list = None) -> dict:
    """
    Extract time and frequency domain features from a single window.
    
    Args:
        window: shape (window_size, n_channels)
        channel_names: list of channel names (default: AccX, AccY, AccZ, GyroX, GyroY, GyroZ)
        
    Returns:
        dict containing extracted features
    """
    if channel_names is None:
        channel_names = ["AccX", "AccY", "AccZ", "GyroX", "GyroY", "GyroZ"]
        
    features = {}
    
    for i, ch in enumerate(channel_names):
        if i >= window.shape[1]:
            break
            
        sig = window[:, i]
        
        # Time domain features
        features[f"{ch}_mean"] = np.mean(sig)
        features[f"{ch}_std"] = np.std(sig)
        features[f"{ch}_rms"] = np.sqrt(np.mean(sig**2))
        features[f"{ch}_min"] = np.min(sig)
        features[f"{ch}_max"] = np.max(sig)
        features[f"{ch}_range"] = np.ptp(sig)
        features[f"{ch}_skew"] = skew(sig)
        features[f"{ch}_kurtosis"] = kurtosis(sig)
        features[f"{ch}_energy"] = np.sum(sig**2)
        features[f"{ch}_zcr"] = ((sig[:-1] * sig[1:]) < 0).sum()  # zero crossing rate
        
        # Frequency domain features
        fft_vals = np.abs(fft(sig))[:len(sig)//2]
        if len(fft_vals) > 0:
            features[f"{ch}_fft_max"] = np.max(fft_vals)
            features[f"{ch}_fft_mean"] = np.mean(fft_vals)
            features[f"{ch}_spectral_energy"] = np.sum(fft_vals**2)
        else:
            features[f"{ch}_fft_max"] = 0
            features[f"{ch}_fft_mean"] = 0
            features[f"{ch}_spectral_energy"] = 0
            
    return features

def extract_features_from_windows(windows: np.ndarray, labels: np.ndarray = None, 
                                  driver_ids: np.ndarray = None, 
                                  channel_names: list = None) -> pd.DataFrame:
    """
    Extract features from multiple windows.
    
    Args:
        windows: shape (n_windows, window_size, n_channels)
        labels: array of labels for each window (optional)
        driver_ids: array of driver IDs for each window (optional)
        channel_names: list of channel names
        
    Returns:
        pandas DataFrame with extracted features
    """
    all_features = []
    
    for i in range(len(windows)):
        feats = extract_features(windows[i], channel_names)
        
        if labels is not None:
            # Assume label is consistent within window, take mode or middle value
            feats['label'] = labels[i]
            
        if driver_ids is not None:
            feats['driver_id'] = driver_ids[i]
            
        all_features.append(feats)
        
    return pd.DataFrame(all_features)
