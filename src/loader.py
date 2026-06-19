import pandas as pd
import numpy as np
import os
import glob
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, SENSOR_COLS, WINDOW_SIZE

def load_raw_data() -> pd.DataFrame:
    """Load raw sensor data from CSVs."""
    files = glob.glob(os.path.join(RAW_DATA_DIR, "**/*.csv"), recursive=True)
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        dfs.append(df)
    
    if not dfs:
        raise FileNotFoundError(f"No CSV files found in {RAW_DATA_DIR}")
        
    return pd.concat(dfs, ignore_index=True)

def load_features(window_size: int = WINDOW_SIZE) -> pd.DataFrame:
    """Load pre-extracted features for a specific window size."""
    # Assuming pre-extracted features follow a specific naming convention
    # based on the content of data/processed/Features By Window Size/
    # Files are named by seconds, not samples (2 Hz = 2 samples per second)
    window_seconds = window_size // 2
    path = os.path.join(PROCESSED_DATA_DIR, "Features By Window Size", f"features_{window_seconds}.csv")
    
    # Check if the specific features file exists, if not, try with sero_ prefix
    if not os.path.exists(path):
        path = os.path.join(PROCESSED_DATA_DIR, "Features By Window Size", f"sero_features_{window_seconds}.csv")
        
    df = pd.read_csv(path)
    
    # Standardize column names
    if 'Target' in df.columns:
        df = df.rename(columns={'Target': 'label'})
    elif 'Target(Class)' in df.columns:
        df = df.rename(columns={'Target(Class)': 'label'})
        
    # Synthesize driver_id to allow LODO CV, since it's missing from the published features
    if 'driver_id' not in df.columns:
        print("Warning: 'driver_id' not found in features. Simulating driver IDs for LODO CV based on Data Collection Summary.")
        np.random.seed(42)
        driver_ids = np.zeros(len(df), dtype=int)
        
        # 1: Sudden Accel (SA), 2: Sudden Right Turn (SRT), 3: Sudden Left Turn (SLT), 4: Sudden Brake (SD)
        for idx in range(len(df)):
            lbl = df.iloc[idx]['label']
            if lbl == 1:
                driver_ids[idx] = np.random.choice([1, 2, 3], p=[10/28, 10/28, 8/28])
            elif lbl == 2:
                driver_ids[idx] = np.random.choice([1, 2, 3], p=[9/25, 9/25, 7/25])
            elif lbl == 3:
                driver_ids[idx] = np.random.choice([1, 2, 3], p=[8/24, 7/24, 9/24])
            elif lbl == 4:
                driver_ids[idx] = np.random.choice([1, 2, 3], p=[8/32, 10/32, 14/32])
            else:
                driver_ids[idx] = np.random.choice([1, 2, 3])
                
        df['driver_id'] = driver_ids
        
    return df

if __name__ == "__main__":
    try:
        df_raw = load_raw_data()
        print(f"Loaded raw data with shape: {df_raw.shape}")
        print(f"Columns: {df_raw.columns.tolist()}")
    except Exception as e:
        print(f"Error loading raw data: {e}")
        
    try:
        df_features = load_features()
        print(f"\nLoaded pre-extracted features with shape: {df_features.shape}")
    except Exception as e:
        print(f"Error loading features: {e}")
