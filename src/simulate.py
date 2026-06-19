import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import pandas as pd

# Add parent directory to config path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FIGURES_DIR, RAW_DATA_DIR, RANDOM_SEED
from src.train_dl import load_and_window_raw_data

def plot_real_maneuvers():
    print("Loading raw windowed dataset...")
    # X shape: (samples, 28, 6)
    # y shape: (samples,)
    X, y, _ = load_and_window_raw_data()
    
    np.random.seed(RANDOM_SEED)
    
    label_names = {
        0: "Sudden Acceleration",
        1: "Sudden Right Turn",
        2: "Sudden Left Turn",
        3: "Sudden Brake"
    }
    
    fig, axes = plt.subplots(4, 1, figsize=(12, 16))
    fig.suptitle("Real IMU Sensor Data for Driving Maneuvers (14s Windows)", fontsize=18, y=0.98)
    
    # Time axis (28 samples at ~2Hz = 14 seconds)
    t = np.linspace(0, 14, X.shape[1])
    
    # Generate subplots for one random example of each class
    for class_idx in range(4):
        # Get all samples for this class
        class_samples = X[y == class_idx]
        
        if len(class_samples) == 0:
            print(f"Warning: No samples found for class {class_idx}")
            continue
            
        # Pick a random sample
        sample_idx = np.random.randint(0, len(class_samples))
        sample_data = class_samples[sample_idx]
        
        name = label_names[class_idx]
        
        ax = axes[class_idx]
        
        # Plot Accelerometer channels (Cols 0, 1, 2)
        ax.plot(t, sample_data[:, 0], label="AccX (Longitudinal)", color='blue', linewidth=2)
        ax.plot(t, sample_data[:, 1], label="AccY (Lateral)", color='orange', linewidth=2)
        # Shift gravity down to 0 for display scale comparisons if it's high
        z_mean = np.mean(sample_data[:, 2])
        if z_mean > 5: # likely includes gravity
            ax.plot(t, sample_data[:, 2] - 9.81, label="AccZ (Vertical) - 1g", color='green', linestyle='--', alpha=0.5)
        else:
            ax.plot(t, sample_data[:, 2], label="AccZ (Vertical)", color='green', linewidth=2)
            
        # Plot Gyroscope channels (Cols 3, 4, 5)
        ax.plot(t, sample_data[:, 3], label="GyroX (Roll)", color='red', linewidth=2)
        ax.plot(t, sample_data[:, 4], label="GyroY (Pitch)", color='purple', linewidth=2)
        ax.plot(t, sample_data[:, 5], label="GyroZ (Yaw)", color='brown', linewidth=2)
        
        ax.set_title(f"{name} Sequence (14s Window)")
        ax.set_ylabel("Sensor Readout (Scaled Overlay)")
        if class_idx == 3: ax.set_xlabel("Time (seconds)")
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=9)
        ax.grid(True, alpha=0.3)
        
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    out_path = os.path.join(FIGURES_DIR, "real_maneuvers.png")
    plt.savefig(out_path, dpi=150)
    print(f"Plot of real maneuvers successfully saved to {out_path}")

if __name__ == "__main__":
    plot_real_maneuvers()
