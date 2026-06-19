"""
Configuration settings for the Driving Behavior IMU Classification project.
"""
import os

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

# Make sure results directory exists
os.makedirs(FIGURES_DIR, exist_ok=True)

# Hyperparameters & Settings
RANDOM_SEED = 42
WINDOW_SIZE = 28          # 14 seconds at 2 Hz
OVERLAP = 0.5             # 50% overlap for sliding windows
SENSOR_COLS = ["AccX", "AccY", "AccZ", "GyroX", "GyroY", "GyroZ"]
CLASSES = {
    1: "Sudden Accel",
    2: "Sudden Right Turn",
    3: "Sudden Left Turn",
    4: "Sudden Brake"
}
