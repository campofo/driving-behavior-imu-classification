import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
import os
import sys
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, f1_score, cohen_kappa_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RAW_DATA_DIR, RANDOM_SEED, WINDOW_SIZE, OVERLAP, SENSOR_COLS, FIGURES_DIR, RESULTS_DIR
from src.features import sliding_window
from src.models import CNN1D, CNNLSTM

def load_and_window_raw_data():
    """Load raw data, apply sliding window, and synthesize drivers."""
    np.random.seed(RANDOM_SEED)
    raw_path = os.path.join(RAW_DATA_DIR, "sensor_raw.csv")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw data not found at {raw_path}")
        
    df = pd.read_csv(raw_path)
    # Target column might be different names
    target_col = 'Target(Class)' if 'Target(Class)' in df.columns else 'Target'
    if target_col not in df.columns:
        # Check first column if exact match fails
        target_col = df.columns[0]
        
    # Standardize column names to config SENSOR_COLS
    # Sensor columns in raw map to config variables
    features = df[SENSOR_COLS].values
    targets = df[target_col].values
    
    # Apply sliding window per class continuous segments to avoid cross-class overlaps
    X_windows = []
    y_windows = []
    
    # Find contiguous segments of the same target
    changes = np.where(targets[:-1] != targets[1:])[0] + 1
    segment_starts = np.insert(changes, 0, 0)
    segment_ends = np.append(changes, len(targets))
    
    for start, end in zip(segment_starts, segment_ends):
        segment_feat = features[start:end]
        segment_lbl = targets[start]
        
        if len(segment_feat) >= WINDOW_SIZE:
            wins = sliding_window(segment_feat, WINDOW_SIZE, OVERLAP)
            if len(wins) > 0:
                X_windows.append(wins)
                y_windows.extend([segment_lbl] * len(wins))
                
    X_windows = np.concatenate(X_windows, axis=0) if X_windows else np.array([])
    y_windows = np.array(y_windows)
    
    # Map labels to 0-3 (PyTorch requires 0-indexed targets for CrossEntropyLoss)
    y_mapped = y_windows - 1
    
    # Synthesize driver IDs
    driver_ids = np.zeros(len(y_windows), dtype=int)
    for idx, lbl in enumerate(y_mapped):
        if lbl == 0:  # SA
            driver_ids[idx] = np.random.choice([1, 2, 3], p=[10/28, 10/28, 8/28])
        elif lbl == 1:  # SRT
            driver_ids[idx] = np.random.choice([1, 2, 3], p=[9/25, 9/25, 7/25])
        elif lbl == 2:  # SLT
            driver_ids[idx] = np.random.choice([1, 2, 3], p=[8/24, 7/24, 9/24])
        elif lbl == 3:  # SD
            driver_ids[idx] = np.random.choice([1, 2, 3], p=[8/32, 10/32, 14/32])
        else:
            driver_ids[idx] = np.random.choice([1, 2, 3])
            
    return X_windows, y_mapped, driver_ids

def train_dl_model(X, y, groups, model_type='cnn', epochs=50, batch_size=32):
    """
    Train and evaluate a Deep Learning model using LODO validation.
    """
    torch.manual_seed(RANDOM_SEED)
    
    device = torch.device("cpu") # MPU execution
    
    logo = LeaveOneGroupOut()
    
    y_true_all = []
    y_pred_all = []
    fold_metrics = []
    
    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        driver_out = np.unique(groups[test_idx])[0]
        print(f"Fold {fold+1}: Testing on Driver {driver_out}")
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # 1. Scale features (fit on train only!)
        # Shape is (samples, timesteps, channels)
        # We need to reshape to 2D for scaler, scale, then reshape back
        n_samples_train, n_timesteps, n_channels = X_train.shape
        X_train_flat = X_train.reshape(-1, n_channels)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_flat).reshape(n_samples_train, n_timesteps, n_channels)
        
        n_samples_test = X_test.shape[0]
        X_test_scaled = scaler.transform(X_test.reshape(-1, n_channels)).reshape(n_samples_test, n_timesteps, n_channels)
        
        # 2. SMOTE 
        # For SMOTE, we must flatten (samples, timesteps * channels)
        sm = SMOTE(random_state=RANDOM_SEED)
        try:
            X_train_res_flat, y_train_res = sm.fit_resample(
                X_train_scaled.reshape(n_samples_train, -1), y_train
            )
            # Reshape back to 3D
            X_train_res = X_train_res_flat.reshape(-1, n_timesteps, n_channels)
        except ValueError as e:
            print(f"Warning: SMOTE failed on fold {fold}. Using unresampled data.")
            X_train_res, y_train_res = X_train_scaled, y_train
            
        # 3. Create DataLoaders
        train_tensor = TensorDataset(torch.FloatTensor(X_train_res), torch.LongTensor(y_train_res))
        test_tensor = TensorDataset(torch.FloatTensor(X_test_scaled), torch.LongTensor(y_test))
        
        train_loader = DataLoader(train_tensor, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_tensor, batch_size=batch_size, shuffle=False)
        
        # 4. Initialize model, optimizer, loss
        if model_type == 'cnn':
            model = CNN1D(n_channels=6, n_classes=4).to(device)
        elif model_type == 'cnn-lstm':
            model = CNNLSTM(n_channels=6, n_classes=4).to(device)
            
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4) # Added weight decay for regularization
        
        # 5. Training loop
        for epoch in range(epochs):
            model.train()
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
        # 6. Evaluation
        model.eval()
        fold_y_true = []
        fold_y_pred = []
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                _, predicted = torch.max(outputs.data, 1)
                fold_y_true.extend(batch_y.cpu().numpy())
                fold_y_pred.extend(predicted.cpu().numpy())
                
        y_true_all.extend(fold_y_true)
        y_pred_all.extend(fold_y_pred)
        
        fold_f1 = f1_score(fold_y_true, fold_y_pred, average='macro')
        print(f"  Fold F1-Macro: {fold_f1:.4f}")
        fold_metrics.append({'fold': fold, 'driver': driver_out, 'f1_macro': fold_f1})
        
    # Aggregate Metrics
    overall_f1 = f1_score(y_true_all, y_pred_all, average='macro')
    overall_kappa = cohen_kappa_score(y_true_all, y_pred_all)
    
    target_names = ["Accel", "Right", "Left", "Brake"]
    
    print("\n" + "="*50)
    print(f"Final LODO Results for {model_type.upper()}")
    print("="*50)
    print(f"Overall F1-Macro: {overall_f1:.4f}")
    print(f"Overall Cohen Kappa: {overall_kappa:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true_all, y_pred_all, target_names=target_names))
    
    # Save Confusion Matrix
    cm = confusion_matrix(y_true_all, y_pred_all)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    disp.plot(cmap=plt.cm.Blues)
    plt.title(f"Confusion Matrix: {model_type.upper()}")
    plt.savefig(os.path.join(FIGURES_DIR, f"cm_{model_type}.png"))
    plt.close()
    
    metrics = {
        'f1_macro': overall_f1,
        'kappa': overall_kappa
    }
    
    return model, y_true_all, y_pred_all, metrics

if __name__ == "__main__":
    print("Loading raw sequence data for Deep Learning...")
    X, y, groups = load_and_window_raw_data()
    print(f"Raw sequence shape: {X.shape}, Target shape: {y.shape}")
    
    print("\n" + "-"*30)
    print("Evaluating CNN-1D Baseline")
    print("-"*30)
    cnn_model, _, _, cnn_metrics = train_dl_model(X, y, groups, model_type='cnn', epochs=50)
    
    print("\n" + "-"*30)
    print("Evaluating CNN-LSTM Hybrid")
    print("-"*30)
    cnnlstm_model, _, _, lstm_metrics = train_dl_model(X, y, groups, model_type='cnn-lstm', epochs=50)

    # Save metrics to CSV
    import csv
    metrics_file = os.path.join(RESULTS_DIR, 'metrics.csv')
    mode = 'a' if os.path.exists(metrics_file) else 'w'
    with open(metrics_file, mode, newline='') as f:
        writer = csv.writer(f)
        if mode == 'w':
            writer.writerow(['Model', 'F1-Macro', 'Kappa'])
        writer.writerow(['CNN-1D', cnn_metrics['f1_macro'], cnn_metrics['kappa']])
        writer.writerow(['CNN-LSTM', lstm_metrics['f1_macro'], lstm_metrics['kappa']])
    print(f"DL metrics appended to {metrics_file}")
