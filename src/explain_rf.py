import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FIGURES_DIR, RANDOM_SEED
from src.loader import load_features
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

def plot_rf_importances():
    print("Loading features for RF feature importance visualization...")
    df = load_features()
    X = df.drop(['label', 'driver_id'], axis=1)
    y = df['label'].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=RANDOM_SEED)
    rf.fit(X_scaled, y)
    
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:20] # Top 20 features
    feature_names = X.columns[indices]
    
    plt.figure(figsize=(12, 8))
    plt.title("Top 20 Feature Importances (Random Forest)")
    plt.bar(range(20), importances[indices], align="center", color='steelblue')
    plt.xticks(range(20), feature_names, rotation=45, ha='right')
    plt.xlim([-1, 20])
    plt.xlabel('Extracted Feature')
    plt.ylabel('Gini Importance')
    plt.tight_layout()
    
    out_path = os.path.join(FIGURES_DIR, "rf_feature_importances.png")
    plt.savefig(out_path)
    print(f"Saved Random Forest feature importances to {out_path}")

if __name__ == "__main__":
    plot_rf_importances()
