import numpy as np
import pandas as pd
import os
import sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, f1_score, cohen_kappa_score, ConfusionMatrixDisplay
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
from sklearn.model_selection import LeaveOneGroupOut

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RANDOM_SEED, FIGURES_DIR, RESULTS_DIR

def train_lodo_cv(X, y, groups, model_type='rf'):
    """
    Train and evaluate a classical ML model using Leave-One-Driver-Out CV.
    
    Args:
        X: Feature matrix
        y: Labels
        groups: Driver IDs array for splitting
        model_type: 'rf' (Random Forest), 'xgb' (XGBoost), or 'svm' (Support Vector Machine)
        
    Returns:
        dict: Evaluation metrics across all folds
    """
    np.random.seed(RANDOM_SEED)
    
    # Initialize LODO
    logo = LeaveOneGroupOut()
    
    # Storage for predictions across all folds
    y_true_all = []
    y_pred_all = []
    
    fold_metrics = []
    
    # Re-map labels to 0-3 for some classifiers (like XGBoost) if they are 1-4
    if np.min(y) == 1:
        y_mapped = y - 1
    else:
        y_mapped = y
        
    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y_mapped, groups)):
        driver_out = groups.iloc[test_idx].unique()[0] if hasattr(groups, 'iloc') else np.unique(groups[test_idx])[0]
        print(f"Fold {fold+1}: Testing on Driver {driver_out}")
        
        X_train, X_test = X.iloc[train_idx] if hasattr(X, 'iloc') else X[train_idx], X.iloc[test_idx] if hasattr(X, 'iloc') else X[test_idx]
        y_train, y_test = y_mapped.iloc[train_idx] if hasattr(y_mapped, 'iloc') else y_mapped[train_idx], y_mapped.iloc[test_idx] if hasattr(y_mapped, 'iloc') else y_mapped[test_idx]
        
        # 1. Scale features (always fit only on training set!)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 2. Handle class imbalance using SMOTE exclusively on training set to prevent data leakage
        sm = SMOTE(random_state=RANDOM_SEED)
        try:
            X_train_res, y_train_res = sm.fit_resample(X_train_scaled, y_train)
        except ValueError as e:
            print(f"Warning: SMOTE failed on fold {fold} (probably too few samples of a class). Using unresampled data.")
            X_train_res, y_train_res = X_train_scaled, y_train
            
        # 3. Initialize and train model
        if model_type == 'rf':
            model = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=RANDOM_SEED)
        elif model_type == 'xgb':
            model = XGBClassifier(eval_metric='mlogloss', random_state=RANDOM_SEED)
            # XGBoost handles internal scaling decently, but using resampled is fine
        elif model_type == 'svm':
            model = SVC(kernel='rbf', class_weight='balanced', random_state=RANDOM_SEED, probability=True)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")
            
        model.fit(X_train_res, y_train_res)
        
        # 4. Predict
        y_pred = model.predict(X_test_scaled)
        
        # 5. Store metrics
        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)
        
        fold_f1 = f1_score(y_test, y_pred, average='macro')
        print(f"  Fold F1-Macro: {fold_f1:.4f}")
        fold_metrics.append({'fold': fold, 'driver': driver_out, 'f1_macro': fold_f1})
        
    # Aggregate Metrics
    overall_f1 = f1_score(y_true_all, y_pred_all, average='macro')
    overall_kappa = cohen_kappa_score(y_true_all, y_pred_all)
    
    # Map labels back for standard reporting output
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
        'kappa': overall_kappa,
        'y_true': y_true_all,
        'y_pred': y_pred_all,
        'fold_metrics': fold_metrics
    }
    
    return model, scaler, metrics

if __name__ == "__main__":
    from loader import load_features
    try:
        print("Loading pre-extracted features...")
        df = load_features()
        
        # Separate features from targets
        X = df.drop(['label', 'driver_id'], axis=1)
        y = df['label'].values
        groups = df['driver_id'].values
        
        print("\nEvaluating Random Forest...")
        rf_model, rf_scaler, rf_metrics = train_lodo_cv(X, y, groups, model_type='rf')
        
        print("\nEvaluating XGBoost...")
        xgb_model, xgb_scaler, xgb_metrics = train_lodo_cv(X, y, groups, model_type='xgb')
        
        print("\nEvaluating SVM...")
        svm_model, svm_scaler, svm_metrics = train_lodo_cv(X, y, groups, model_type='svm')
        
        # Save metrics to CSV
        import csv
        metrics_file = os.path.join(RESULTS_DIR, 'metrics.csv')
        mode = 'a' if os.path.exists(metrics_file) else 'w'
        with open(metrics_file, mode, newline='') as f:
            writer = csv.writer(f)
            if mode == 'w':
                writer.writerow(['Model', 'F1-Macro', 'Kappa'])
            writer.writerow(['Random Forest', rf_metrics['f1_macro'], rf_metrics['kappa']])
            writer.writerow(['XGBoost', xgb_metrics['f1_macro'], xgb_metrics['kappa']])
            writer.writerow(['SVM', svm_metrics['f1_macro'], svm_metrics['kappa']])
        print(f"Classical ML metrics appended to {metrics_file}")
        
        
    except Exception as e:
        print(f"Error during execution: {e}")
