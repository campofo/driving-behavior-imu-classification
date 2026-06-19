import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from captum.attr import LayerGradCam, LayerAttribution

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RANDOM_SEED, FIGURES_DIR
from src.models import CNN1D
from src.train_dl import load_and_window_raw_data

def explain_cnn(model_state_path=None):
    """
    Use Grad-CAM to explain which timesteps the CNN focuses on for each class.
    Since we didn't save the model, we will train a quick one on the whole dataset for explanation purposes.
    """
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    print("Loading data for explanation...")
    X, y, _ = load_and_window_raw_data()
    
    # Take a small subset for training just to get a working model
    n_samples = len(y)
    indices = np.random.choice(n_samples, min(400, n_samples), replace=False)
    X_subset = X[indices]
    y_subset = y[indices]
    
    # Scale
    n_s, param_t, param_c = X_subset.shape
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_subset.reshape(-1, param_c)).reshape(n_s, param_t, param_c)
    
    tensor_X = torch.FloatTensor(X_scaled)
    tensor_y = torch.LongTensor(y_subset)
    
    model = CNN1D(n_channels=6, n_classes=4)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    
    print("Training proxy model for Grad-CAM...")
    model.train()
    for _ in range(30):
        optimizer.zero_grad()
        out = model(tensor_X)
        loss = criterion(out, tensor_y)
        loss.backward()
        optimizer.step()
        
    model.eval()
    
    # Initialize LayerGradCam on the last convolutional layer
    # Captum's LayerGradCam requires the target layer
    layer_gc = LayerGradCam(model, model.conv2)
    
    target_names = ["Accel", "Right", "Left", "Brake"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    print("Generating explanations...")
    # Find one good example per class
    for class_idx in range(4):
        # Get indices of this class
        class_indices = np.where(y_subset == class_idx)[0]
        if len(class_indices) == 0:
            continue
            
        # Take the first example
        ex_idx = class_indices[0]
        input_tensor = tensor_X[ex_idx].unsqueeze(0) # (1, timesteps, channels)
        input_tensor.requires_grad_()
        
        # Attribution
        attr = layer_gc.attribute(input_tensor, target=class_idx)
        
        # Upsample attribution to match sequence length
        attr = LayerAttribution.interpolate(attr, (28,), interpolate_mode='linear')
        
        # The attribution shape is (1, channels, timesteps) because of our permute in forward
        # Take absolute mean across channels for timestep importance
        attr_timesteps = torch.mean(torch.abs(attr), dim=1).squeeze().detach().numpy()
        
        # Plot
        ax = axes[class_idx]
        ax.plot(X_scaled[ex_idx][:, 0], label='AccX (Long)', alpha=0.7)
        ax.plot(X_scaled[ex_idx][:, 1], label='AccY (Lat)', alpha=0.7)
        ax.plot(X_scaled[ex_idx][:, 2], label='AccZ (Vert)', alpha=0.7)
        ax.plot(X_scaled[ex_idx][:, 3], label='GyroX (Roll)', alpha=0.7)
        ax.plot(X_scaled[ex_idx][:, 4], label='GyroY (Pitch)', alpha=0.7)
        ax.plot(X_scaled[ex_idx][:, 5], label='GyroZ (Yaw)', alpha=0.7)
        
        # Overlay heatmap
        ax.imshow(attr_timesteps[np.newaxis, :], cmap='hot', aspect='auto', alpha=0.3, extent=[-0.5, 27.5, ax.get_ylim()[0], ax.get_ylim()[1]])
        idx_max = np.argmax(attr_timesteps)
        ax.axvline(idx_max, color='red', linestyle='--', label=f'Peak Attn (t={idx_max})')
        
        ax.set_title(f"Class: {target_names[class_idx]}")
        ax.legend()
        ax.set_xlabel("Timestep (at 2Hz)")
        ax.set_ylabel("Sensor Scaled Value")
        
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "cnn_gradcam_explanations.png")
    plt.savefig(out_path)
    print(f"Saved explanation plot to {out_path}")

if __name__ == "__main__":
    try:
        explain_cnn()
    except Exception as e:
        print(f"Error during explanation generation: {e}")
