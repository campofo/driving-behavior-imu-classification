import torch
import torch.nn as nn

class CNN1D(nn.Module):
    """
    1D Convolutional Neural Network baseline.
    Input shape: (batch_size, channels, timesteps)
    """
    def __init__(self, n_channels=6, n_classes=4):
        super().__init__()
        # Permute happens in forward pass: (batch, timesteps, channels) -> (batch, channels, timesteps)
        self.conv1 = nn.Conv1d(n_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.fc = nn.Linear(128 * 4, n_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        # x is originally (batch, timesteps, channels)
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)

class CNNLSTM(nn.Module):
    """
    CNN-LSTM hybrid architecture for sequence classification.
    """
    def __init__(self, n_channels=6, n_classes=4, hidden=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        # batch_first=True means LSTM input should be (batch, seq, features)
        self.lstm = nn.LSTM(64, hidden, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden * 2, n_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        # x: (B, T, C)
        x = x.permute(0, 2, 1)          # (B, C, T)
        x = self.conv(x)                 # (B, 64, T)
        x = x.permute(0, 2, 1)          # (B, T, 64) - ready for LSTM
        _, (hn, _) = self.lstm(x)
        # hn is (num_layers * num_directions, batch, hidden_size)
        # Concatenate forward and backward hidden states from final layer
        hn = torch.cat([hn[-2], hn[-1]], dim=1) 
        return self.fc(self.dropout(hn))
