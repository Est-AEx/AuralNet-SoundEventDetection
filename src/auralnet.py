# src/auralnet.py
import torch
import torch.nn as nn
import config

class AuralNet1D(nn.Module):
    """
    CNN 1D para Sound Event Detection.
    Entrada: (batch, 1, N_SAMPLES)
    Salida: (batch, FRAMES, NUM_CLASSES) con activación sigmoide.
    """
    def __init__(self, in_channels=1, num_classes=config.NUM_CLASSES,
                 base_filters=config.BASE_FILTERS, kernel_size=config.KERNEL_SIZE,
                 dropout=config.DROPOUT):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, base_filters, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(base_filters),
            nn.ReLU(),
            nn.MaxPool1d(4)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(base_filters, base_filters*2, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(base_filters*2),
            nn.ReLU(),
            nn.MaxPool1d(4)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(base_filters*2, base_filters*4, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(base_filters*4),
            nn.ReLU(),
            nn.MaxPool1d(4)
        )
        self.conv4 = nn.Sequential(
            nn.Conv1d(base_filters*4, base_filters*8, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(base_filters*8),
            nn.ReLU(),
            nn.MaxPool1d(4)
        )

        self.adaptive_pool = nn.AdaptiveAvgPool1d(config.FRAMES_PER_SEGMENT)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Conv1d(base_filters*8, num_classes, kernel_size=1)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.adaptive_pool(x)
        x = self.classifier(x)
        x = x.permute(0, 2, 1)
        return torch.sigmoid(x)