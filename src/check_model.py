# src/check_model.py
import torch
import config
from src.auralnet import AuralNet1D

def main():
    model = AuralNet1D(num_classes=config.NUM_CLASSES)
    model.eval()
    x = torch.randn(2, 1, config.N_SAMPLES)
    with torch.no_grad():
        y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")  # Esperado: (2, FRAMES, NUM_CLASSES)
    print(f"Output min/max: {y.min().item():.4f} / {y.max().item():.4f}")

if __name__ == "__main__":
    main()