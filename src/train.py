# src/train.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
import pandas as pd
from tqdm import tqdm
import config
from src.dataset import SoundEventDataset

# ============================================================
# MODELO
# ============================================================
class AuralNet1D(nn.Module):
    def __init__(self, in_channels=1, num_classes=22,
                 base_filters=config.BASE_FILTERS, kernel_size=config.KERNEL_SIZE,
                 dropout=config.DROPOUT):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, base_filters, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(base_filters), nn.ReLU(), nn.MaxPool1d(4)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(base_filters, base_filters*2, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(base_filters*2), nn.ReLU(), nn.MaxPool1d(4)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(base_filters*2, base_filters*4, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(base_filters*4), nn.ReLU(), nn.MaxPool1d(4)
        )
        self.conv4 = nn.Sequential(
            nn.Conv1d(base_filters*4, base_filters*8, kernel_size, padding=kernel_size//2),
            nn.BatchNorm1d(base_filters*8), nn.ReLU(), nn.MaxPool1d(4)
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

# ============================================================
# FUNCIONES AUXILIARES
# ============================================================
def get_class_list(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.lower().strip() for c in df.columns]
    classes = sorted(df[config.CSV_COL_LABEL].unique().tolist())
    if 'background' not in classes:
        classes = ['background'] + classes
    return classes

# ============================================================
# ENTRENAMIENTO CON PROGRESO VISUAL
# ============================================================
def train():
    class_list = get_class_list(config.POLY_CSV)
    print(f"Clases ({len(class_list)}): {class_list}")

    train_dataset = SoundEventDataset(
        csv_path=config.POLY_CSV,
        audio_dir=config.AUDIO_DIR,
        class_list=class_list,
        use_poly=True
    )
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE,
                              shuffle=True, num_workers=4)

    model = AuralNet1D(num_classes=len(class_list)).to(config.DEVICE)
    criterion = nn.BCELoss()
    optimizer = Adam(model.parameters(), lr=config.LEARNING_RATE,
                     weight_decay=config.WEIGHT_DECAY)

    print(f"\nIniciando entrenamiento en {config.DEVICE}...")
    print(f"Épocas: {config.EPOCHS}, Batch size: {config.BATCH_SIZE}, "
          f"Segmentos: {len(train_dataset)}")

    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0.0
        
        # Barra de progreso con tqdm
        pbar = tqdm(train_loader, desc=f"Época {epoch+1}/{config.EPOCHS}", 
                    unit="batch", ncols=100)
        
        for batch_idx, (audio, labels) in enumerate(pbar):
            audio = audio.to(config.DEVICE)
            labels = labels.to(config.DEVICE)

            optimizer.zero_grad()
            outputs = model(audio)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            
            # Actualizar barra con la pérdida actual
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / len(train_loader)
        print(f"Época {epoch+1}/{config.EPOCHS} completada - Loss promedio: {avg_loss:.4f}")

        # Guardar checkpoint cada 10 épocas
        if (epoch + 1) % 10 == 0:
            checkpoint_path = config.OUTPUT_DIR / f"auralnet_epoch{epoch+1}.pt"
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Checkpoint guardado: {checkpoint_path}")

    # Guardar modelo final
    final_path = config.OUTPUT_DIR / "auralnet_final.pt"
    torch.save(model.state_dict(), final_path)
    print(f"\nEntrenamiento finalizado. Modelo guardado en: {final_path}")

if __name__ == "__main__":
    train()