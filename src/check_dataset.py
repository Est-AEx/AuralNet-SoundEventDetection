# src/check_dataset.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import config
from src.dataset import SoundEventDataset

def main():
    df = pd.read_csv(config.POLY_CSV)
    df.columns = [c.lower().strip() for c in df.columns]
    print("Columnas del CSV:", df.columns.tolist())

    class_list = sorted(df[config.CSV_COL_LABEL].unique().tolist())
    if 'background' not in class_list:
        class_list = ['background'] + class_list
    print(f"Clases ({len(class_list)}): {class_list}")

    ds = SoundEventDataset(
        csv_path=config.POLY_CSV,
        audio_dir=config.AUDIO_DIR,
        class_list=class_list,
        use_poly=True
    )
    print(f"Total segmentos: {len(ds)}")

    for i in [0, 1, len(ds) // 2]:
        audio, labels = ds[i]
        print(f"\nSegmento {i}:")
        print(f"  Audio shape: {audio.shape}")
        print(f"  Labels shape: {labels.shape}")
        print(f"  Labels sum: {labels.sum().item()}")
        print(f"  Frames con background: {(labels[:, 0] > 0).sum().item()}")

if __name__ == "__main__":
    main()