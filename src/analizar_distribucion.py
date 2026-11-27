# src/analizar_distribucion.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from tqdm import tqdm
import config
from src.dataset import SoundEventDataset

def main():
    df = pd.read_csv(config.POLY_CSV)
    df.columns = [c.lower().strip() for c in df.columns]
    class_list = sorted(df[config.CSV_COL_LABEL].unique().tolist())
    if 'background' not in class_list:
        class_list = ['background'] + class_list

    ds = SoundEventDataset(
        csv_path=config.POLY_CSV,
        audio_dir=config.AUDIO_DIR,
        class_list=class_list,
        use_poly=True
    )

    total_frames = 0
    frames_con_evento = 0
    frames_background = 0
    class_counts = np.zeros(len(class_list))

    # Recorrer TODOS los segmentos con barra de progreso
    for i in tqdm(range(len(ds)), desc="Analizando segmentos", unit="seg"):
        _, labels = ds[i]
        total_frames += labels.shape[0]
        frames_con_evento += (labels[:, 1:].sum(dim=1) > 0).sum().item()
        frames_background += (labels[:, 0] > 0).sum().item()
        class_counts += labels.sum(dim=0).numpy()

    print(f"\n--- Análisis de distribución (TODOS los {len(ds)} segmentos) ---")
    print(f"Frames totales: {total_frames}")
    print(f"Frames con eventos (excl. background): {frames_con_evento} "
          f"({100*frames_con_evento/total_frames:.1f}%)")
    print(f"Frames de background: {frames_background} "
          f"({100*frames_background/total_frames:.1f}%)")
    print(f"\nDistribución por clase:")
    
    # Ordenar por frecuencia (de mayor a menor)
    idx_sorted = np.argsort(-class_counts)
    for i in idx_sorted:
        pct = 100 * class_counts[i] / total_frames
        print(f"  {class_list[i]}: {class_counts[i]:.0f} frames ({pct:.2f}%)")

    # Guardar resultados en CSV
    results_df = pd.DataFrame({
        'clase': [class_list[i] for i in idx_sorted],
        'frames': [class_counts[i] for i in idx_sorted],
        'porcentaje': [100 * class_counts[i] / total_frames for i in idx_sorted]
    })
    output_path = config.OUTPUT_DIR / "distribucion_clases.csv"
    results_df.to_csv(output_path, index=False)
    print(f"\nResultados guardados en: {output_path}")

if __name__ == "__main__":
    main()