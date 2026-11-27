# src/check_data.py
import pandas as pd
import config
from pathlib import Path

def check_data():
    print("=== Verificando CSVs ===")
    for name, csv_path in [("MONO", config.MONO_CSV), ("POLY", config.POLY_CSV)]:
        if not csv_path.exists():
            print(f"ERROR: No existe {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        df.columns = [c.lower().strip() for c in df.columns]
        print(f"\n--- {name} ---")
        print(f"Columnas: {df.columns.tolist()}")
        print(f"Filas: {len(df)}")
        print(f"Clases únicas: {df[config.CSV_COL_LABEL].nunique()}")
        print(f"Primeras filas:\n{df.head()}")
        print(f"Archivos únicos: {df[config.CSV_COL_FILENAME].nunique()}")

        # Verificar que los audios existen
        missing = []
        for f in df[config.CSV_COL_FILENAME].unique()[:5]:
            audio_path = config.AUDIO_DIR / f
            if not audio_path.exists():
                missing.append(f)
        if missing:
            print(f"ADVERTENCIA: {len(missing)} audios no encontrados (ej. {missing})")
        else:
            print("OK: Primeros audios existen.")

if __name__ == "__main__":
    check_data()