"""Configuración central de AuralNet.

El proyecto migró de detección de eventos sonoros (SED) a transcripción musical
de notas y posición en el diapasón para bajo (monofónico) y guitarra
(monofónico y polifónico).

Los datasets permanecen fuera de Git. Se pueden sobrescribir con la variable
de entorno AURALNET_DATASETS_DIR.
"""
from pathlib import Path
import os

# ============================================================
# RAÍZ DEL PROYECTO Y DATASETS
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent

_candidates = [
    Path("/mnt/f/DATASETS"),          # WSL/Linux con unidad F montada
    Path("F:/DATASETS"),              # Windows
    PROJECT_ROOT.parent / "DATASETS", # DATASETS junto al repositorio
]
_env_root = os.getenv("AURALNET_DATASETS_DIR")
DATASETS_ROOT = (
    Path(_env_root).expanduser() if _env_root
    else next((p for p in _candidates if p.exists()), _candidates[0])
)

# ============================================================
# DATASETS ESPECÍFICOS
# ============================================================
# Bajo (monofónico): IDMT-SMT-BASS-SINGLE-TRACKS
BASS_DATASET_NAME = "IDMT-SMT-BASS-SINGLE-TRACKS"
BASS_DATASET_ROOT = DATASETS_ROOT / BASS_DATASET_NAME

# Guitarra (monofónico y polifónico): IDMT-SMT-GUITAR
GUITAR_DATASET_NAME = "IDMT-SMT-GUITAR"
GUITAR_DATASET_ROOT = DATASETS_ROOT / GUITAR_DATASET_NAME

# (Reservado para futuros datasets)
# THIRD_DATASET_NAME = "..."
# THIRD_DATASET_ROOT = DATASETS_ROOT / THIRD_DATASET_NAME

# ============================================================
# DIRECTORIOS INTERNOS DEL PROYECTO
# ============================================================
DATA_ROOT = PROJECT_ROOT / "data"
PROCESSED_ROOT = DATA_ROOT / "processed"
SPLITS_ROOT = DATA_ROOT / "splits"
RESULTS_ROOT = PROJECT_ROOT / "results"
CHECKPOINTS_ROOT = PROJECT_ROOT / "checkpoints"

for _p in (PROCESSED_ROOT, SPLITS_ROOT, RESULTS_ROOT, CHECKPOINTS_ROOT):
    _p.mkdir(parents=True, exist_ok=True)

# ============================================================
# PARÁMETROS DE AUDIO (calidad CD)
# ============================================================
SAMPLE_RATE = 44100          # Calidad CD (Hz)
BIT_DEPTH = 16               # Bits (los datasets usan 16 o 24)
DURATION = 10.0              # Duración de ventana de análisis (s)
HOP_DURATION = 5.0           # Desplazamiento entre ventanas (s)
N_SAMPLES = int(SAMPLE_RATE * DURATION)

# ============================================================
# PARÁMETROS DE CQT (para visualización y modelos)
# ============================================================
BINS_PER_OCTAVE = 12         # 12 semitonos por octava
FMIN_HZ = 20.0               # Frecuencia mínima de la CQT
A4_HZ = 440.0                # Referencia de afinación
HOP_LENGTH = 256             # Hop de la CQT (muestras)

# ============================================================
# PARÁMETROS DEL MODELO (CNN 1D)
# ============================================================
NUM_CLASSES_PITCH = 128      # MIDI pitch 0-127
NUM_STRINGS_BASS = 4         # E, A, D, G
NUM_FRETS_BASS = 24          # Trastes (0-24)
NUM_STRINGS_GUITAR = 6       # E, A, D, G, B, E
NUM_FRETS_GUITAR = 24
PLUCKING_STYLES = ["FS", "PK", "MU", "SP", "ST"]  # Bajo (5)
EXPRESSION_STYLES_BASS = ["NO", "HA", "DN", "BE", "VI", "SL"]  # Bajo (6)
EXPRESSION_STYLES_GUITAR = ["BE", "DN", "FL", "HA", "NO", "SL", "ST", "TR", "VI"]  # Guitarra (9)

BASE_FILTERS = 64
KERNEL_SIZE = 3
DROPOUT = 0.3

# ============================================================
# PARÁMETROS DE ENTRENAMIENTO
# ============================================================
BATCH_SIZE = 16
EPOCHS = 350
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 50
DEVICE = "cuda"  # "cuda" o "cpu"

# ============================================================
# PARÁMETROS DE ETIQUETADO
# ============================================================
LABEL_FPS = 10               # Frames de etiqueta por segundo
FRAMES_PER_SEGMENT = int(DURATION * LABEL_FPS)
ACTIVITY_THRESHOLD = 0.5

# ============================================================
# PARÁMETROS DE VISUALIZACIÓN
# ============================================================
PLOT_MAX_SECONDS = 12.0
DEFAULT_CMAP = "gray"
NOISE_SNR_DB = 15.0