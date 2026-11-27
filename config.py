# config.py
# Configuración global del proyecto AuralNet (CNN 1D para SED)

from pathlib import Path

# ============================================================
# RUTAS DEL DATASET
# ============================================================
DS_ROOT = Path("/mnt/f/DATASETS/DataSED")
AUDIO_DIR = DS_ROOT / "SED_wav"
MONO_CSV = DS_ROOT / "SED_ground_truth" / "Monophonic_sound_detection.csv"
POLY_CSV = DS_ROOT / "SED_ground_truth" / "Polyphonic_sound_detection.csv"

# Directorio de salida para checkpoints y logs
OUTPUT_DIR = DS_ROOT / "auralnet_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# NOMBRES DE COLUMNAS EN EL CSV
# ============================================================
CSV_COL_FILENAME = "sound_name"
CSV_COL_ONSET = "start_time"
CSV_COL_OFFSET = "end_time"
CSV_COL_LABEL = "class_name"

# ============================================================
# PARÁMETROS DE AUDIO
# ============================================================
SAMPLE_RATE = 48000
DURATION = 10.0
HOP_DURATION = 5.0
N_SAMPLES = int(SAMPLE_RATE * DURATION)
USE_RAW_AUDIO = True

# Parámetros para el espectrograma (STFT)
N_FFT = 2048          # Tamaño de la ventana FFT
HOP_LENGTH = 512      # Desplazamiento entre ventanas (75% de solapamiento)
# Para la CNN 1D, podemos usar la señal de audio cruda o una representación
# tiempo-frecuencia aplanada. Usaremos la señal cruda (1D) directamente.
# Si se prefiere usar mel-espectrograma 2D, se puede adaptar la entrada.
USE_RAW_AUDIO = True

# ============================================================
# PARÁMETROS DEL MODELO
# ============================================================
#NUM_CLASSES = 22             # Número de clases de eventos sonoros (ajustar según el dataset)
IN_CHANNELS = 1              # Audio mono
BASE_FILTERS = 64            # Número de filtros en la primera capa
KERNEL_SIZE = 3              # Tamaño del kernel en las convoluciones 1D
DROPOUT = 0.3                # Dropout para regularización

# ============================================================
# PARÁMETROS DE ENTRENAMIENTO
# ============================================================
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 15                # Early stopping
DEVICE = "cuda"              # "cuda" o "cpu"

# ============================================================
# PARÁMETROS DE ETIQUETADO
# ============================================================
# Resolución temporal de las etiquetas (frames por segundo)
# Para CNN 1D, trabajamos con ventanas de audio y etiquetas a nivel de segmento.
# Si queremos detección a nivel de frame, podemos definir LABEL_FPS.
LABEL_FPS = 10               # Número de frames de etiqueta por segundo
FRAMES_PER_SEGMENT = int(DURATION * LABEL_FPS)  # 100 frames para 10 s

# Umbral para considerar una clase activa en un frame
ACTIVITY_THRESHOLD = 0.5