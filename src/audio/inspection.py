"""Lectura parcial e inventario de audio para exploración."""
from pathlib import Path
from math import gcd
import soundfile as sf
from scipy.signal import resample_poly
AUDIO_EXTENSIONS = {'.wav', '.flac', '.ogg', '.aiff', '.aif'}
def find_audio_files(root):
    root = Path(root)
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS) if root.exists() else []
def audio_metadata(path):
    i = sf.info(str(path))
    return {'file': str(path), 'sample_rate': i.samplerate, 'channels': i.channels, 'frames': i.frames, 'duration_s': i.duration, 'format': i.format, 'subtype': i.subtype}
def load_audio_segment(path, start_s=0.0, duration_s=None, target_sr=None, mono=True):
    path = Path(path); info = sf.info(str(path)); sr = info.samplerate
    start_frame = max(0, int(start_s * sr)); frames = -1 if duration_s is None else max(0, int(duration_s * sr))
    x, sr = sf.read(str(path), start=start_frame, frames=frames, dtype='float32', always_2d=True)
    if mono and x.shape[1] > 1: x = x.mean(axis=1)
    elif x.shape[1] == 1: x = x[:, 0]
    if target_sr and target_sr != sr:
        g = gcd(int(sr), int(target_sr)); x = resample_poly(x, target_sr//g, sr//g).astype('float32'); sr = target_sr
    return x, sr, start_frame / info.samplerate
