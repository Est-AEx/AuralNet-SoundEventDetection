# src/dataset.py
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import librosa
from pathlib import Path
import config

class SoundEventDataset(Dataset):
    """
    Dataset para Sound Event Detection con CNN 1D.
    Carga segmentos de audio y genera etiquetas multi-hot por frame.
    Soporta la clase 'background' para frames sin eventos.
    """
    def __init__(self, csv_path, audio_dir, class_list, sample_rate=config.SAMPLE_RATE,
                 duration=config.DURATION, hop_duration=config.HOP_DURATION,
                 label_fps=config.LABEL_FPS, use_poly=True):
        self.audio_dir = Path(audio_dir)
        self.class_list = class_list
        self.class_to_idx = {c: i for i, c in enumerate(class_list)}
        self.sample_rate = sample_rate
        self.duration = duration
        self.hop_duration = hop_duration
        self.label_fps = label_fps
        self.frames_per_segment = int(duration * label_fps)
        self.use_poly = use_poly

        self.df = pd.read_csv(csv_path)
        self.df.columns = [c.lower().strip() for c in self.df.columns]

        required = [config.CSV_COL_FILENAME, config.CSV_COL_ONSET,
                    config.CSV_COL_OFFSET, config.CSV_COL_LABEL]
        for col in required:
            if col not in self.df.columns:
                raise ValueError(f"Columna '{col}' no encontrada. Columnas: {self.df.columns.tolist()}")

        self.segments = []
        for filename in self.df[config.CSV_COL_FILENAME].unique():
            audio_path = self.audio_dir / filename
            if not audio_path.exists():
                continue
            total_duration = librosa.get_duration(path=str(audio_path))
            n_segments = int((total_duration - self.duration) / self.hop_duration) + 1
            for i in range(n_segments):
                start = i * self.hop_duration
                self.segments.append((filename, start))

        print(f"Dataset cargado: {len(self.segments)} segmentos de "
              f"{len(self.df[config.CSV_COL_FILENAME].unique())} archivos.")
        print(f"Clases ({len(self.class_list)}): {self.class_list}")

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        filename, start_time = self.segments[idx]
        audio_path = self.audio_dir / filename

        y, sr = librosa.load(audio_path, sr=self.sample_rate,
                             offset=start_time, duration=self.duration)
        target_len = int(self.sample_rate * self.duration)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        else:
            y = y[:target_len]

        y = y / (np.max(np.abs(y)) + 1e-8)
        labels = self._get_labels(filename, start_time)

        audio_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(0)
        label_tensor = torch.tensor(labels, dtype=torch.float32)
        return audio_tensor, label_tensor

    def _get_labels(self, filename, start_time):
        end_time = start_time + self.duration
        events = self.df[self.df[config.CSV_COL_FILENAME] == filename]
        events = events[(events[config.CSV_COL_ONSET] < end_time) &
                        (events[config.CSV_COL_OFFSET] > start_time)]

        n_frames = self.frames_per_segment
        labels = np.zeros((n_frames, len(self.class_list)), dtype=np.float32)

        for _, row in events.iterrows():
            onset = max(row[config.CSV_COL_ONSET], start_time) - start_time
            offset = min(row[config.CSV_COL_OFFSET], end_time) - start_time
            start_frame = int(onset * self.label_fps)
            end_frame = int(offset * self.label_fps)
            start_frame = max(0, min(start_frame, n_frames - 1))
            end_frame = max(0, min(end_frame, n_frames))

            if start_frame >= end_frame:
                continue

            class_name = row[config.CSV_COL_LABEL]
            if class_name in self.class_to_idx:
                class_idx = self.class_to_idx[class_name]
                if self.use_poly:
                    labels[start_frame:end_frame, class_idx] = 1.0
                else:
                    labels[start_frame:end_frame, :] = 0.0
                    labels[start_frame:end_frame, class_idx] = 1.0

        # Marcar frames vacíos como background
        background_idx = self.class_to_idx.get('background', -1)
        if background_idx >= 0:
            empty_frames = (labels.sum(axis=1) == 0)
            labels[empty_frames, background_idx] = 1.0

        return labels