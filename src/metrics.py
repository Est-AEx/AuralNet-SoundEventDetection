# src/metrics.py
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

def compute_metrics(y_true, y_pred, threshold=0.5):
    """
    Calcula métricas de clasificación multi-etiqueta a nivel de frame.
    y_true, y_pred: arrays (n_frames, n_classes)
    """
    y_true_bin = (y_true >= threshold).astype(int)
    y_pred_bin = (y_pred >= threshold).astype(int)

    precision = precision_score(y_true_bin, y_pred_bin, average='micro', zero_division=0)
    recall = recall_score(y_true_bin, y_pred_bin, average='micro', zero_division=0)
    f1 = f1_score(y_true_bin, y_pred_bin, average='micro', zero_division=0)

    return {"precision": precision, "recall": recall, "f1": f1}