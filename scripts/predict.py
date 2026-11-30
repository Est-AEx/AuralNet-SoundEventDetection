#!/usr/bin/env python
# Transcribe un audio a eventos (onset, offset, cuerda, traste, pitch, pluck, expr).
#   python scripts/predict.py --instrument guitar --model hybrid --size base --audio mi_toma.wav
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from models.instruments import INSTRUMENTS


def main():
    p = argparse.ArgumentParser(description='Transcribe un audio con un modelo AuralNet entrenado')
    p.add_argument('--instrument', required=True, choices=['bass', 'guitar'])
    p.add_argument('--model', required=True); p.add_argument('--size', default='base')
    p.add_argument('--audio', required=True); p.add_argument('--ckpt', default=None)
    p.add_argument('--threshold', type=float, default=None)
    p.add_argument('--out-dir', default=None, help='raiz de runs (por defecto runs/<instrumento>)')
    p.add_argument('--output', default=None, help='prefijo de salida; escribe .csv y .json')
    p.add_argument('--device', default='cuda')
    a = p.parse_args()

    run_dir = (Path(a.out_dir) if a.out_dir else C.ROOT / 'runs' / a.instrument) / f'{a.model}_{a.size}'
    ckpt = Path(a.ckpt) if a.ckpt else run_dir / 'best.pt'
    device = C.pick_device(a.device)
    model, cfg, _ = C.model_from_ckpt(ckpt, device)
    thr = a.threshold
    if thr is None:
        tf = run_dir / 'thresholds.json'
        thr = json.load(open(tf))['threshold'] if tf.exists() else cfg['decode']['threshold']
    wav = C.load_audio(a.audio, model.audio['sample_rate'])
    ev, viol = C.predict_recording(model, wav, cfg, device, thr)
    inst = INSTRUMENTS[a.instrument]
    rows = [dict(onset=round(e['onset'], 3), offset=round(e['offset'], 3), string=e['string'], fret=e['fret'],
                 pitch=e['pitch'], pluck=inst['pluck'][e['pluck']], expr=inst['expr'][e['expr']], score=round(e['score'], 3)) for e in ev]
    print(f'{len(rows)} notas (umbral {thr}; {viol} candidatos descartados por restricciones fisicas)')
    print(f"{'onset':>8} {'offset':>8} {'cuerda':>6} {'traste':>6} {'pitch':>5} {'pluck':>5} {'expr':>5} {'score':>6}")
    for r in rows:
        print(f"{r['onset']:>8.3f} {r['offset']:>8.3f} {r['string']:>6} {r['fret']:>6} {r['pitch']:>5} {r['pluck']:>5} {r['expr']:>5} {r['score']:>6.3f}")
    if a.output:
        with open(a.output + '.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['onset']); w.writeheader(); w.writerows(rows)
        json.dump(rows, open(a.output + '.json', 'w'), indent=2)
        print(f'Guardado: {a.output}.csv / .json')


if __name__ == '__main__':
    main()
