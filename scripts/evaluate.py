#!/usr/bin/env python
# Evaluacion final (por defecto sobre TEST) del mejor checkpoint de un run.
#   python scripts/evaluate.py --instrument guitar --model hybrid --size base
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import common as C
from models.inspect_utils import inspect_model, summarize


def main():
    p = argparse.ArgumentParser(description='Evalua un modelo AuralNet')
    p.add_argument('--instrument', required=True, choices=['bass', 'guitar'])
    p.add_argument('--model', required=True); p.add_argument('--size', default='base')
    p.add_argument('--split', default='test', choices=['val', 'test'])
    p.add_argument('--ckpt', default=None, help='por defecto <run>/best.pt')
    p.add_argument('--threshold', type=float, default=None, help='por defecto el elegido en validacion (thresholds.json)')
    p.add_argument('--data-dir', default=None); p.add_argument('--splits-dir', default=None)
    p.add_argument('--out-dir', default=None); p.add_argument('--device', default='cuda')
    a = p.parse_args()

    run_dir = (Path(a.out_dir) if a.out_dir else C.ROOT / 'runs' / a.instrument) / f'{a.model}_{a.size}'
    ckpt = Path(a.ckpt) if a.ckpt else run_dir / 'best.pt'
    device = C.pick_device(a.device)
    model, cfg, st = C.model_from_ckpt(ckpt, device)
    splits_dir = Path(a.splits_dir) if a.splits_dir else C.ROOT / 'data' / 'splits' / a.instrument
    if C.split_hash(splits_dir) != st['splits_hash']:
        print('[AVISO] los splits actuales NO coinciden con los usados al entrenar: resultados no comparables.')
    thr = a.threshold
    if thr is None:
        tf = run_dir / 'thresholds.json'
        thr = json.load(open(tf))['threshold'] if tf.exists() else cfg['decode']['threshold']
    recs, _ = C.read_split(splits_dir, a.split, a.instrument, a.data_dir)

    m = C.evaluate_split(model, recs, cfg, device, thr)

    # ---- rendimiento computacional
    x = torch.randn(1, model.audio['n_samples'], device=device)
    rows = inspect_model(model, x)
    s = summarize(model, rows)
    for _ in range(3):
        model(x)
    if device.type == 'cuda':
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(20):
        model(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    m.update(params=s['params'], macs_per_window=s['macs'], receptive_field_s=s['receptive_field_s'],
             latency_ms_per_window=(time.time() - t0) / 20 * 1000, window_s=model.audio['window_s'],
             peak_mem_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == 'cuda' else None,
             split=a.split, checkpoint=str(ckpt))
    out = run_dir / f'eval_{a.split}.json'
    json.dump(m, open(out, 'w'), indent=2, default=lambda o: None if o != o else str(o))

    show = ['note_p', 'note_r', 'note_f1', 'pitch_f1', 'note_offset_f1', 'position_acc', 'map50', 'map50_95',
            'onset_mae_ms', 'offset_mae_ms', 'dur_mae_ms', 'pluck_f1', 'expr_f1', 'mono_or_string_violations']
    print(f'\n== {a.instrument} {a.model}/{a.size} | {a.split} ({len(recs)} grabaciones) | umbral {thr} ==')
    for k in show:
        v = m[k]
        print(f'  {k:<28}{v:>10.4f}' if isinstance(v, float) else f'  {k:<28}{v:>10}')
    for k in ('recall_poly1', 'recall_poly2', 'recall_poly3plus'):
        print(f'  {k:<28}{m[k]:>10.4f}  (n={m["n_gt_" + k[7:]]})')
    print(f'  params={m["params"] / 1e6:.3f}M  MACs/ventana={m["macs_per_window"] / 1e9:.3f}G  latencia={m["latency_ms_per_window"]:.1f} ms/ventana de {m["window_s"]}s')
    print(f'\nGuardado en {out}')


if __name__ == '__main__':
    main()
