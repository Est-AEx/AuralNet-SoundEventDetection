#!/usr/bin/env python
# Splits 70/15/15 SIN fuga de informacion a partir del CSV CONSOLIDADO (scripts/consolidate.py).
# No vuelve a parsear XML/JAMS: lee data/consolidated/annotations_consolidated.csv y guarda en cada
# split las rutas (relativas a la carpeta DATASETS) tal como figuran en ese consolidado.
#   python scripts/make_splits.py --instrument guitar
import argparse, csv, hashlib, json, random, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / 'data' / 'consolidated' / 'annotations_consolidated.csv'
SPLITS = ('train', 'val', 'test')
COLS = ['id', 'audio', 'annotation', 'group', 'duration', 'n_events', 'dataset', 'subset']
DEFAULT_GROUP_BY = {'bass': 'file', 'guitar': 'performer'}


def read_recordings(csv_path, instrument):
    """CSV consolidado (una fila por nota) -> una entrada por grabacion (agrega n_events)."""
    recs = {}
    with open(csv_path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['instrument'] != instrument:
                continue
            k = r['rec_id']
            if k not in recs:
                recs[k] = dict(id=k, audio=r['audio'], annotation=r['annotation'], dataset=r['dataset'], subset=r['subset'],
                               take=r['take'], performer=r['performer'], duration=float(r['duration_s']), n_events=0)
            recs[k]['n_events'] += 1
    return list(recs.values())


def group_key(r, group_by):
    """Unidad que nunca se parte entre train/val/test.
    file      : una toma (mic y mix de la misma toma de GuitarSet van juntos; en IDMT, cada archivo)
    performer : un guitarrista de GuitarSet (00..05); en IDMT, cada archivo
    parent    : un subconjunto completo (dataset/subcarpeta)
    top       : un dataset completo"""
    if group_by == 'file':
        return f"{r['dataset']}/{r['take']}"
    if group_by == 'performer':
        return f"{r['dataset']}/player{r['performer']}" if r['performer'] else f"{r['dataset']}/{r['take']}"
    if group_by == 'parent':
        return f"{r['dataset']}/{r['subset']}"
    if group_by == 'top':
        return r['dataset']
    raise ValueError(group_by)


def _split_one(rows, ratios, seed):
    groups = {}
    for r in rows:
        groups.setdefault(r['group'], []).append(r)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda k: -sum(r['duration'] for r in groups[k]))
    total = sum(r['duration'] for r in rows)
    got = {n: 0.0 for n in SPLITS}
    out = {n: [] for n in SPLITS}
    for i, k in enumerate(keys):
        d = sum(r['duration'] for r in groups[k])
        empty = [n for n in SPLITS if not out[n]]
        if empty and len(keys) - i <= len(empty):
            n = empty[0]
        else:
            n = max(SPLITS, key=lambda n: ratios[SPLITS.index(n)] * total - got[n])
        out[n] += groups[k]
        got[n] += d
    return out


def split_groups(rows, ratios=(0.70, 0.15, 0.15), seed=42, stratify='dataset'):
    """70/15/15 por duracion repartiendo GRUPOS completos. Con stratify='dataset' (o 'subset') cada
    dataset se reparte por separado, asi train/val/test contienen todos los datasets en proporcion."""
    strata = {}
    for r in rows:
        strata.setdefault(r[stratify] if stratify else '', []).append(r)
    out = {n: [] for n in SPLITS}
    for sk in sorted(strata):
        part = _split_one(strata[sk], ratios, seed)
        for n in SPLITS:
            out[n] += part[n]
    return out


def _rel_to_root(p):
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def write_splits(instrument, consolidated_csv, out_dir, group_by=None, seed=42, ratios=(0.70, 0.15, 0.15),
                 datasets_root=None, stratify='dataset'):
    group_by = group_by or DEFAULT_GROUP_BY[instrument]
    consolidated_csv = Path(consolidated_csv)
    recs = read_recordings(consolidated_csv, instrument)
    skipped = []
    if datasets_root and Path(datasets_root).exists():
        ok = []
        for r in recs:
            if (Path(datasets_root) / r['audio']).exists():
                ok.append(r)
            else:
                skipped.append(dict(audio=r['audio'], reason=f'el audio del consolidado no existe en {datasets_root}'))
        recs = ok
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    with open(out / 'skipped.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['audio', 'reason']); w.writeheader(); w.writerows(skipped)
    meta = dict(instrument=instrument, consolidated_csv=_rel_to_root(consolidated_csv),
                datasets_root=str(Path(datasets_root).resolve()) if datasets_root else '', group_by=group_by, stratify=stratify,
                seed=seed, ratios=ratios, n_skipped=len(skipped))

    if not recs:
        print(f'[aviso] {instrument}: 0 grabaciones en {consolidated_csv}. Ejecuta antes la seccion 1 (consolidacion).')
        for reason, n in Counter(s['reason'] for s in skipped).most_common(5):
            print(f'          {n:>5}  {reason}')
        meta['splits'] = {n: dict(n_recordings=0, n_groups=0, n_events=0, duration_s=0.0, datasets={}, ids=[]) for n in SPLITS}
        meta['sha1'] = '0' * 12
        json.dump(meta, open(out / 'splits.json', 'w'), indent=2)
        return meta

    for r in recs:
        r['group'] = group_key(r, group_by)
    sp = split_groups(recs, ratios, seed, None if stratify in (None, 'none') else stratify)
    for n, rs in sp.items():
        with open(out / f'{n}.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction='ignore'); w.writeheader()
            w.writerows(sorted(rs, key=lambda r: r['id']))
    g = {n: {r['group'] for r in rs} for n, rs in sp.items()}
    assert not (g['train'] & g['val'] or g['train'] & g['test'] or g['val'] & g['test']), 'FUGA: un grupo aparece en dos splits'
    meta['splits'] = {n: dict(n_recordings=len(rs), n_groups=len(g[n]), n_events=sum(r['n_events'] for r in rs),
                              duration_s=round(sum(r['duration'] for r in rs), 1),
                              datasets=dict(Counter(r['dataset'] for r in rs)),
                              ids=sorted(r['id'] for r in rs)) for n, rs in sp.items()}
    meta['consolidated_sha1'] = hashlib.sha1(consolidated_csv.read_bytes()).hexdigest()[:12]
    meta['sha1'] = hashlib.sha1(json.dumps(meta['splits'], sort_keys=True).encode()).hexdigest()[:12]
    json.dump(meta, open(out / 'splits.json', 'w'), indent=2)
    return meta


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Genera train/val/test a partir del CSV consolidado')
    ap.add_argument('--instrument', required=True, choices=['bass', 'guitar'])
    ap.add_argument('--consolidated', default=str(DEFAULT_CSV))
    ap.add_argument('--datasets-root', default=None, help='carpeta DATASETS (por defecto la de consolidation_meta.json)')
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--group-by', default=None, choices=['file', 'performer', 'parent', 'top'])
    ap.add_argument('--stratify', default='dataset', choices=['dataset', 'subset', 'none'])
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    root = a.datasets_root
    mf = Path(a.consolidated).with_name('consolidation_meta.json')
    if root is None and mf.exists():
        root = json.load(open(mf, encoding='utf-8')).get('datasets_root')
    m = write_splits(a.instrument, a.consolidated, a.out_dir or ROOT / 'data' / 'splits' / a.instrument,
                     a.group_by, a.seed, datasets_root=root, stratify=a.stratify)
    for n, s in m['splits'].items():
        print(f"{n:>5}: {s['n_recordings']:>5} grabaciones | {s['n_groups']:>5} grupos | {s['n_events']:>7} notas | {s['duration_s']:>9.1f} s | {s['datasets']}")
    print(f"omitidas: {m['n_skipped']} (ver skipped.csv) | sha1={m['sha1']}")
