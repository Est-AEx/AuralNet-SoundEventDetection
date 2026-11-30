#!/usr/bin/env python
# Preprocesamiento: empareja audios <-> anotaciones de TODOS los datasets y los consolida en UN solo CSV
# (una fila por nota; rutas relativas a la carpeta DATASETS). Sin torch.
#   * IDMT-SMT-GUITAR / IDMT-SMT-BASS : XML (<event> con onsetSec, offsetSec, stringNumber, fretNumber, ...)
#   * GuitarSet                        : JAMS (namespace note_midi, una anotacion por cuerda)
#   python scripts/consolidate.py --datasets-dir /mnt/f/DATASETS
import argparse, json, os, re, sys, wave
from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIO_EXT = ('.wav', '.flac')
DEFAULT_CSV = ROOT / 'data' / 'consolidated' / 'annotations_consolidated.csv'

# Copia minima de models/instruments.py (el notebook comprueba que coinciden).
# cuerda 1 = la mas grave; pitch = afinacion[cuerda - 1] + traste.
SPECS = {
    'bass':   dict(strings=4, frets=24, tuning=[28, 33, 38, 43]),
    'guitar': dict(strings=6, frets=24, tuning=[40, 45, 50, 55, 59, 64]),
}

# nombre -> carpeta dentro de DATASETS, instrumento y formato de anotacion
DATASETS = {
    'GuitarSet':       dict(instrument='guitar', folder='GuitarSet',                   fmt='jams'),
    'IDMT-SMT-GUITAR': dict(instrument='guitar', folder='IDMT-SMT-GUITAR',             fmt='xml'),
    'IDMT-SMT-BASS':   dict(instrument='bass',   folder='IDMT-SMT-BASS-SINGLE-TRACKS', fmt='xml'),
}

COLUMNS = ['dataset', 'subset', 'instrument', 'rec_id', 'take', 'performer', 'audio', 'annotation',
           'sample_rate', 'duration_s', 'onset', 'offset', 'string', 'fret', 'pitch', 'pluck', 'expr']
SKIP_COLUMNS = ['dataset', 'audio', 'annotation', 'reason']
STR_COLS = {c: str for c in ('dataset', 'subset', 'instrument', 'rec_id', 'take', 'performer', 'audio', 'annotation', 'pluck', 'expr')}


# ------------------------------------------------------------------ utilidades
def load(csv_path):
    """Lee el CSV consolidado conservando las columnas de texto como texto ('00' sigue siendo '00')."""
    return pd.read_csv(csv_path, dtype=STR_COLS, keep_default_na=False)


def audio_info(path):
    """(duracion en s, sample rate)."""
    try:
        import soundfile as sf
        i = sf.info(str(path))
        return i.frames / i.samplerate, int(i.samplerate)
    except ImportError:
        with wave.open(str(path), 'rb') as w:
            return w.getnframes() / w.getframerate(), int(w.getframerate())


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _tag(e):
    return e.tag.split('}')[-1].lower()


def _get(d, *names):
    for n in names:
        v = d.get(n)
        if v not in (None, ''):
            return v
    return None


# ----------------------------------------------------------------- parser XML (IDMT)
_ALIASES = {
    'onset':  ('onsetsec', 'onset', 'onsettime', 'start', 'starttime', 'begin'),
    'offset': ('offsetsec', 'offset', 'offsettime', 'end', 'endtime', 'stop'),
    'dur':    ('durationsec', 'duration', 'dur', 'length', 'len'),
    'pitch':  ('pitch', 'note', 'midi', 'midipitch', 'midinote'),
    'string': ('stringnumber', 'string', 'stringnum', 'str', 'stringid'),
    'fret':   ('fretnumber', 'fret', 'fretnum', 'frt', 'fretid'),
    'pluck':  ('excitationstyle', 'pluckingstyle', 'plucking', 'pluck', 'excitation'),
    'expr':   ('expressionstyle', 'expression', 'expr', 'articulation'),
}


def parse_xml(path, instrument):
    """XML estilo IDMT -> lista de notas (dict). Tolerante a mayusculas, atributos y nombres alternativos.
    Descarta (y cuenta) eventos sin posicion cuerda/traste: el modelo predice posiciones, no solo pitch."""
    spec = SPECS[instrument]
    root = ET.parse(str(path)).getroot()
    notes, st = [], dict(invalid=0, no_position=0)
    for ev in root.iter():
        if _tag(ev) not in ('event', 'note'):
            continue
        d = {k.lower(): (v or '').strip() for k, v in ev.attrib.items()}
        for c in ev:
            d[_tag(c)] = (c.text or '').strip()
        onset, offset = _num(_get(d, *_ALIASES['onset'])), _num(_get(d, *_ALIASES['offset']))
        dur = _num(_get(d, *_ALIASES['dur']))
        if offset is None and onset is not None and dur is not None:
            offset = onset + dur
        string, fret = _num(_get(d, *_ALIASES['string'])), _num(_get(d, *_ALIASES['fret']))
        pitch = _num(_get(d, *_ALIASES['pitch']))
        if None in (onset, offset, string, fret):
            if None not in (onset, offset, pitch):
                st['no_position'] += 1
            else:
                st['invalid'] += 1
            continue
        string, fret = int(round(string)), int(round(fret))
        if offset <= onset or not (1 <= string <= spec['strings'] and 0 <= fret <= spec['frets']):
            st['invalid'] += 1
            continue
        pl, ex = _get(d, *_ALIASES['pluck']), _get(d, *_ALIASES['expr'])
        notes.append(dict(onset=onset, offset=offset, string=string, fret=fret,
                          pitch=int(round(pitch)) if pitch is not None else spec['tuning'][string - 1] + fret,
                          pluck=(pl or '').upper(), expr=(ex or '').upper()))
    notes.sort(key=lambda n: (n['onset'], n['string']))
    return notes, st


# ---------------------------------------------------------------- parser JAMS (GuitarSet)
def _jams_obs(data):
    if isinstance(data, dict):                       # formato denso {'time': [...], 'duration': [...], 'value': [...]}
        yield from zip(data.get('time', []), data.get('duration', []), data.get('value', []))
    else:                                            # formato disperso [{'time':..,'duration':..,'value':..}, ...]
        for o in data:
            yield (o.get('time'), o.get('duration'), o.get('value')) if isinstance(o, dict) else (o[0], o[1], o[2])


def parse_jams(path, instrument='guitar'):
    """GuitarSet: cada anotacion note_midi corresponde a una cuerda (data_source '0'..'5', 0 = Mi grave).
    cuerda = data_source + 1; traste = MIDI redondeado - afinacion de esa cuerda."""
    spec = SPECS[instrument]
    with open(path, encoding='utf-8') as f:
        j = json.load(f)
    anns = [a for a in j.get('annotations', []) if a.get('namespace') == 'note_midi']
    notes, st = [], dict(invalid=0, out_of_range=0)
    for k, a in enumerate(anns):
        try:
            idx = int(str((a.get('annotation_metadata') or {}).get('data_source')).strip())
        except ValueError:
            idx = k
        if not 0 <= idx < spec['strings']:
            st['invalid'] += 1
            continue
        for t, d, v in _jams_obs(a.get('data', [])):
            t, d, v = _num(t), _num(d), _num(v)
            if None in (t, d, v) or d <= 0:
                st['invalid'] += 1
                continue
            pitch = int(round(v))
            fret = pitch - spec['tuning'][idx]
            if not 0 <= fret <= spec['frets']:
                st['out_of_range'] += 1
                continue
            notes.append(dict(onset=t, offset=t + d, string=idx + 1, fret=fret, pitch=pitch, pluck='', expr=''))
    notes.sort(key=lambda n: (n['onset'], n['string']))
    return notes, st


# ------------------------------------------------------------ emparejamiento audio <-> anotacion
def find_pairs(root):
    """Pares (carpeta audio/, carpeta annotation/ hermana) en cualquier nivel bajo root.
    Cubre IDMT-SMT-GUITAR/dataset1/<subcarpeta>/{audio,annotation}, dataset2/{...}, etc."""
    pairs = []
    for dp, dns, _ in os.walk(root):
        for dn in list(dns):
            if dn.lower() != 'audio':
                continue
            ann = next((s for s in sorted(Path(dp).iterdir())
                        if s.is_dir() and s.name.lower() in ('annotation', 'annotations')), None)
            if ann is not None:
                pairs.append((Path(dp) / dn, ann))
        dns[:] = [d for d in dns if d.lower() != 'audio']
    return sorted(pairs)


def _subset(root, adir):
    if adir == root:
        return '(raiz)'
    rel = adir.parent.relative_to(root).as_posix()
    return '(raiz)' if rel == '.' else rel


def _record(name, subset, inst, a, datasets_dir, root, x, performer, take, dur, sr):
    return dict(dataset=name, subset=subset, instrument=inst,
                rec_id=a.relative_to(datasets_dir).with_suffix('').as_posix(), take=take, performer=performer,
                audio=a.relative_to(datasets_dir).as_posix(), annotation=x.relative_to(datasets_dir).as_posix(),
                sample_rate=sr, duration_s=dur)


def _consolidate_xml(name, spec, datasets_dir):
    inst, root = spec['instrument'], datasets_dir / spec['folder']
    rows, skipped, seen = [], [], set()
    pairs = find_pairs(root) or [(root, root)]        # sin audio/+annotation/: empareja por nombre en todo el arbol
    for adir, ann_dir in pairs:
        subset = _subset(root, adir)
        by_rel, by_name = {}, {}
        for x in sorted(p for p in ann_dir.rglob('*') if p.suffix.lower() == '.xml'):
            by_rel[x.relative_to(ann_dir).with_suffix('').as_posix().lower()] = x
            by_name.setdefault(x.stem.lower(), x)
        for a in sorted(p for p in adir.rglob('*') if p.suffix.lower() in AUDIO_EXT):
            rel = a.relative_to(datasets_dir).as_posix()
            rec_id = a.relative_to(datasets_dir).with_suffix('').as_posix()
            if rec_id in seen:
                skipped.append(dict(dataset=name, audio=rel, annotation='', reason='audio duplicado (mismo nombre, otra extension)'))
                continue
            seen.add(rec_id)
            x = by_rel.get(a.relative_to(adir).with_suffix('').as_posix().lower()) or by_name.get(a.stem.lower())
            if x is None:
                skipped.append(dict(dataset=name, audio=rel, annotation='', reason='sin XML en el annotation/ hermano'))
                continue
            xr = x.relative_to(datasets_dir).as_posix()
            try:
                notes, st = parse_xml(x, inst)
            except Exception as ex:
                skipped.append(dict(dataset=name, audio=rel, annotation=xr, reason=f'XML ilegible: {ex}'))
                continue
            if not notes:
                skipped.append(dict(dataset=name, audio=rel, annotation=xr,
                                    reason=f'0 notas validas (sin cuerda/traste {st["no_position"]}, invalidas {st["invalid"]})'))
                continue
            try:
                dur, sr = audio_info(a)
            except Exception as ex:
                skipped.append(dict(dataset=name, audio=rel, annotation=xr, reason=f'audio ilegible: {ex}'))
                continue
            rec = _record(name, subset, inst, a, datasets_dir, root, x, '', a.relative_to(root).with_suffix('').as_posix(), dur, sr)
            rows += [dict(rec, **n) for n in notes]
    return rows, skipped


_GS_AUDIO = re.compile(r'^(?P<take>.+?)_(?P<kind>hex_cln|hex|mic|mix)$')


def _consolidate_guitarset(name, spec, datasets_dir, kinds):
    """GuitarSet: <toma>.jams (annotation_jams/comp_jams|solo_jams) <-> audio/<toma>_{mic,mix,hex,hex_cln}.wav.
    Cada tipo de audio pedido en `kinds` es una grabacion distinta con las MISMAS notas; todas comparten
    'take' y 'performer' para que el split nunca las separe."""
    inst, root = spec['instrument'], datasets_dir / spec['folder']
    rows, skipped, by_take, jams = [], [], {}, []
    for p in sorted(root.rglob('*')):
        if p.suffix.lower() in AUDIO_EXT:
            m = _GS_AUDIO.match(p.stem)
            take, kind = (m.group('take'), m.group('kind')) if m else (p.stem, '')
            by_take.setdefault(take, {}).setdefault(kind, p)
        elif p.suffix.lower() == '.jams':
            jams.append(p)
    for j in jams:
        take = j.stem
        avail = by_take.get(take, {})
        ok = [k for k in kinds if k in avail]
        jr = j.relative_to(datasets_dir).as_posix()
        if not ok:
            skipped.append(dict(dataset=name, audio='', annotation=jr,
                                reason=f'sin audio de tipo {list(kinds)}; disponibles: {sorted(k or "-" for k in avail) or "ninguno"}'))
            continue
        try:
            notes, st = parse_jams(j, inst)
        except Exception as ex:
            skipped.append(dict(dataset=name, audio='', annotation=jr, reason=f'JAMS ilegible: {ex}'))
            continue
        if not notes:
            skipped.append(dict(dataset=name, audio='', annotation=jr, reason=f'0 notas validas (fuera de rango {st["out_of_range"]}, invalidas {st["invalid"]})'))
            continue
        last = take.rsplit('_', 1)[-1].lower()
        subset = last if last in ('comp', 'solo') else j.parent.name
        for k in ok:
            a = avail[k]
            try:
                dur, sr = audio_info(a)
            except Exception as ex:
                skipped.append(dict(dataset=name, audio=a.relative_to(datasets_dir).as_posix(), annotation=jr, reason=f'audio ilegible: {ex}'))
                continue
            rec = _record(name, subset, inst, a, datasets_dir, root, j, take.split('_')[0], take, dur, sr)
            rows += [dict(rec, **n) for n in notes]
    return rows, skipped


# --------------------------------------------------------------------------- principal
def consolidate(datasets_dir, datasets=None, out_csv=None, guitarset_kinds=('mic', 'mix'), verbose=True):
    """Devuelve (df_notas, df_omitidas). Si out_csv: escribe el CSV consolidado, consolidation_skipped.csv
    y consolidation_meta.json (con la carpeta DATASETS usada) en la misma carpeta."""
    datasets_dir = Path(datasets_dir)
    rows, skipped = [], []
    for name in (datasets or list(DATASETS)):
        spec = DATASETS[name]
        if not (datasets_dir / spec['folder']).exists():
            print(f'[omitido] {name}: no existe {datasets_dir / spec["folder"]}')
            continue
        r, s = (_consolidate_guitarset(name, spec, datasets_dir, tuple(guitarset_kinds)) if spec['fmt'] == 'jams'
                else _consolidate_xml(name, spec, datasets_dir))
        rows += r
        skipped += s
        if verbose:
            n_rec = len({x['rec_id'] for x in r})
            print(f'{name:<16} {n_rec:>6} grabaciones | {len(r):>7} notas | {len(s):>5} omitidas')
    df = pd.DataFrame(rows, columns=COLUMNS)
    if len(df):
        df = df.sort_values(['dataset', 'rec_id', 'onset', 'string'], kind='stable').reset_index(drop=True)
        df['onset'], df['offset'], df['duration_s'] = df['onset'].round(4), df['offset'].round(4), df['duration_s'].round(3)
    sk = pd.DataFrame(skipped, columns=SKIP_COLUMNS)
    if out_csv:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False, encoding='utf-8')
        sk.to_csv(out_csv.with_name('consolidation_skipped.csv'), index=False, encoding='utf-8')
        meta = dict(datasets_root=str(datasets_dir.resolve()), datasets=list(datasets or DATASETS), guitarset_audio_kinds=list(guitarset_kinds),
                    n_recordings=int(df.rec_id.nunique()) if len(df) else 0, n_notes=int(len(df)), n_skipped=int(len(sk)))
        with open(out_csv.with_name('consolidation_meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2)
        if verbose:
            print(f'CSV consolidado: {out_csv}  ({len(df)} notas, {meta["n_recordings"]} grabaciones)')
    return df, sk


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Consolida las anotaciones de todos los datasets en un solo CSV')
    ap.add_argument('--datasets-dir', required=True, help='carpeta que contiene GuitarSet/, IDMT-SMT-GUITAR/, IDMT-SMT-BASS-SINGLE-TRACKS/')
    ap.add_argument('--out', default=str(DEFAULT_CSV))
    ap.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument('--guitarset-kinds', default='mic,mix', help="tipos de audio de GuitarSet: mic,mix,hex,hex_cln")
    a = ap.parse_args()
    consolidate(a.datasets_dir, a.datasets, a.out, [k.strip() for k in a.guitarset_kinds.split(',') if k.strip()])
