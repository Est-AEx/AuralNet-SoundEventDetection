#!/usr/bin/env python
# Preprocesamiento: empareja audios <-> anotaciones de TODOS los datasets y los consolida en UN solo CSV
# (una fila por nota; rutas relativas a la carpeta DATASETS). Sin torch.
#   * IDMT-SMT-GUITAR / IDMT-SMT-BASS : XML (<event> con onsetSec, offsetSec, stringNumber, fretNumber, ...)
#   * IDMT-SMT-GUITAR/dataset4         : annotation/{chords/*.csv, patterns/*.txt} (anidado; ver parse_table)
#   * GuitarSet                        : JAMS (namespace note_midi, una anotacion por cuerda)
# Las anotaciones SIN cuerda/traste (solo onsets / acordes / patrones) no sirven para supervisar la posicion:
# no entran al CSV principal, se guardan aparte en annotations_weak.csv y se informan con su motivo.
#   python scripts/consolidate.py --datasets-dir /mnt/f/DATASETS
import argparse, json, os, re, sys, wave
from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIO_EXT = ('.wav', '.flac')
ANN_EXT = ('.xml', '.csv', '.txt')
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
SKIP_COLUMNS = ['dataset', 'subset', 'audio', 'annotation', 'reason']
WEAK_COLUMNS = ['dataset', 'subset', 'instrument', 'rec_id', 'audio', 'annotation', 'kind', 'sample_rate', 'duration_s', 't0', 't1', 'label', 'raw']
STR_COLS = {c: str for c in ('dataset', 'subset', 'instrument', 'rec_id', 'take', 'performer', 'audio', 'annotation', 'pluck', 'expr')}
WEAK_STR = {c: str for c in ('dataset', 'subset', 'instrument', 'rec_id', 'audio', 'annotation', 'kind', 'label', 'raw')}


# ------------------------------------------------------------------ utilidades
def load(csv_path):
    """Lee el CSV consolidado conservando las columnas de texto como texto ('00' sigue siendo '00')."""
    return pd.read_csv(csv_path, dtype=STR_COLS, keep_default_na=False)


def load_weak(csv_path):
    return pd.read_csv(csv_path, dtype=WEAK_STR, keep_default_na=False)


def _skip(name, subset, audio, ann, reason):
    return dict(dataset=name, subset=subset, audio=audio, annotation=ann, reason=reason)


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


# ----------------------------------------------------------- parser tabular (CSV / TXT, p. ej. IDMT dataset4)
_NUM_RE = re.compile(r'^[-+]?(?:\d+[.,]?\d*|[.,]\d+)(?:[eE][-+]?\d+)?$')
_TBL_ALIASES = dict(
    onset=('onset', 'onsetsec', 'onsettime', 'time', 'timestamp', 'start', 'starttime', 'begin', 'position', 'sec', 'seconds', 't'),
    offset=('offset', 'offsetsec', 'offsettime', 'end', 'endtime', 'stop'),
    dur=('duration', 'durationsec', 'dur', 'length', 'len'),
    pitch=('pitch', 'midi', 'midipitch', 'midinote'),
    string=('string', 'stringnumber', 'stringnum', 'str', 'stringid'),
    fret=('fret', 'fretnumber', 'fretnum', 'frt', 'fretid'),
    label=('chord', 'chordname', 'label', 'name', 'class', 'symbol', 'annotation', 'type'),
)


def _is_num(tok):
    return bool(_NUM_RE.match(tok.strip()))


def _to_num(tok):
    return float(tok.strip().replace(',', '.'))


def _read_rows(path):
    """Lee un CSV/TXT sin saber el formato: detecta el separador (, ; tab | o espacios) y descarta comentarios."""
    raw = Path(path).read_text(encoding='utf-8-sig', errors='replace')
    lines = [l.strip() for l in raw.splitlines()]
    lines = [l for l in lines if l and not l.startswith(('#', '//'))]
    if not lines:
        return [], None
    delim = None
    for d in (';', '\t', '|', ','):          # la coma al final: puede ser separador decimal (0,5) en archivos con ';'
        counts = [len(l.split(d)) for l in lines[:100]]
        mode = max(set(counts), key=counts.count)
        if mode > 1 and counts.count(mode) >= 0.8 * len(counts):
            delim = d
            break
    rows = [[t.strip().strip('"\'') for t in l.split(delim)] for l in lines] if delim else [l.split() for l in lines]
    return rows, delim


def parse_table(path, instrument):
    """CSV/TXT -> (notas con posicion, filas debiles, info).
    * Si hay cabecera con onset + (offset|duracion) + cuerda + traste -> notas completas (entran al consolidado).
    * En cualquier otro caso (solo tiempos, acordes, longitudes de patron...) las filas son DEBILES: se guardan
      como t0 (primer numero), t1 (segundo), label (texto, p. ej. el acorde) y raw (la linea original)."""
    spec = SPECS[instrument]
    rows, delim = _read_rows(path)
    info = dict(n_rows=0, header=None, delimiter=delim, roles={}, positional=False)
    if not rows:
        return [], [], info
    header = None
    if len(rows) > 1 and not any(_is_num(t) for t in rows[0]):
        header, rows = rows[0], rows[1:]
    roles = {}
    if header:
        norm = [re.sub(r'[^a-z0-9]', '', h.lower()) for h in header]
        for role, names in _TBL_ALIASES.items():
            for j, h in enumerate(norm):
                if h in names and j not in roles.values():
                    roles[role] = j
                    break
    positional = all(r in roles for r in ('onset', 'string', 'fret')) and ('offset' in roles or 'dur' in roles)
    info.update(header=header, roles=roles, n_rows=len(rows))

    def val(r, role):
        j = roles.get(role)
        return _to_num(r[j]) if j is not None and j < len(r) and _is_num(r[j]) else None

    notes, weak = [], []
    for r in rows:
        if roles:
            t0, t1 = val(r, 'onset'), (val(r, 'offset') if 'offset' in roles else None)
            j = roles.get('label')
            label = r[j] if j is not None and j < len(r) else ' '.join(t for t in r if not _is_num(t))
        else:
            nums = [_to_num(t) for t in r if _is_num(t)]
            t0, t1 = (nums[0] if nums else None), (nums[1] if len(nums) > 1 else None)
            label = ' '.join(t for t in r if not _is_num(t))
        if positional:
            on, off, dur = val(r, 'onset'), val(r, 'offset'), val(r, 'dur')
            off = off if off is not None else (on + dur if on is not None and dur is not None else None)
            st, fr, pi = val(r, 'string'), val(r, 'fret'), val(r, 'pitch')
            if None not in (on, off, st, fr) and off > on and 1 <= round(st) <= spec['strings'] and 0 <= round(fr) <= spec['frets']:
                st, fr = int(round(st)), int(round(fr))
                notes.append(dict(onset=on, offset=off, string=st, fret=fr, pitch=int(round(pi)) if pi is not None else spec['tuning'][st - 1] + fr, pluck='', expr=''))
                continue
        weak.append(dict(t0=t0, t1=t1, label=label, raw=(delim or ' ').join(r)[:200]))
    info['positional'] = bool(notes)
    if notes:
        weak = []
    notes.sort(key=lambda n: (n['onset'], n['string']))
    return notes, weak, info


def inspect_annotation(path, instrument='guitar', n=6):
    """Para diagnostico: primeras lineas tal cual + lo que detecto el parser."""
    text = Path(path).read_text(encoding='utf-8-sig', errors='replace').splitlines()
    notes, weak, info = parse_table(path, instrument)
    return dict(first_lines=text[:n], n_lines=len(text), n_notes=len(notes), n_weak=len(weak), **info)


# ------------------------------------------------------------ emparejamiento audio <-> anotacion
def find_pairs(root):
    """Pares (carpeta audio/, carpeta annotation/ hermana o None) en cualquier nivel bajo root.
    Cubre IDMT-SMT-GUITAR/dataset1/<subcarpeta>/{audio,annotation}, dataset2/..., y tambien dataset4:
    dataset4/<guitarra>/<fast|slow>/<genero>/{audio,annotation}, donde annotation/ tiene subcarpetas chords/ y patterns/."""
    pairs = []
    for dp, dns, _ in os.walk(root):
        for dn in list(dns):
            if dn.lower() != 'audio':
                continue
            ann = next((s for s in sorted(Path(dp).iterdir())
                        if s.is_dir() and s.name.lower() in ('annotation', 'annotations')), None)
            pairs.append((Path(dp) / dn, ann))
        dns[:] = [d for d in dns if d.lower() != 'audio']
    return sorted(pairs, key=lambda p: str(p[0]))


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


def _index_annotations(ann_dir):
    """Todos los .xml/.csv/.txt bajo annotation/ (incluidas subcarpetas como chords/ y patterns/)."""
    by_rel, by_name = {}, {}
    for x in sorted(p for p in ann_dir.rglob('*') if p.is_file() and p.suffix.lower() in ANN_EXT):
        by_rel.setdefault(x.relative_to(ann_dir).with_suffix('').as_posix().lower(), []).append(x)
        by_name.setdefault(x.stem.lower(), []).append(x)
    return by_rel, by_name


def _match_annotations(a, adir, by_rel, by_name):
    """Anotaciones de un audio: misma ruta relativa (audio/chords/x.wav <-> annotation/chords/x.csv) o, si no,
    mismo nombre en cualquier subcarpeta (si hay varias, las de la subcarpeta con el mismo nombre que la del audio)."""
    cands = list(by_rel.get(a.relative_to(adir).with_suffix('').as_posix().lower(), [])) or list(by_name.get(a.stem.lower(), []))
    if len(cands) > 1:
        same = [x for x in cands if x.parent.name.lower() == a.parent.name.lower()]
        cands = same or cands
    return cands


def _consolidate_paired(name, spec, datasets_dir):
    """IDMT: cada audio/ con su annotation/ hermana. Acepta XML (notas con cuerda/traste), y CSV/TXT
    (dataset4): con cuerda/traste -> notas; sin ellos -> filas debiles (annotations_weak.csv)."""
    inst, root = spec['instrument'], datasets_dir / spec['folder']
    rows, skipped, weak, seen = [], [], [], set()
    pairs = find_pairs(root) or [(root, root)]        # sin audio/: empareja por nombre en todo el arbol
    for adir, ann_dir in pairs:
        subset = _subset(root, adir)
        by_rel, by_name = _index_annotations(ann_dir) if ann_dir is not None else ({}, {})
        for a in sorted(p for p in adir.rglob('*') if p.suffix.lower() in AUDIO_EXT):
            rel = a.relative_to(datasets_dir).as_posix()
            rec_id = a.relative_to(datasets_dir).with_suffix('').as_posix()
            if rec_id in seen:
                skipped.append(_skip(name, subset, rel, '', 'audio duplicado (mismo nombre, otra extension)'))
                continue
            seen.add(rec_id)
            if ann_dir is None:
                skipped.append(_skip(name, subset, rel, '', 'carpeta audio/ sin annotation/ hermana'))
                continue
            cands = _match_annotations(a, adir, by_rel, by_name)
            if not cands:
                skipped.append(_skip(name, subset, rel, '', 'sin anotacion con el mismo nombre en annotation/'))
                continue
            notes, notes_src, weak_loc, errs = [], None, [], []
            for x in cands:
                try:
                    if x.suffix.lower() == '.xml':
                        n_, st = parse_xml(x, inst)
                        w_ = []
                        if not n_:
                            errs.append(f'{x.name}: 0 notas validas (sin cuerda/traste {st["no_position"]}, invalidas {st["invalid"]})')
                    else:
                        n_, w_, _info = parse_table(x, inst)
                except Exception as ex:
                    errs.append(f'{x.name}: ilegible ({type(ex).__name__}: {ex})')
                    continue
                if n_ and notes_src is None:
                    notes_src = x
                notes += n_
                kind = x.parent.name.lower() if x.parent != ann_dir else x.suffix.lower().lstrip('.')
                weak_loc += [(x, kind, w) for w in w_]
            if not notes and not weak_loc:
                skipped.append(_skip(name, subset, rel, cands[0].relative_to(datasets_dir).as_posix(), '0 notas validas: ' + '; '.join(errs)[:200]))
                continue
            try:
                dur, sr = audio_info(a)
            except Exception as ex:
                skipped.append(_skip(name, subset, rel, cands[0].relative_to(datasets_dir).as_posix(), f'audio ilegible: {ex}'))
                continue
            if notes:
                rec = _record(name, subset, inst, a, datasets_dir, root, notes_src, '', a.relative_to(root).with_suffix('').as_posix(), dur, sr)
                rows += [dict(rec, **n) for n in sorted(notes, key=lambda n: (n['onset'], n['string']))]
            else:
                kinds = sorted({k for _, k, _ in weak_loc})
                skipped.append(_skip(name, subset, rel, weak_loc[0][0].relative_to(datasets_dir).as_posix(),
                                     f'solo anotacion sin cuerda/traste ({"+".join(kinds)}: {len(weak_loc)} filas)'))
            for x, kind, w in weak_loc:
                weak.append(dict(dataset=name, subset=subset, instrument=inst, rec_id=rec_id, audio=rel,
                                 annotation=x.relative_to(datasets_dir).as_posix(), kind=kind, sample_rate=sr, duration_s=dur, **w))
    return rows, skipped, weak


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
        last = take.rsplit('_', 1)[-1].lower()
        subset = last if last in ('comp', 'solo') else j.parent.name
        if not ok:
            skipped.append(_skip(name, subset, '', jr, f'sin audio de tipo {list(kinds)}; disponibles: {sorted(k or "-" for k in avail) or "ninguno"}'))
            continue
        try:
            notes, st = parse_jams(j, inst)
        except Exception as ex:
            skipped.append(_skip(name, subset, '', jr, f'JAMS ilegible: {ex}'))
            continue
        if not notes:
            skipped.append(_skip(name, subset, '', jr, f'0 notas validas (fuera de rango {st["out_of_range"]}, invalidas {st["invalid"]})'))
            continue
        for k in ok:
            a = avail[k]
            try:
                dur, sr = audio_info(a)
            except Exception as ex:
                skipped.append(_skip(name, subset, a.relative_to(datasets_dir).as_posix(), jr, f'audio ilegible: {ex}'))
                continue
            rec = _record(name, subset, inst, a, datasets_dir, root, j, take.split('_')[0], take, dur, sr)
            rows += [dict(rec, **n) for n in notes]
    return rows, skipped, []


# --------------------------------------------------------------------------- principal
def consolidate(datasets_dir, datasets=None, out_csv=None, guitarset_kinds=('mic', 'mix'), verbose=True, return_weak=False):
    """Devuelve (df_notas, df_omitidas) o, con return_weak=True, (df_notas, df_omitidas, df_debiles).
    Si out_csv: escribe el CSV consolidado, consolidation_skipped.csv, annotations_weak.csv (anotaciones sin
    cuerda/traste: onsets, acordes, patrones) y consolidation_meta.json en la misma carpeta."""
    datasets_dir = Path(datasets_dir)
    rows, skipped, weak = [], [], []
    for name in (datasets or list(DATASETS)):
        spec = DATASETS[name]
        if not (datasets_dir / spec['folder']).exists():
            print(f'[omitido] {name}: no existe {datasets_dir / spec["folder"]}')
            continue
        r, s, w = (_consolidate_guitarset(name, spec, datasets_dir, tuple(guitarset_kinds)) if spec['fmt'] == 'jams'
                   else _consolidate_paired(name, spec, datasets_dir))
        rows += r
        skipped += s
        weak += w
        if verbose:
            n_rec = len({x['rec_id'] for x in r})
            n_weak = len({x['rec_id'] for x in w})
            print(f'{name:<16} {n_rec:>6} grabaciones con posicion | {len(r):>7} notas | {n_weak:>5} audios solo con onsets/acordes | {len(s):>5} omitidas')
    df = pd.DataFrame(rows, columns=COLUMNS)
    if len(df):
        df = df.sort_values(['dataset', 'rec_id', 'onset', 'string'], kind='stable').reset_index(drop=True)
        df['onset'], df['offset'], df['duration_s'] = df['onset'].round(4), df['offset'].round(4), df['duration_s'].round(3)
    sk = pd.DataFrame(skipped, columns=SKIP_COLUMNS)
    wk = pd.DataFrame(weak, columns=WEAK_COLUMNS)
    if len(wk):
        wk['duration_s'] = wk['duration_s'].round(3)
    if out_csv:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False, encoding='utf-8')
        sk.to_csv(out_csv.with_name('consolidation_skipped.csv'), index=False, encoding='utf-8')
        wk.to_csv(out_csv.with_name('annotations_weak.csv'), index=False, encoding='utf-8')
        meta = dict(datasets_root=str(datasets_dir.resolve()), datasets=list(datasets or DATASETS), guitarset_audio_kinds=list(guitarset_kinds),
                    n_recordings=int(df.rec_id.nunique()) if len(df) else 0, n_notes=int(len(df)), n_skipped=int(len(sk)),
                    n_weak_recordings=int(wk.rec_id.nunique()) if len(wk) else 0, n_weak_rows=int(len(wk)))
        with open(out_csv.with_name('consolidation_meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2)
        if verbose:
            print(f'CSV consolidado: {out_csv}  ({len(df)} notas, {meta["n_recordings"]} grabaciones)')
            if meta['n_weak_recordings']:
                print(f'Anotaciones sin cuerda/traste: {meta["n_weak_rows"]} filas en {meta["n_weak_recordings"]} audios -> {out_csv.with_name("annotations_weak.csv")} (no se usan para entrenar posiciones)')
    return (df, sk, wk) if return_weak else (df, sk)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Consolida las anotaciones de todos los datasets en un solo CSV')
    ap.add_argument('--datasets-dir', required=True, help='carpeta que contiene GuitarSet/, IDMT-SMT-GUITAR/, IDMT-SMT-BASS-SINGLE-TRACKS/')
    ap.add_argument('--out', default=str(DEFAULT_CSV))
    ap.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument('--guitarset-kinds', default='mic,mix', help="tipos de audio de GuitarSet: mic,mix,hex,hex_cln")
    a = ap.parse_args()
    consolidate(a.datasets_dir, a.datasets, a.out, [k.strip() for k in a.guitarset_kinds.split(',') if k.strip()])
