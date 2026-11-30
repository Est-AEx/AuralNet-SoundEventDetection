# Utilidades SIN torch: parser de anotaciones, restricciones de decodificacion,
# emparejamiento de notas y metricas (P/R/F1, mAP, errores temporales, tecnicas).
import sys
from pathlib import Path
import numpy as np
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from models.instruments import INSTRUMENTS, class_index, class_to_pitch  # noqa: E402


# ----------------------------------------------------------------- anotaciones
def _tag(e):
    return e.tag.split('}')[-1].lower()


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# Alias de etiquetas ampliados para IDMT bajo y guitarra.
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


def _get(d, *names):
    for n in names:
        v = d.get(n)
        if v not in (None, ''):
            return v
    return None


def parse_annotation(path, instrument):
    """Lee un XML estilo IDMT (bajo y guitarra). Parser tolerante a mayusculas, atributos y
    nombres alternativos de etiqueta. Deriva offset desde durationSec si no hay offsetSec."""
    inst = INSTRUMENTS[instrument]
    root = ET.parse(str(path)).getroot()
    events, st = [], dict(skipped=0, unknown_pluck=0, unknown_expr=0, no_position=0)
    for ev in root.iter():
        if _tag(ev) not in ('event', 'note'):
            continue
        d = {k.lower(): (v or '').strip() for k, v in ev.attrib.items()}
        for c in ev:
            d[_tag(c)] = (c.text or '').strip()

        onset = _num(_get(d, *_ALIASES['onset']))
        offset = _num(_get(d, *_ALIASES['offset']))
        dur = _num(_get(d, *_ALIASES['dur']))
        if offset is None and onset is not None and dur is not None:
            offset = onset + dur
        string = _num(_get(d, *_ALIASES['string']))
        fret = _num(_get(d, *_ALIASES['fret']))
        pitch = _num(_get(d, *_ALIASES['pitch']))

        if None in (onset, offset, string, fret):
            if None not in (onset, offset, pitch):
                st['no_position'] += 1
            else:
                st['skipped'] += 1
            continue

        string, fret = int(round(string)), int(round(fret))
        if offset <= onset or not (1 <= string <= inst['strings'] and 0 <= fret <= inst['frets']):
            st['skipped'] += 1
            continue

        pl = _get(d, *_ALIASES['pluck'])
        ex = _get(d, *_ALIASES['expr'])
        pl_i = inst['pluck'].index(pl.upper()) if pl and pl.upper() in inst['pluck'] else -1
        ex_i = inst['expr'].index(ex.upper()) if ex and ex.upper() in inst['expr'] else -1
        st['unknown_pluck'] += int(pl is not None and pl_i < 0)
        st['unknown_expr'] += int(ex is not None and ex_i < 0)

        c = class_index(instrument, string, fret)
        events.append(dict(onset=onset, offset=offset, string=string, fret=fret, cls=c,
                           pitch=int(round(pitch)) if pitch is not None else class_to_pitch(instrument, c),
                           pluck=pl_i, expr=ex_i, score=1.0))
    return events, st


def window_starts(duration, window, hop):
    if duration <= window:
        return [0.0]
    s = list(np.arange(0.0, duration - window + 1e-9, hop))
    if duration - window - s[-1] > 1e-3:
        s.append(duration - window)
    return [float(x) for x in s]


# ------------------------------------------------- restricciones de decodificacion
def _overlap(a, b, tol):
    return a['onset'] < b['offset'] - tol and b['onset'] < a['offset'] - tol


def apply_constraints(events, instrument, tol=0.03):
    mono = not INSTRUMENTS[instrument]['polyphonic']
    kept, viol = [], 0
    for e in sorted(events, key=lambda x: -x['score']):
        clash = any(_overlap(e, k, tol) and (mono or k['string'] == e['string']) for k in kept)
        if clash:
            viol += 1
        else:
            kept.append(e)
    return sorted(kept, key=lambda x: x['onset']), viol


def merge_window_events(events, tol=0.04):
    kept = []
    for e in sorted(events, key=lambda x: -x['score']):
        if not any(k['cls'] == e['cls'] and abs(k['onset'] - e['onset']) < tol for k in kept):
            kept.append(e)
    return sorted(kept, key=lambda x: x['onset'])


# --------------------------------------------------------------------- metricas
def prf(tp, n_pred, n_gt):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def match_notes(pred, gt, key, onset_tol=0.05, extra=None):
    gg = {}
    for i, e in enumerate(gt):
        gg.setdefault((e.get('rec', 0), key(e)), []).append(i)
    pairs = []
    for pi, p in enumerate(pred):
        for gi in gg.get((p.get('rec', 0), key(p)), []):
            dt = abs(p['onset'] - gt[gi]['onset'])
            if dt <= onset_tol and (extra is None or extra(p, gt[gi])):
                pairs.append((dt, pi, gi))
    pairs.sort()
    up, ug, out = set(), set(), []
    for _, pi, gi in pairs:
        if pi not in up and gi not in ug:
            up.add(pi); ug.add(gi); out.append((pi, gi))
    return out


def gt_polyphony(gt):
    deg = []
    for g in gt:
        n = sum(1 for o in gt if o.get('rec', 0) == g.get('rec', 0) and o['onset'] <= g['onset'] + 1e-9 < o['offset'])
        deg.append(max(n, 1))
    return deg


def macro_prf(y_true, y_pred, n_labels):
    ps, rs, fs, per = [], [], [], {}
    for l in range(n_labels):
        n_gt = sum(1 for t in y_true if t == l)
        if n_gt == 0:
            continue
        n_pr = sum(1 for q in y_pred if q == l)
        tp = sum(1 for t, q in zip(y_true, y_pred) if t == l and q == l)
        p, r, f = prf(tp, n_pr, n_gt)
        ps.append(p); rs.append(r); fs.append(f); per[l] = dict(p=p, r=r, f1=f, support=n_gt)
    m = lambda x: float(np.mean(x)) if x else 0.0
    return dict(p=m(ps), r=m(rs), f1=m(fs), per_class=per)


def note_metrics(pred, gt, instrument, onset_tol=0.05):
    inst = INSTRUMENTS[instrument]
    m = dict(n_pred=len(pred), n_gt=len(gt))
    pos = match_notes(pred, gt, key=lambda e: e['cls'], onset_tol=onset_tol)
    m['note_p'], m['note_r'], m['note_f1'] = prf(len(pos), len(pred), len(gt))
    pit = match_notes(pred, gt, key=lambda e: e['pitch'], onset_tol=onset_tol)
    _, _, m['pitch_f1'] = prf(len(pit), len(pred), len(gt))
    m['position_acc'] = float(np.mean([pred[i]['cls'] == gt[j]['cls'] for i, j in pit])) if pit else 0.0
    off_ok = lambda p, g: abs(p['offset'] - g['offset']) <= max(0.05, 0.2 * (g['offset'] - g['onset']))
    offm = match_notes(pred, gt, key=lambda e: e['cls'], onset_tol=onset_tol, extra=off_ok)
    _, _, m['note_offset_f1'] = prf(len(offm), len(pred), len(gt))
    mae = lambda xs: float(np.mean(xs) * 1000) if xs else float('nan')
    m['onset_mae_ms'] = mae([abs(pred[i]['onset'] - gt[j]['onset']) for i, j in pos])
    m['offset_mae_ms'] = mae([abs(pred[i]['offset'] - gt[j]['offset']) for i, j in pos])
    m['dur_mae_ms'] = mae([abs((pred[i]['offset'] - pred[i]['onset']) - (gt[j]['offset'] - gt[j]['onset'])) for i, j in pos])
    for name, n_lab in (('pluck', len(inst['pluck'])), ('expr', len(inst['expr']))):
        pairs = [(gt[j][name], pred[i][name]) for i, j in pos if gt[j][name] >= 0]
        r = macro_prf([a for a, _ in pairs], [b for _, b in pairs], n_lab)
        m[name + '_p'], m[name + '_r'], m[name + '_f1'] = r['p'], r['r'], r['f1']
        m[name + '_acc'] = float(np.mean([a == b for a, b in pairs])) if pairs else float('nan')
        m[name + '_per_class'] = {inst[name][k]: v for k, v in r['per_class'].items()}
    matched_gt = {j for _, j in pos}
    deg = gt_polyphony(gt)
    for d, lab in ((1, 'poly1'), (2, 'poly2'), (3, 'poly3plus')):
        idx = [k for k, x in enumerate(deg) if (x == d if d < 3 else x >= 3)]
        m['recall_' + lab] = (sum(k in matched_gt for k in idx) / len(idx)) if idx else float('nan')
        m['n_gt_' + lab] = len(idx)
    return m


def average_precision(recall, precision):
    mrec = np.concatenate(([0.0], np.asarray(recall, float), [1.0]))
    mpre = np.concatenate(([1.0], np.asarray(precision, float), [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def interval_iou(a, b):
    inter = max(0.0, min(a['offset'], b['offset']) - max(a['onset'], b['onset']))
    union = (a['offset'] - a['onset']) + (b['offset'] - b['onset']) - inter
    return inter / union if union > 0 else 0.0


def ap_metrics(pred, gt, thresholds=None):
    thresholds = thresholds if thresholds is not None else np.arange(0.5, 0.96, 0.05)
    classes = sorted({g['cls'] for g in gt})
    ap = {t: {} for t in thresholds}
    for c in classes:
        gc = [g for g in gt if g['cls'] == c]
        pc = sorted([p for p in pred if p['cls'] == c], key=lambda e: -e['score'])
        for t in thresholds:
            used, tp = set(), []
            for p in pc:
                best, bi = 0.0, -1
                for gi, g in enumerate(gc):
                    if g.get('rec', 0) != p.get('rec', 0) or gi in used:
                        continue
                    iou = interval_iou(p, g)
                    if iou > best:
                        best, bi = iou, gi
                if bi >= 0 and best >= t:
                    used.add(bi); tp.append(1)
                else:
                    tp.append(0)
            if not pc:
                ap[t][c] = 0.0
                continue
            tp = np.array(tp); ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
            ap[t][c] = average_precision(ctp / len(gc), ctp / np.maximum(ctp + cfp, 1e-9))
    if not classes:
        return dict(map50=0.0, map50_95=0.0, ap50_per_class={})
    t50 = thresholds[0]
    return dict(map50=float(np.mean([ap[t50][c] for c in classes])),
                map50_95=float(np.mean([np.mean([ap[t][c] for c in classes]) for t in thresholds])),
                ap50_per_class={int(c): ap[t50][c] for c in classes})
