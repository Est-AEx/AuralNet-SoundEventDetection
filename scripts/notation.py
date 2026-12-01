# Notacion a partir de eventos de transcripcion: tablatura (texto y figura), partitura (figura),
# MIDI, MusicXML y audio sintetico para escuchar el resultado. Solo numpy (+ matplotlib para las figuras).
# Un "evento" es un dict con onset, offset (s), string (1 = la mas grave), fret, pitch (MIDI), score.
import math
import numpy as np
from xml.sax.saxutils import escape

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
_STEP_ALTER = {0: ('C', 0), 1: ('C', 1), 2: ('D', 0), 3: ('D', 1), 4: ('E', 0), 5: ('F', 0),
               6: ('F', 1), 7: ('G', 0), 8: ('G', 1), 9: ('A', 0), 10: ('A', 1), 11: ('B', 0)}
_STEP_IDX = {'C': 0, 'D': 1, 'E': 2, 'F': 3, 'G': 4, 'A': 5, 'B': 6}
STD_TICKS = (16, 12, 8, 6, 4, 3, 2, 1)          # duraciones representables, en semicorcheas
TYPE_OF = {16: ('whole', 0), 12: ('half', 1), 8: ('half', 0), 6: ('quarter', 1),
           4: ('quarter', 0), 3: ('eighth', 1), 2: ('eighth', 0), 1: ('16th', 0)}
MIDI_PROGRAM = {'guitar': 27, 'bass': 33}       # guitarra electrica limpia / bajo electrico (dedos)


def midi_name(p):
    return f'{NOTE_NAMES[int(p) % 12]}{int(p) // 12 - 1}'


def string_labels(tuning):
    labs = [NOTE_NAMES[t % 12] for t in tuning]
    if len(labs) == 6:
        labs[-1] = labs[-1].lower()                # convencion  e B G D A E
    return labs


# ------------------------------------------------------------------ tempo y cuantizacion
def estimate_bpm(onsets, lo=60, hi=200, prior=110.0):
    """Tempo (BPM) que mejor alinea los onsets a una rejilla de semicorcheas. Es una ESTIMACION:
    pulsos a la mitad / doble de tempo encajan igual de bien, por eso se prefiere el mas cercano a `prior`."""
    t = np.unique(np.round(np.asarray(onsets, float), 4))
    if len(t) < 4:
        return 120.0
    t = t - t[0]
    best, best_s = 120.0, 1e9
    for bpm in np.arange(lo, hi + 0.5, 0.5):
        r = t / (60.0 / bpm / 4.0)
        s = float(np.mean(np.abs(r - np.round(r)))) + 0.02 * abs(math.log2(bpm / prior))
        if s < best_s:
            best, best_s = float(bpm), s
    return best


def quantize(events, bpm, offset_s=0.0, beats_per_measure=4):
    """Eventos -> eventos con on_t / dur_t (semicorcheas) y measure (compas, desde 0)."""
    grid = 60.0 / bpm / 4.0
    tpm = 4 * beats_per_measure
    best = {}
    for e in sorted(events, key=lambda x: (x['onset'], x['string'])):
        on = int(round((e['onset'] - offset_s) / grid))
        if on < 0:
            continue
        dur = max(1, int(round((e['offset'] - e['onset']) / grid)))
        q = dict(e, on_t=on, dur_t=dur, measure=on // tpm)
        k = (e['string'], on)
        if k not in best or q.get('score', 1.0) > best[k].get('score', 1.0):
            best[k] = q
    out = sorted(best.values(), key=lambda x: (x['on_t'], x['string']))
    last = {}
    for e in reversed(out):                        # una cuerda no suena dos notas a la vez
        nxt = last.get(e['string'])
        if nxt is not None and nxt < e['on_t'] + e['dur_t']:
            e['dur_t'] = max(1, nxt - e['on_t'])
        last[e['string']] = e['on_t']
    return out


def n_measures(q):
    return (max(e['measure'] for e in q) + 1) if q else 0


def _rows(q, tpm, per_row, first, last):
    nm = n_measures(q)
    last = nm if last is None else min(nm, last)
    return [(m, min(m + per_row, last)) for m in range(first, last, per_row)]


# --------------------------------------------------------------------------- tablatura
def tab_ascii(q, spec, tpm=16, measures_per_line=2, first_measure=0, last_measure=None, width=3):
    """Tablatura en texto. Una columna = una semicorchea. Cuerda mas aguda arriba."""
    S, labs = spec['strings'], string_labels(spec['tuning'])
    grid = {(e['string'], e['on_t']): e['fret'] for e in q}
    blocks = []
    for m0, m1 in _rows(q, tpm, measures_per_line, first_measure, last_measure):
        head = '  ' + ''.join(f'{m + 1:<{tpm * width + 1}}' for m in range(m0, m1))
        lines = [head.rstrip()]
        for s in range(S, 0, -1):
            row = labs[s - 1] + '|'
            for m in range(m0, m1):
                for k in range(tpm):
                    f = grid.get((s, m * tpm + k))
                    row += str(f).ljust(width, '-') if f is not None else '-' * width
                row += '|'
            lines.append(row)
        blocks.append('\n'.join(lines))
    return '\n\n'.join(blocks) if blocks else '(sin notas)'


def draw_tab(q, spec, tpm=16, measures_per_row=4, first_measure=0, last_measure=None, title=None):
    import matplotlib.pyplot as plt
    ink, bg, muted = plt.rcParams['text.color'], plt.rcParams['axes.facecolor'], plt.rcParams['xtick.color']
    S, labs = spec['strings'], string_labels(spec['tuning'])
    rows = _rows(q, tpm, measures_per_row, first_measure, last_measure)
    if not rows:
        raise ValueError('no hay notas que dibujar')
    fig, axs = plt.subplots(len(rows), 1, figsize=(16, 0.7 + 1.9 * len(rows)), squeeze=False)
    for ax, (m0, m1) in zip(axs[:, 0], rows):
        w = (m1 - m0) * tpm
        for s in range(S):
            ax.hlines(s, 0, w, color=ink, lw=0.8, alpha=0.65)
        for m in range(m0, m1 + 1):
            x = (m - m0) * tpm
            ax.vlines(x, 0, S - 1, color=ink, lw=1.3 if m in (m0, m1) else 0.7, alpha=0.9)
            if m < m1:
                ax.text(x + 0.4, S - 0.55, str(m + 1), color=muted, fontsize=7, va='center')
        for e in q:
            if m0 <= e['measure'] < m1:
                ax.text((e['on_t'] - m0 * tpm) + 0.5, e['string'] - 1, str(e['fret']), ha='center', va='center',
                        fontsize=9, color=ink, bbox=dict(boxstyle='round,pad=0.12', fc=bg, ec='none'))
        ax.set_yticks(range(S)); ax.set_yticklabels(labs, fontsize=9); ax.set_xticks([])
        ax.tick_params(length=0); ax.grid(False)
        ax.set_xlim(-0.3, w + 0.3); ax.set_ylim(-0.7, S - 0.1)
        for sp in ax.spines.values():
            sp.set_visible(False)
    if title:
        fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    fig.text(0.995, 0.008, 'Leyenda: cada línea es una cuerda (abajo la más grave) · el número es el traste · 1 columna = 1 semicorchea · número pequeño arriba = compás',
             ha='right', va='bottom', fontsize=8, color=muted)
    return fig


# --------------------------------------------------------------------------- partitura
_CLEF = {'guitar': dict(d0=30, glyph='\U0001D11E', fallback='G', yc=1.0),     # sol: linea inferior = Mi4
         'bass':   dict(d0=18, glyph='\U0001D122', fallback='F', yc=3.0)}      # fa:  linea inferior = Sol2


def _diatonic(pitch):
    step, alter = _STEP_ALTER[pitch % 12]
    return 7 * (pitch // 12 - 1) + _STEP_IDX[step], alter


def _std(dur):
    return max(s for s in STD_TICKS if s <= dur)


def _has_glyph(ch):
    try:
        from matplotlib import font_manager as fm
        from matplotlib.ft2font import FT2Font
        return FT2Font(fm.findfont(fm.FontProperties())).get_char_index(ord(ch)) != 0
    except Exception:
        return False


def draw_score(q, instrument, tpm=16, measures_per_row=4, first_measure=0, last_measure=None, title=None, tw=1.7):
    """Partitura aproximada con espaciado proporcional al tiempo (1 columna = 1 semicorchea).
    La guitarra y el bajo se escriben una octava por encima de como suenan (convencion). Sin silencios ni barras."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    ink, muted = plt.rcParams['text.color'], plt.rcParams['xtick.color']
    clef = _CLEF[instrument]
    rows = _rows(q, tpm, measures_per_row, first_measure, last_measure)
    if not rows:
        raise ValueError('no hay notas que dibujar')
    ys = [(_diatonic(e['pitch'] + 12)[0] - clef['d0']) / 2.0 for e in q]
    ymin, ymax = min(-1.5, min(ys) - 3.6), max(5.5, max(ys) + 3.6)
    xmin, xmax = -5.5, measures_per_row * tpm * tw + 0.8
    row_h = 16.0 * (ymax - ymin) / (xmax - xmin)
    fig, axs = plt.subplots(len(rows), 1, figsize=(16, row_h * len(rows) + 0.6), squeeze=False)
    use_glyph = _has_glyph(clef['glyph'])
    for ax, (m0, m1) in zip(axs[:, 0], rows):
        w = (m1 - m0) * tpm * tw
        for y in range(5):
            ax.hlines(y, 0, w, color=ink, lw=0.9, alpha=0.8)
        for m in range(m0, m1 + 1):
            x = (m - m0) * tpm * tw
            ax.vlines(x, 0, 4, color=ink, lw=1.3 if m in (m0, m1) else 0.8)
            if m < m1:
                ax.text(x + 0.3, 4.9, str(m + 1), color=muted, fontsize=7)
        if use_glyph:
            ax.text(-3.2, clef['yc'], clef['glyph'], fontsize=40, color=ink, ha='center', va='center')
        else:
            ax.text(-3.2, clef['yc'], clef['fallback'], fontsize=26, color=ink, ha='center', va='center', style='italic', family='serif')
        groups = {}
        for e in q:
            if m0 <= e['measure'] < m1:
                groups.setdefault(e['on_t'], []).append(e)
        for on, g in groups.items():
            x = (on - m0 * tpm) * tw + 0.8
            pts = []
            for e in g:
                d, acc = _diatonic(e['pitch'] + 12)
                y = (d - clef['d0']) / 2.0
                std = _std(e['dur_t'])
                pts.append((y, std))
                k = -1.0
                while y <= k + 1e-9:
                    ax.hlines(k, x - 0.9, x + 0.9, color=ink, lw=0.9); k -= 1.0
                k = 5.0
                while y >= k - 1e-9:
                    ax.hlines(k, x - 0.9, x + 0.9, color=ink, lw=0.9); k += 1.0
                ax.add_patch(Ellipse((x, y), 1.25, 0.9, angle=20, fc=(ink if std < 8 else 'none'), ec=ink, lw=1.2, zorder=3))
                if acc:
                    ax.text(x - 1.3, y, '\u266f', fontsize=13, color=ink, ha='center', va='center')
                if std in (12, 6, 3):
                    ax.plot([x + 1.0], [y + (0.25 if abs(y - round(y)) < 1e-9 else 0.0)], 'o', ms=2.2, color=ink)
            ylo, yhi = min(p[0] for p in pts), max(p[0] for p in pts)
            smin = min(p[1] for p in pts)
            if smin < 16:
                up = (ylo + yhi) / 2.0 < 2.0
                xs = x + 0.58 if up else x - 0.58
                y0, y1 = (ylo, yhi + 3.2) if up else (ylo - 3.2, yhi)
                ax.vlines(xs, y0, y1, color=ink, lw=1.1)
                nfl = 2 if smin == 1 else 1 if smin in (2, 3) else 0
                yt = y1 if up else y0
                for i in range(nfl):
                    yy = yt - i * 0.6 if up else yt + i * 0.6
                    ax.plot([xs, xs + 0.9], [yy, yy - 0.9 if up else yy + 0.9], color=ink, lw=1.3)
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_aspect('equal', adjustable='box')
        ax.axis('off')
    if title:
        fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.text(0.995, 0.006, 'Leyenda: cabeza llena = negra o más corta · vacía = blanca o redonda · punto = puntillo · ♯ = sostenido · '
             'rabo/banderas = duración · 1 columna = 1 semicorchea (sin silencios)', ha='right', va='bottom', fontsize=8, color=muted)
    return fig


# --------------------------------------------------------------------------------- MIDI
def _vlq(n):
    n = max(0, int(n))
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def write_midi(path, events, bpm, instrument, name='AuralNet', tpq=480):
    """MIDI tipo 0 con los tiempos REALES (sin cuantizar) asumiendo `bpm` como tempo."""
    sec2tick = bpm / 60.0 * tpq
    msgs = []
    for e in events:
        on, off = max(0, int(round(e['onset'] * sec2tick))), max(0, int(round(e['offset'] * sec2tick)))
        off = max(off, on + 1)
        vel = int(min(127, max(40, 50 + 70 * float(e.get('score', 1.0)))))
        msgs.append((on, 1, bytes([0x90, int(e['pitch']), vel])))
        msgs.append((off, 0, bytes([0x80, int(e['pitch']), 0])))
    msgs.sort(key=lambda m: (m[0], m[1]))
    nm = name.encode('utf-8')
    trk = _vlq(0) + b'\xff\x03' + _vlq(len(nm)) + nm
    trk += _vlq(0) + b'\xff\x51\x03' + int(round(60e6 / bpm)).to_bytes(3, 'big')
    trk += _vlq(0) + b'\xff\x58\x04\x04\x02\x18\x08'
    trk += _vlq(0) + bytes([0xC0, MIDI_PROGRAM[instrument]])
    t = 0
    for tick, _, m in msgs:
        trk += _vlq(tick - t) + m
        t = tick
    trk += _vlq(0) + b'\xff\x2f\x00'
    with open(path, 'wb') as f:
        f.write(b'MThd' + (6).to_bytes(4, 'big') + (0).to_bytes(2, 'big') + (1).to_bytes(2, 'big') + tpq.to_bytes(2, 'big'))
        f.write(b'MTrk' + len(trk).to_bytes(4, 'big') + trk)


# ----------------------------------------------------------------------------- MusicXML
def _split_dur(n):
    parts = []
    while n > 0:
        s = next(x for x in STD_TICKS if x <= n)
        parts.append(s); n -= s
    return parts


def _pitch_xml(p):
    step, alter = _STEP_ALTER[int(p) % 12]
    return f'<pitch><step>{step}</step>' + (f'<alter>{alter}</alter>' if alter else '') + f'<octave>{int(p) // 12 - 1}</octave></pitch>'


def _note_xml(notes, ticks, voice, n_strings, tie_start=False, tie_stop=False):
    typ, dots = TYPE_OF[ticks]
    out = ''
    for i, e in enumerate(notes if notes else [None]):
        s = '<note>' + ('<chord/>' if i else '')
        s += _pitch_xml(e['pitch']) if e else '<rest/>'
        s += f'<duration>{ticks}</duration>'
        if e and tie_stop:
            s += '<tie type="stop"/>'
        if e and tie_start:
            s += '<tie type="start"/>'
        s += f'<voice>{voice}</voice><type>{typ}</type>' + '<dot/>' * dots
        nt = ''
        if e and tie_stop:
            nt += '<tied type="stop"/>'
        if e and tie_start:
            nt += '<tied type="start"/>'
        if e:
            nt += f'<technical><string>{n_strings - e["string"] + 1}</string><fret>{e["fret"]}</fret></technical>'
        out += s + (f'<notations>{nt}</notations>' if nt else '') + '</note>'
    return out


def write_musicxml(path, q, bpm, instrument, n_strings, title='Transcripcion AuralNet', tpm=16, beats=4):
    """MusicXML de una parte (clave 8vb) con voces para la polifonia, ligaduras entre compases y
    <string>/<fret> en cada nota, para que MuseScore pueda mostrar la tablatura con la posicion real."""
    chords = {}
    for e in q:
        chords.setdefault((e['on_t'], e['dur_t']), []).append(e)
    voices = []                                    # cada voz: lista de (on, dur, notas) sin solapes
    for (on, dur), notes in sorted(chords.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        notes.sort(key=lambda x: x['pitch'])
        for v in voices:
            if v[-1][0] + v[-1][1] <= on:
                v.append((on, dur, notes)); break
        else:
            voices.append([(on, dur, notes)])
    nm = max(1, math.ceil(max((on + dur) for v in voices for on, dur, _ in v) / tpm)) if voices else 1
    clef = '<sign>G</sign><line>2</line>' if instrument == 'guitar' else '<sign>F</sign><line>4</line>'
    x = ['<?xml version="1.0" encoding="UTF-8"?>',
         '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">',
         f'<score-partwise version="3.1"><work><work-title>{escape(title)}</work-title></work>',
         f'<part-list><score-part id="P1"><part-name>{"Guitarra" if instrument == "guitar" else "Bajo"}</part-name></score-part></part-list>',
         '<part id="P1">']
    seg = [{} for _ in voices]                     # por voz: compas -> segmentos
    for vi, v in enumerate(voices):
        for on, dur, notes in v:
            a, b = on, on + dur
            for m in range(a // tpm, (b - 1) // tpm + 1):
                s0, s1 = max(a, m * tpm), min(b, (m + 1) * tpm)
                seg[vi].setdefault(m, []).append((s0, s1, notes, a < m * tpm, b > (m + 1) * tpm))
    for m in range(nm):
        x.append(f'<measure number="{m + 1}">')
        if m == 0:
            x.append(f'<attributes><divisions>4</divisions><key><fifths>0</fifths></key><time><beats>{beats}</beats>'
                     f'<beat-type>4</beat-type></time><clef>{clef}<clef-octave-change>-1</clef-octave-change></clef></attributes>')
            x.append(f'<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit>'
                     f'<per-minute>{bpm:g}</per-minute></metronome></direction-type><sound tempo="{bpm:g}"/></direction>')
        first = True
        for vi in range(max(1, len(voices))):
            items = seg[vi].get(m, []) if voices else []
            if not items and vi > 0:
                continue
            if not first:
                x.append(f'<backup><duration>{tpm}</duration></backup>')
            first = False
            cur, base = m * tpm, m * tpm
            if not items:
                x.append(f'<note><rest measure="yes"/><duration>{tpm}</duration><voice>{vi + 1}</voice></note>')
                continue
            for s0, s1, notes, tie_stop, tie_start in sorted(items, key=lambda t: t[0]):
                for r in _split_dur(s0 - cur):
                    x.append(_note_xml([], r, vi + 1, n_strings))
                pieces = _split_dur(s1 - s0)
                for i, p in enumerate(pieces):
                    x.append(_note_xml(notes, p, vi + 1, n_strings, tie_start=tie_start or i < len(pieces) - 1,
                                       tie_stop=tie_stop or i > 0))
                cur = s1
            for r in _split_dur(base + tpm - cur):
                x.append(_note_xml([], r, vi + 1, n_strings))
        x.append('</measure>')
    x.append('</part></score-partwise>')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(x))


# --------------------------------------------------------------------------------- audio
def synthesize(events, sr=22050, total_s=None):
    """Sintesis aditiva sencilla (4 armonicos + decaimiento) para escuchar la transcripcion."""
    end = max([e['offset'] for e in events] + [0.5]) + 0.5
    n = int((total_s or end) * sr)
    y = np.zeros(n, np.float32)
    for e in events:
        a = max(0, int(e['onset'] * sr))
        if a >= n:
            continue
        d = min(max(e['offset'] - e['onset'], 0.12), 4.0) + 0.15
        t = np.arange(int(d * sr)) / sr
        f = 440.0 * 2 ** ((e['pitch'] - 69) / 12)
        w = sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3, 4))
        env = np.exp(-3.0 * t) * np.minimum(1.0, t / 0.005) * np.minimum(1.0, (d - t) / 0.12)
        seg = (w * env * (0.25 * float(e.get('score', 1.0)) + 0.1)).astype(np.float32)
        b = min(n, a + len(seg))
        y[a:b] += seg[:b - a]
    m = float(np.abs(y).max())
    return y / m * 0.8 if m > 0 else y


def check_musicxml(path, tpm=16):
    """Comprueba que cada voz de cada compas suma exactamente `tpm`. Devuelve la lista de problemas."""
    import xml.etree.ElementTree as ET
    probs = []
    for m in ET.parse(path).getroot().iter('measure'):
        sums = {}
        for el in m:
            if el.tag == 'note' and el.find('chord') is None:
                v = int(el.find('voice').text)
                sums[v] = sums.get(v, 0) + int(el.find('duration').text)
        probs += [f'compas {m.get("number")} voz {v}: suma {s} != {tpm}' for v, s in sums.items() if s != tpm]
    return probs
