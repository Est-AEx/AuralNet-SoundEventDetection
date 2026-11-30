# Utilidades compartidas por train.py / evaluate.py / predict.py
import os, sys, json, time, random, hashlib, csv
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import musicmetrics as mm                                         # noqa: E402
from models.instruments import INSTRUMENTS, class_index, class_to_pitch, class_to_sf   # noqa: E402
from models.auralnet_models import build_model                   # noqa: E402


# ------------------------------------------------------------------ configuracion
def load_json(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def cfg_hash(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def resolve_config(instrument, model, size, config_path=None):
    path = Path(config_path) if config_path else ROOT / 'configs' / instrument / f'{model}_{size}.json'
    if not path.exists():
        raise FileNotFoundError(f'No existe la configuracion {path}. Ejecuta el notebook 02 (seccion 14).')
    return load_json(path)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def get_rng_state():
    return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(s):
    random.setstate(s['py']); np.random.set_state(s['np']); torch.set_rng_state(s['torch'].cpu())
    if s.get('cuda') is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])
        except Exception:
            pass


def pick_device(name):
    if name == 'cuda' and not torch.cuda.is_available():
        print('[aviso] CUDA no disponible, usando CPU')
        return torch.device('cpu')
    return torch.device(name)


# ------------------------------------------------------------------------- splits
def split_hash(splits_dir):
    h = hashlib.sha1()
    for s in ('train', 'val', 'test'):
        h.update((Path(splits_dir) / f'{s}.csv').read_bytes())
    return h.hexdigest()[:12]


def read_split(splits_dir, split, instrument, data_dir=None):
    """Lee data/splits/<instrumento>/<split>.csv y toma las notas del CSV CONSOLIDADO
    (ruta guardada en splits.json; se genera con scripts/consolidate.py).
    data_dir: carpeta DATASETS (por defecto la guardada en splits.json)."""
    splits_dir = Path(splits_dir)
    meta = load_json(splits_dir / 'splits.json')
    if 'consolidated_csv' not in meta:
        raise RuntimeError('splits.json no apunta a un CSV consolidado: regenera los splits (notebook 02, secciones 1 y 11).')
    cons = Path(meta['consolidated_csv'])
    if not cons.is_absolute():
        cons = ROOT / cons
    root = Path(data_dir) if data_dir else Path(meta['datasets_root'])
    with open(splits_dir / f'{split}.csv', newline='', encoding='utf-8') as f:
        recs = {r['id']: dict(id=r['id'], audio=str(root / r['audio']), duration=float(r['duration']), events=[])
                for r in csv.DictReader(f)}
    inst = INSTRUMENTS[instrument]
    with open(cons, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            rec = recs.get(r['rec_id'])
            if rec is None:
                continue
            s_, fr = int(r['string']), int(r['fret'])
            c_ = class_index(instrument, s_, fr)
            pl, ex = r['pluck'].upper(), r['expr'].upper()
            rec['events'].append(dict(
                onset=float(r['onset']), offset=float(r['offset']), string=s_, fret=fr, cls=c_,
                pitch=int(round(float(r['pitch']))) if r['pitch'] else class_to_pitch(instrument, c_),
                pluck=inst['pluck'].index(pl) if pl in inst['pluck'] else -1,
                expr=inst['expr'].index(ex) if ex in inst['expr'] else -1, score=1.0))
    return list(recs.values()), meta


# --------------------------------------------------------------------------- audio
def read_segment(path, start_s, a):
    import soundfile as sf
    info = sf.info(path)
    sr0 = info.samplerate
    x, _ = sf.read(path, start=int(start_s * sr0), frames=int(a['window_s'] * sr0) + 1, dtype='float32', always_2d=True)
    x = torch.from_numpy(x.mean(axis=1))
    if sr0 != a['sample_rate']:
        import torchaudio
        x = torchaudio.functional.resample(x, sr0, a['sample_rate'])
    n = a['n_samples']
    return F.pad(x, (0, n - x.numel())) if x.numel() < n else x[:n]


def load_audio(path, sr):
    import soundfile as sf
    x, sr0 = sf.read(path, dtype='float32', always_2d=True)
    x = torch.from_numpy(x.mean(axis=1))
    if sr0 != sr:
        import torchaudio
        x = torchaudio.functional.resample(x, sr0, sr)
    return x


# ---------------------------------------------------------------- objetivos / datos
def encode_targets(events, start, a, inst_name, C, sigma=1.0, off_sigma=1.5):
    """Representacion tipo 'centro de evento': cada nota = un pico en (clase, frame_de_onset).
    heat: pico gaussiano en el onset | off: pico gaussiano mas ancho en el offset | dur: log1p(s)"""
    T = a['n_samples'] // a['hop_length']
    fps = a['sample_rate'] / a['hop_length']
    heat, off = np.zeros((C, T), np.float32), np.zeros((C, T), np.float32)
    dur = np.zeros((C, T), np.float32)
    pl, ex = np.full((C, T), -100, np.int64), np.full((C, T), -100, np.int64)
    ts = np.arange(T)
    for e in events:
        t0 = (e['onset'] - start) * fps
        if not (0 <= t0 < T - 0.5):
            continue
        c, ti = e['cls'], int(round(t0))
        heat[c] = np.maximum(heat[c], np.exp(-((ts - t0) ** 2) / (2 * sigma ** 2)))
        heat[c, ti] = 1.0
        dur[c, ti] = np.log1p(e['offset'] - e['onset'])
        if e['pluck'] >= 0:
            pl[c, ti] = e['pluck']
        if e['expr'] >= 0:
            ex[c, ti] = e['expr']
        t1 = (e['offset'] - start) * fps
        if 0 <= t1 < T - 0.5:
            off[c] = np.maximum(off[c], np.exp(-((ts - t1) ** 2) / (2 * off_sigma ** 2)))
            off[c, int(round(t1))] = 1.0
    return dict(heat=torch.from_numpy(heat), off=torch.from_numpy(off), dur=torch.from_numpy(dur),
                pluck=torch.from_numpy(pl), expr=torch.from_numpy(ex))


class NoteWindows(torch.utils.data.Dataset):
    def __init__(self, recs, cfg, instrument, train=False):
        self.recs, self.cfg, self.inst, self.train = recs, cfg, instrument, train
        self.a = dict(cfg['audio'])
        self.a['n_samples'] = int(round(self.a['window_s'] * self.a['sample_rate']))
        self.C = int(cfg['model']['n_classes'])
        hop = cfg['train']['window_hop_s']
        self.items = [(i, s) for i, r in enumerate(recs) for s in mm.window_starts(r['duration'], self.a['window_s'], hop)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        i, s = self.items[k]
        r = self.recs[i]
        wav = read_segment(r['audio'], s, self.a)
        if self.train:
            wav = wav * float(10 ** (np.random.uniform(-6, 6) / 20))
            if np.random.rand() < self.cfg['train'].get('noise_prob', 0.0):
                snr = np.random.uniform(10, 30)
                p = wav.pow(2).mean().clamp(min=1e-10)
                wav = wav + torch.randn_like(wav) * (p / 10 ** (snr / 10)).sqrt()
        return wav, encode_targets(r['events'], s, self.a, self.inst, self.C)


# ----------------------------------------------------------------------- perdidas
def focal_loss(logit, target):
    """Focal loss estilo CenterNet sobre objetivos gaussianos (positivo = 1.0 exacto)."""
    logit = logit.float()
    p = torch.sigmoid(logit)
    pos = (target >= 0.999).float()
    lp, ln = F.logsigmoid(logit), F.logsigmoid(-logit)
    loss = -(pos * (1 - p) ** 2 * lp + (1 - pos) * (1 - target) ** 4 * p ** 2 * ln).sum()
    return loss / pos.sum().clamp(min=1.0)


def compute_losses(out, tg, lw, instrument='guitar'):
    zero = out['heat'].sum() * 0.0
    L = dict(heat=focal_loss(out['heat'], tg['heat']), off=focal_loss(out['off'], tg['off']))
    m = tg['dur'] > 0
    L['dur'] = F.l1_loss(out['dur'][m].float(), tg['dur'][m]) if m.any() else zero
    for k in ('pluck', 'expr'):
        L[k] = (F.cross_entropy(out[k].permute(0, 2, 1, 3).float(), tg[k], ignore_index=-100)
                if (tg[k] != -100).any() else zero)

    # Penalizacion fisica por cuerda (o instrumento monofonico): evita multiples trastes simultaneos
    inst = INSTRUMENTS[instrument]
    prob = torch.sigmoid(out['heat'].float())
    B, C, T = prob.shape
    if inst['polyphonic']:
        S = inst['strings']
        prob_str = prob.view(B, S, C // S, T).sum(dim=2)
    else:
        prob_str = prob.sum(dim=1, keepdim=True)
    L['string_excl'] = F.relu(prob_str - 1.0).mean()

    L['total'] = (
        sum(lw[k] * L[k] for k in ('heat', 'dur', 'off', 'pluck', 'expr'))
        + lw.get('string_excl', 0.0) * L['string_excl']
    )
    return L


# ------------------------------------------------------------------ decodificacion
@torch.no_grad()
def decode_window(o, a, instrument, thr, nms=5):
    """o: dict de logits de UNA ventana (sin batch). Devuelve eventos con tiempos relativos a la ventana.
    Usa nms=5 (100 ms) para evitar dobles disparos y ventana ampliada (+-12 frames = +-240 ms) para offset."""
    fps = a['sample_rate'] / a['hop_length']
    heat, offp = torch.sigmoid(o['heat'].float()), torch.sigmoid(o['off'].float())
    mx = F.max_pool1d(heat[None], nms, 1, nms // 2)[0]
    peaks = ((heat == mx) & (heat >= thr)).nonzero().tolist()
    T = heat.shape[-1]
    events = []
    for c, t in peaks:
        onset = t / fps
        d = max(float(torch.expm1(o['dur'][c, t].float().clamp(min=0))), 0.03)
        offset = onset + d
        lo = max(t + 2, int(round(offset * fps)) - 12)
        hi = min(T, int(round(offset * fps)) + 13)
        if lo < hi:
            seg = offp[c, lo:hi]
            if seg.numel() and float(seg.max()) >= 0.4 * thr:
                cand = (lo + int(seg.argmax())) / fps
                if cand > onset + 0.02:
                    offset = cand
        s, f = class_to_sf(instrument, c)
        events.append(dict(onset=onset, offset=offset, string=s, fret=f, cls=c,
                           pitch=INSTRUMENTS[instrument]['tuning'][s - 1] + f,
                           pluck=int(o['pluck'][c, :, t].argmax()), expr=int(o['expr'][c, :, t].argmax()),
                           score=float(heat[c, t])))
    return events


@torch.no_grad()
def predict_recording(model, wav, cfg, device, thr, batch=8, margin=0.1, constrain=True):
    """Ventanas solapadas (50 %) -> decodificacion -> fusion -> restricciones fisicas."""
    a, inst = model.audio, model.instrument
    W, n = a['window_s'], a['n_samples']
    dur = wav.numel() / a['sample_rate']
    starts = mm.window_starts(dur, W, W / 2)
    model.eval()
    allev = []
    for i in range(0, len(starts), batch):
        chunk = starts[i:i + batch]
        x = torch.stack([F.pad(wav[int(s * a['sample_rate']):int(s * a['sample_rate']) + n],
                               (0, max(0, n - wav[int(s * a['sample_rate']):int(s * a['sample_rate']) + n].numel())))
                         for s in chunk]).to(device)
        out = model(x)
        for b, s in enumerate(chunk):
            ev = decode_window({k: v[b].cpu() for k, v in out.items()}, a, inst, thr)
            first, last = s <= 1e-6, s + W >= dur - 1e-3
            for e in ev:
                if (e['onset'] >= margin or first) and (e['onset'] <= W - margin or last):
                    e['onset'] += s; e['offset'] += s
                    allev.append(e)
    ev = mm.merge_window_events(allev)
    return mm.apply_constraints(ev, inst) if constrain else (ev, 0)


def evaluate_split(model, recs, cfg, device, thr, full_ap=True):
    """Metricas de transcripcion sobre grabaciones COMPLETAS contra las anotaciones reales."""
    inst = model.instrument
    P, G, viol = [], [], 0
    for ri, r in enumerate(recs):
        wav = load_audio(r['audio'], model.audio['sample_rate'])
        ev, v = predict_recording(model, wav, cfg, device, thr)
        viol += v
        for e in ev:
            e['rec'] = ri
        P += ev
        G += [dict(e, rec=ri) for e in r['events']]
    m = mm.note_metrics(P, G, inst, cfg['decode']['onset_tol'])
    if full_ap:
        m.update(mm.ap_metrics(P, G))
    m['mono_or_string_violations'] = viol
    m['threshold'] = thr
    return m


# ------------------------------------------------------------------- checkpoints
def save_checkpoint(path, state):
    path = str(path)
    tmp = path + '.tmp'
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, device='cpu'):
    return torch.load(str(path), map_location=device, weights_only=False)


def find_last_checkpoint(run_dir):
    run_dir = Path(run_dir)
    cands = [run_dir / 'last.pt'] + sorted(run_dir.glob('epoch_*.pt'), reverse=True)
    for c in cands:
        if c.exists():
            try:
                st = load_checkpoint(c)
                if all(k in st for k in ('model', 'optimizer', 'epoch')):
                    return c
            except Exception as ex:
                print(f'[aviso] checkpoint danado, se ignora: {c} ({ex})')
    return None


def model_from_ckpt(path, device):
    st = load_checkpoint(path, device)
    cfg = st['cfg']
    m = build_model(cfg['instrument'], cfg['model']['family'], cfg['model']['size'], cfg['audio']).to(device)
    m.load_state_dict(st['model'])
    return m.eval(), cfg, st
