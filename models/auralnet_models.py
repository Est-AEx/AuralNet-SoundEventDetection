# Arquitecturas AuralNet: raw1d | cnn2d | hybrid  x  atom | nano | tiny | base | wide  x  bass | guitar.
# CONTRATO COMUN: entrada = onda [B, N] (N = window_s * sample_rate); salida (logits):
#   heat [B,C,T]  dur [B,C,T]  off [B,C,T]  pluck [B,C,P,T]  expr [B,C,E,T]
import math
from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F
from .instruments import INSTRUMENTS, SIZES, FAMILIES, AUDIO_DEFAULTS, n_positions


class LogCQT(nn.Module):
    """Frontend Constant-Q Transform (CQT) en escala logaritmica (12 bins/octava, La4=440 Hz).
    Implementado como banco de filtros complejos con ventana de Hann y longitud dependiente
    de la frecuencia (Q constante), ejecutado con conv1d estrideada en GPU/CPU.
    Incluye SpecAugment (enmascaramiento de frecuencia y tiempo) solo durante training."""
    def __init__(self, a, freq_mask=8, time_mask=10):
        super().__init__()
        sr = a['sample_rate']
        hop = a['hop_length']
        bpo = a.get('cqt_bins_per_octave', 12)
        n_bins = a.get('cqt_n_bins', 84)
        a4 = a.get('cqt_a4', 440.0)
        # C1 relativo a La4 = 440 Hz (MIDI 24 = 69 - 45 semitonos)
        fmin = a.get('cqt_fmin', a4 * (2.0 ** (-45.0 / 12.0)))
        self.frames = a['n_samples'] // hop
        self.hop = hop
        self.freq_mask = freq_mask
        self.time_mask = time_mask

        Q = 1.0 / (2.0 ** (1.0 / bpo) - 1.0)
        freqs = fmin * (2.0 ** (torch.arange(n_bins, dtype=torch.float64) / bpo))
        lengths = torch.ceil(Q * sr / freqs).to(torch.long)
        # Limitar longitud maxima a ~0.35 s para mantener buena resolucion temporal en graves
        max_len = min(int(round(0.35 * sr)), int(lengths.max().item()))
        if max_len % 2 == 0:
            max_len += 1
        lengths = torch.clamp(lengths, max=max_len)

        kernels_re = torch.zeros(n_bins, 1, max_len, dtype=torch.float32)
        kernels_im = torch.zeros(n_bins, 1, max_len, dtype=torch.float32)
        for k in range(n_bins):
            L = int(lengths[k].item())
            if L % 2 == 0:
                L -= 1
            n = torch.arange(L, dtype=torch.float64) - (L - 1) / 2.0
            win = 0.5 * (1.0 - torch.cos(2.0 * math.pi * torch.arange(L, dtype=torch.float64) / max(L - 1, 1)))
            win = win / (win.sum() + 1e-12)
            phase = 2.0 * math.pi * freqs[k] * n / sr
            start = (max_len - L) // 2
            kernels_re[k, 0, start:start + L] = (win * torch.cos(phase)).float()
            kernels_im[k, 0, start:start + L] = (win * torch.sin(phase)).float()

        self.pad = max_len // 2
        self.register_buffer('kernels_re', kernels_re)
        self.register_buffer('kernels_im', kernels_im)

    def forward(self, wav):
        # wav: [B, N] -> [B, n_bins, T]
        with torch.autocast(device_type=wav.device.type, enabled=False):
            x = wav.float().unsqueeze(1)
            re = F.conv1d(x, self.kernels_re, stride=self.hop, padding=self.pad)
            im = F.conv1d(x, self.kernels_im, stride=self.hop, padding=self.pad)
            mag = torch.sqrt(re * re + im * im + 1e-12)
            m = torch.log(mag + 1e-6)
        m = m[..., :self.frames]
        mu = m.mean(dim=(1, 2), keepdim=True)
        sd = m.std(dim=(1, 2), keepdim=True) + 1e-5
        m = (m - mu) / sd

        # SpecAugment en entrenamiento para reducir sobreajuste
        if self.training and m.shape[0] > 0:
            B, F_bins, T = m.shape
            if self.freq_mask > 0 and F_bins > self.freq_mask:
                f_w = int(torch.randint(0, self.freq_mask + 1, (1,)).item())
                if f_w > 0:
                    f0 = int(torch.randint(0, F_bins - f_w + 1, (1,)).item())
                    m = m.clone()
                    m[:, f0:f0 + f_w, :] = 0.0
            if self.time_mask > 0 and T > self.time_mask:
                t_w = int(torch.randint(0, self.time_mask + 1, (1,)).item())
                if t_w > 0:
                    t0 = int(torch.randint(0, T - t_w + 1, (1,)).item())
                    m = m.clone()
                    m[:, :, t0:t0 + t_w] = 0.0
        return m


class SEBlock1d(nn.Module):
    """Atencion aprendible sobre filtros/canales (Squeeze-and-Excitation)."""
    def __init__(self, c, r=4):
        super().__init__()
        mid = max(4, c // r)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(c, mid, 1), nn.ReLU(inplace=True),
            nn.Conv1d(mid, c, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x)


class LearnableMultiScaleConv1d(nn.Module):
    """Convolucion 1D con multiples tamanos de kernel (3, 7, 15) y pesos de mezcla aprendibles
    por canal, permitiendo adaptar dinamicamente el campo receptivo local."""
    def __init__(self, cin, cout, kernels=(3, 7, 15), dilation=1, drop=0.2):
        super().__init__()
        self.kernels = kernels
        self.branches = nn.ModuleList([
            nn.Conv1d(cin, cout, k, padding=dilation * (k // 2), dilation=dilation, bias=False)
            for k in kernels
        ])
        self.scale_logits = nn.Parameter(torch.zeros(len(kernels), 1, cout, 1))
        self.bn = nn.BatchNorm1d(cout)
        self.act = nn.ReLU(inplace=True)
        self.se = SEBlock1d(cout)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        w = torch.softmax(self.scale_logits, dim=0)
        out = sum(w[i] * branch(x) for i, branch in enumerate(self.branches))
        return self.drop(self.se(self.act(self.bn(out))))


class LearnableMultiScaleConv2d(nn.Module):
    """Bloque 2D tiempo-frecuencia con kernels (3x3 y 5x5) ponderados de forma aprendible
    y pooling SOLO en frecuencia (conserva la resolucion temporal exacta)."""
    def __init__(self, cin, cout, pool_freq=True, drop=0.15):
        super().__init__()
        self.b3 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.b5 = nn.Conv2d(cin, cout, 5, padding=2, bias=False)
        self.scale_logits = nn.Parameter(torch.zeros(2, 1, cout, 1, 1))
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d((2, 1)) if pool_freq else nn.Identity()
        self.drop = nn.Dropout2d(drop)

    def forward(self, x):
        w = torch.softmax(self.scale_logits, dim=0)
        out = w[0] * self.b3(x) + w[1] * self.b5(x)
        return self.drop(self.pool(self.act(self.bn(out))))


class Collapse(nn.Module):
    """[B,C,F,T] -> [B,C*F,T] -> conv 1x1 -> [B,d,T] (puente 2D -> 1D)."""
    def __init__(self, c, f, d):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv1d(c * f, d, 1, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True)
        )

    def forward(self, x):
        b, c, f, t = x.shape
        return self.proj(x.reshape(b, c * f, t))


def temporal_stack(w, nb, start_idx=1, drop=0.2):
    return [
        ('tblock%d' % (i + start_idx), LearnableMultiScaleConv1d(w, w, kernels=(3, 7, 15), dilation=2 ** i, drop=drop))
        for i in range(nb)
    ]


class Raw1DBranch(nn.Module):
    """Rama de serie de tiempo cruda [B, 1, N] -> [B, w, T] mediante strides 2*3*3*7*7 = 882."""
    def __init__(self, w, nb, hop_length=882, drop=0.2):
        super().__init__()
        assert hop_length == 882, 'raw1d fue disenado para hop_length=882 (strides 2*3*3*7*7)'
        strides = (2, 3, 3, 7, 7)
        chans = [max(8, w // 2), max(8, w // 2), w, w, w]
        layers = []
        cin = 1
        for i, (s, c) in enumerate(zip(strides, chans)):
            layers.append(('rblock%d' % (i + 1), nn.Sequential(
                nn.Conv1d(cin, c, 2 * s + 1, stride=s, padding=s, bias=False),
                nn.BatchNorm1d(c), nn.ReLU(inplace=True), SEBlock1d(c)
            )))
            cin = c
        layers += temporal_stack(w, max(2, nb - 1), drop=drop)
        self.net = nn.Sequential(OrderedDict(layers))

    def forward(self, wav_1ch):
        return self.net(wav_1ch)


class CQT2DBranch(nn.Module):
    """Rama espectral log-CQT [B, 1, F, T] -> [B, w, T]. Limita el pooling vertical a max. 3
    etapas para preservar resolucion de semitonos antes de colapsar frecuencia -> canales."""
    def __init__(self, w, nb, n_bins=84, drop=0.15):
        super().__init__()
        c0 = max(8, w // 4)
        chans = ([c0, c0 * 2, c0 * 2, c0 * 4, c0 * 4] + [c0 * 4] * 8)[:nb]
        layers = []
        cin, f = 1, n_bins
        for i, c in enumerate(chans):
            do_pool = (i < 3) and (f // 2 >= 8)
            layers.append(('cblock%d' % (i + 1), LearnableMultiScaleConv2d(cin, c, pool_freq=do_pool, drop=drop)))
            cin = c
            if do_pool:
                f = f // 2
        layers.append(('collapse', Collapse(cin, f, w)))
        self.net = nn.Sequential(OrderedDict(layers))

    def forward(self, cqt_2d):
        return self.net(cqt_2d)


class HybridFusionBackbone(nn.Module):
    """Doble entrada: aplica Conv1D sobre la serie de tiempo cruda [B, 1, N] y Conv2D sobre
    el espectrograma log-CQT [B, 1, F, T], fusiona ambas representaciones y aplica bloques
    temporales dilatados multiescala."""
    def __init__(self, w, nb, a, drop=0.2):
        super().__init__()
        self.raw_branch = Raw1DBranch(w, max(2, nb - 1), hop_length=a['hop_length'], drop=drop)
        self.cqt_branch = CQT2DBranch(w, min(3, nb), n_bins=a['cqt_n_bins'], drop=drop * 0.75)
        self.fusion = nn.Sequential(
            nn.Conv1d(w * 2, w, 1, bias=False),
            nn.BatchNorm1d(w), nn.ReLU(inplace=True), SEBlock1d(w)
        )
        self.temporal = nn.Sequential(OrderedDict(temporal_stack(w, max(2, nb - 1), drop=drop)))

    def forward(self, wav_1ch, cqt_2d, target_T):
        xr = self.raw_branch(wav_1ch)
        xc = self.cqt_branch(cqt_2d)
        if xr.shape[-1] != target_T:
            xr = F.interpolate(xr, size=target_T, mode='linear', align_corners=False)
        if xc.shape[-1] != target_T:
            xc = F.interpolate(xc, size=target_T, mode='linear', align_corners=False)
        xf = self.fusion(torch.cat([xr, xc], dim=1))
        return self.temporal(xf)


class Heads(nn.Module):
    """Cabezas por posicion (cuerda/traste). pluck y expr tienen una distribucion POR CLASE Y POR
    FRAME, asi cada nota lleva su propia tecnica aunque suenen varias a la vez."""
    def __init__(self, d, C, P, E):
        super().__init__()
        self.C, self.P, self.E = C, P, E
        self.heat, self.dur, self.off = nn.Conv1d(d, C, 1), nn.Conv1d(d, C, 1), nn.Conv1d(d, C, 1)
        self.pluck, self.expr = nn.Conv1d(d, C * P, 1), nn.Conv1d(d, C * E, 1)
        for h in (self.heat, self.off):
            nn.init.constant_(h.bias, -4.6)             # prior ~1 % (eventos escasos)

    def forward(self, x):
        B, _, T = x.shape
        return dict(heat=self.heat(x), dur=self.dur(x), off=self.off(x),
                    pluck=self.pluck(x).view(B, self.C, self.P, T),
                    expr=self.expr(x).view(B, self.C, self.E, T))


class AuralNet(nn.Module):
    def __init__(self, instrument, family, size, audio=None):
        super().__init__()
        assert family in FAMILIES and size in SIZES and instrument in INSTRUMENTS
        a = dict(AUDIO_DEFAULTS); a.update(audio or {})
        a['n_samples'] = int(round(a['window_s'] * a['sample_rate']))
        self.audio, self.instrument, self.family, self.size = a, instrument, family, size
        inst = INSTRUMENTS[instrument]
        self.C, self.P, self.E = n_positions(instrument), len(inst['pluck']), len(inst['expr'])
        self.T = a['n_samples'] // a['hop_length']
        w, nb = SIZES[size]['width'], SIZES[size]['blocks']

        self.frontend = None if family == 'raw1d' else LogCQT(a)
        if family == 'raw1d':
            self.backbone = Raw1DBranch(w, nb, hop_length=a['hop_length'])
        elif family == 'cnn2d':
            self.backbone = CQT2DBranch(w, nb, n_bins=a['cqt_n_bins'])
        elif family == 'hybrid':
            self.backbone = HybridFusionBackbone(w, nb, a)
        else:
            raise ValueError(family)

        self.neck = LearnableMultiScaleConv1d(w, w, kernels=(3, 7), dilation=1, drop=0.15)
        self.heads = Heads(w, self.C, self.P, self.E)

    def forward(self, wav):                              # wav [B, N]
        if self.family == 'raw1d':
            x = self.backbone(wav.unsqueeze(1))
        elif self.family == 'cnn2d':
            s = self.frontend(wav)                       # [B, F, T]
            x = self.backbone(s.unsqueeze(1))
        elif self.family == 'hybrid':
            s = self.frontend(wav)                       # [B, F, T]
            x = self.backbone(wav.unsqueeze(1), s.unsqueeze(1), self.T)
        if x.shape[-1] != self.T:
            x = F.interpolate(x, size=self.T, mode='linear', align_corners=False)
        return self.heads(self.neck(x))


def build_model(instrument, family, size, audio=None):
    return AuralNet(instrument, family, size, audio)
