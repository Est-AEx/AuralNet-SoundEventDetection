# Inspeccion con forward hooks: formas reales, parametros, MACs aproximados y campo receptivo.
import torch
import torch.nn as nn


def _macs(m, out):
    if isinstance(m, (nn.Conv1d, nn.Conv2d)):
        k = 1
        for v in m.kernel_size:
            k *= v
        return int(out[0].numel() * (m.in_channels // m.groups) * k)   # por muestra (batch=1)
    if isinstance(m, nn.Linear):
        return int(out[0].numel() * m.in_features)
    return 0


def inspect_model(model, example):
    """Devuelve lista de filas (una por modulo hoja, en orden de ejecucion).
    MACs: solo Conv/Linear; no incluye el CQT del frontend (coste fijo, sin parametros)."""
    rows, hooks = [], []
    for name, m in model.named_modules():
        if next(m.children(), None) is not None or name == '':
            continue
        def hook(mod, inp, out, name=name):
            o = out if torch.is_tensor(out) else None
            if o is None:
                return
            i = inp[0] if inp and torch.is_tensor(inp[0]) else None
            rows.append(dict(
                name=name, type=mod.__class__.__name__,
                in_shape=tuple(i.shape) if i is not None else None, out_shape=tuple(o.shape),
                params=sum(p.numel() for p in mod.parameters(recurse=False) if p.requires_grad),
                non_trainable=sum(p.numel() for p in mod.parameters(recurse=False) if not p.requires_grad)
                              + sum(b.numel() for b in mod.buffers(recurse=False)),
                macs=_macs(mod, o), mod=mod))
        hooks.append(m.register_forward_hook(hook))
    was = model.training
    model.eval()
    with torch.no_grad():
        model(example)
    model.train(was)
    for h in hooks:
        h.remove()
    return rows


def temporal_receptive_field(model, rows):
    """Campo receptivo temporal (s) aproximado a lo largo del eje de tiempo."""
    a = model.audio
    raw = model.family in ('raw1d', 'hybrid')
    rf, jump = (1, 1) if raw else (int(0.05 * a['sample_rate']), a['hop_length'])
    for r in rows:
        if not (r['name'].startswith('backbone') or r['name'].startswith('neck')):
            continue
        if model.family == 'hybrid' and 'cqt_branch' in r['name']:
            continue
        m = r['mod']
        if isinstance(m, nn.Conv1d):
            k, d, s = m.kernel_size[0], m.dilation[0], m.stride[0]
        elif isinstance(m, nn.Conv2d):
            k, d, s = m.kernel_size[1], m.dilation[1], m.stride[1]
        else:
            continue
        rf += (k - 1) * d * jump
        jump *= s
    return rf / a['sample_rate']


def summarize(model, rows):
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    nt = sum(p.numel() for p in model.parameters() if not p.requires_grad) + sum(b.numel() for b in model.buffers())
    return dict(params=tr, non_trainable=nt, macs=sum(r['macs'] for r in rows),
                receptive_field_s=temporal_receptive_field(model, rows))
