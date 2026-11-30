#!/usr/bin/env python
# Entrenamiento de AuralNet con checkpoints reanudables y progreso estilo YOLO.
#   python scripts/train.py --instrument guitar --model hybrid --size base --resume auto
import argparse, json, signal, sys, time, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import common as C
from models.auralnet_models import build_model
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def parse():
    p = argparse.ArgumentParser(description='Entrena un modelo AuralNet')
    p.add_argument('--instrument', required=True, choices=['bass', 'guitar'])
    p.add_argument('--model', required=True, choices=['raw1d', 'cnn2d', 'hybrid'], help='familia')
    p.add_argument('--size', default='base', choices=['atom', 'nano', 'tiny', 'base', 'wide'])
    p.add_argument('--config', default=None, help='JSON de entrenamiento (por defecto configs/<inst>/<model>_<size>.json)')
    p.add_argument('--data-dir', default=None, help='carpeta DATASETS que contiene los datasets (por defecto la guardada en splits.json)')
    p.add_argument('--splits-dir', default=None, help='por defecto data/splits/<instrumento>')
    p.add_argument('--out-dir', default=None, help='por defecto runs/<instrumento>; el run va en <out-dir>/<model>_<size>')
    p.add_argument('--resume', default='none', help="'auto' | 'none' | ruta a un .pt")
    p.add_argument('--overwrite', action='store_true', help='permite empezar de cero aunque ya exista last.pt')
    p.add_argument('--epochs', type=int); p.add_argument('--batch-size', type=int)
    p.add_argument('--lr', type=float); p.add_argument('--device', default=None)
    p.add_argument('--workers', type=int); p.add_argument('--seed', type=int)
    p.add_argument('--save-every', type=int, help='guardar epoch_XXX.pt cada N epocas')
    p.add_argument('--max-batches', type=int, default=None, help='limita batches/epoca (prueba rapida)')
    return p.parse_args()


class Progress:
    """Barra tipo YOLO. Usa tqdm si esta instalado; si no, imprime cada ~10 batches."""
    def __init__(self, loader, total):
        self.it, self.total, self.bar = loader, total, None
        if tqdm:
            self.bar = tqdm(loader, total=total, ncols=140, leave=True,
                            bar_format='{desc} {percentage:3.0f}%|{bar:12}| {n_fmt}/{total_fmt} {postfix} [{elapsed}<{remaining}]')

    def __iter__(self):
        if self.bar:
            return iter(self.bar)
        return iter(self.it)

    def update(self, desc, post, i):
        if self.bar:
            self.bar.set_description_str(desc); self.bar.set_postfix_str(post)
        elif i % 10 == 0 or i + 1 == self.total:
            print(f'{desc} {i + 1}/{self.total} {post}')

    def close(self):
        if self.bar:
            self.bar.close()


def mem_gb():
    return torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0


def main():
    args = parse()
    cfg = C.resolve_config(args.instrument, args.model, args.size, args.config)
    t = cfg['train']
    for k, v in (('epochs', args.epochs), ('batch_size', args.batch_size), ('lr', args.lr),
                 ('num_workers', args.workers), ('seed', args.seed), ('save_every', args.save_every)):
        if v is not None:
            t[k] = v
    if args.device:
        t['device'] = args.device
    device = C.pick_device(t['device'])
    C.seed_everything(t['seed'])

    splits_dir = Path(args.splits_dir) if args.splits_dir else C.ROOT / 'data' / 'splits' / args.instrument
    out_root = Path(args.out_dir) if args.out_dir else C.ROOT / 'runs' / args.instrument
    run_dir = out_root / f'{args.model}_{args.size}'
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.resume == 'none' and (run_dir / 'last.pt').exists() and not args.overwrite:
        sys.exit(f'Ya existe un entrenamiento en {run_dir}. Usa --resume auto para continuarlo '
                 f'o --overwrite para empezar de cero.')

    tr_recs, meta = C.read_split(splits_dir, 'train', args.instrument, args.data_dir)
    va_recs, _ = C.read_split(splits_dir, 'val', args.instrument, args.data_dir)
    if not tr_recs or not va_recs:
        sys.exit('Los splits train/val estan vacios. Revisa la seccion 11-12 del notebook.')
    sh = C.split_hash(splits_dir)

    model = build_model(args.instrument, args.model, args.size, cfg['audio']).to(device)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=t['lr'], weight_decay=t['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, t['epochs']), eta_min=t['lr'] * 0.01)
    use_amp = bool(t['amp']) and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    start_epoch, best, best_epoch, bad, history = 0, -1.0, -1, 0, []
    ck = None
    if args.resume == 'auto':
        ck = C.find_last_checkpoint(run_dir)
        print(f'[resume auto] {"usando " + str(ck) if ck else "no hay checkpoint valido, se empieza de cero"}')
    elif args.resume != 'none':
        ck = Path(args.resume)
    if ck:
        st = C.load_checkpoint(ck, device)
        if st['splits_hash'] != sh:
            sys.exit('El checkpoint fue entrenado con OTROS splits: no se puede reanudar (comparacion injusta).')
        if st['cfg_hash'] != C.cfg_hash(cfg):
            print('[aviso] la configuracion cambio desde el checkpoint (se continua igualmente).')
        model.load_state_dict(st['model']); opt.load_state_dict(st['optimizer']); sched.load_state_dict(st['scheduler'])
        if use_amp and st.get('scaler'):
            scaler.load_state_dict(st['scaler'])
        start_epoch, best, best_epoch, bad, history = st['epoch'] + 1, st['best_metric'], st['best_epoch'], st['bad_epochs'], st['history']
        C.set_rng_state(st['rng'])
        print(f'[resume] continuando en la epoca {start_epoch + 1}/{t["epochs"]} (mejor score val={best:.4f} @ {best_epoch + 1})')

    train_ds = C.NoteWindows(tr_recs, cfg, args.instrument, train=True)
    val_ds = C.NoteWindows(va_recs, cfg, args.instrument, train=False)
    print(f'\nAuralNet | {args.instrument} | {args.model}/{args.size} | {n_par / 1e6:.3f} M params | device={device} amp={use_amp}')
    print(f'train: {len(tr_recs)} grabaciones, {len(train_ds)} ventanas | val: {len(va_recs)} grabaciones, {len(val_ds)} ventanas | splits={sh}')
    print(f'run: {run_dir}\n')

    def state(epoch):
        return dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                    scaler=scaler.state_dict() if use_amp else None, epoch=epoch, best_metric=best, best_epoch=best_epoch,
                    bad_epochs=bad, history=history, rng=C.get_rng_state(), cfg=cfg, cfg_hash=C.cfg_hash(cfg),
                    splits_hash=sh, torch_version=torch.__version__)

    def on_term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)

    keys = ('heat', 'dur', 'off', 'pluck', 'expr', 'string_excl', 'total')
    epoch = start_epoch - 1
    try:
        for epoch in range(start_epoch, t['epochs']):
            t_ep = time.time()
            g = torch.Generator(); g.manual_seed(t['seed'] + epoch)
            loader = torch.utils.data.DataLoader(train_ds, batch_size=t['batch_size'], shuffle=True, generator=g,
                                                 num_workers=t['num_workers'], pin_memory=device.type == 'cuda',
                                                 drop_last=len(train_ds) > 2 * t['batch_size'])
            nb = min(len(loader), args.max_batches) if args.max_batches else len(loader)
            print(f"{'Epoch':>9} {'GPU_mem':>8} {'heat':>7} {'dur':>7} {'off':>7} {'pluck':>7} {'expr':>7} {'excl':>7} {'total':>7}")
            model.train()
            run = {k: 0.0 for k in keys}
            prog = Progress(loader, nb)
            t_b = time.time()
            for i, (wav, tg) in enumerate(prog):
                if i >= nb:
                    break
                wav = wav.to(device, non_blocking=True)
                tg = {k: v.to(device, non_blocking=True) for k, v in tg.items()}
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    out = model(wav)
                L = C.compute_losses(out, tg, t['loss_weights'], instrument=args.instrument)
                scaler.scale(L['total']).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), t['grad_clip'])
                scaler.step(opt); scaler.update()
                for k in keys:
                    run[k] += float(L[k])
                dt = time.time() - t_b; t_b = time.time()
                desc = f'{epoch + 1:>4}/{t["epochs"]:<4} {mem_gb():>6.2f}G ' + ' '.join(f'{run[k] / (i + 1):>7.4f}' for k in keys)
                prog.update(desc, f'{dt * 1000:.0f}ms/batch {wav.shape[0] / max(dt, 1e-9):.1f}smp/s lr={opt.param_groups[0]["lr"]:.2e}', i)
            prog.close()
            train_loss = {k: run[k] / max(1, nb) for k in keys}
            sched.step()
            t_train = time.time() - t_ep

            # ---- validacion
            model.eval()
            vl, vn = 0.0, 0
            with torch.no_grad():
                for wav, tg in torch.utils.data.DataLoader(val_ds, batch_size=t['batch_size'], num_workers=t['num_workers']):
                    out = model(wav.to(device))
                    vl += float(C.compute_losses(out, {k: v.to(device) for k, v in tg.items()}, t['loss_weights'], instrument=args.instrument)['total']); vn += 1
            vm = C.evaluate_split(model, va_recs, cfg, device, cfg['decode']['threshold'])
            f1 = vm['note_f1']
            score = 0.7 * f1 + 0.3 * vm['map50']
            improved = score > best + 1e-4
            if improved:
                best, best_epoch, bad = score, epoch, 0
            else:
                bad += 1
            history.append(dict(epoch=epoch + 1, **{'train_' + k: v for k, v in train_loss.items()}, val_loss=vl / max(1, vn),
                                val_note_p=vm['note_p'], val_note_r=vm['note_r'], val_note_f1=f1, val_map50=vm['map50'],
                                val_map50_95=vm['map50_95'], val_score=score, lr=opt.param_groups[0]['lr'], epoch_time_s=time.time() - t_ep))
            print(f"{'':>9} {'val_loss':>9} {'P':>7} {'R':>7} {'F1':>7} {'mAP50':>7} {'mAP50-95':>9} {'onsMAE_ms':>10} {'pitchF1':>8}")
            print(f"{'val':>9} {vl / max(1, vn):>9.4f} {vm['note_p']:>7.3f} {vm['note_r']:>7.3f} {f1:>7.3f} {vm['map50']:>7.3f} "
                  f"{vm['map50_95']:>9.3f} {vm['onset_mae_ms']:>10.1f} {vm['pitch_f1']:>8.3f}")
            print(f"  epoca {epoch + 1}/{t['epochs']} | train {t_train:.0f}s | total {time.time() - t_ep:.0f}s | "
                  f"mejor score={best:.4f} (F1={f1:.4f}, epoca {best_epoch + 1}){' *' if improved else ''} | sin mejora: {bad}/{t['patience']}\n")

            C.save_checkpoint(run_dir / 'last.pt', state(epoch))
            if improved:
                C.save_checkpoint(run_dir / 'best.pt', state(epoch))
            if t['save_every'] and (epoch + 1) % t['save_every'] == 0:
                C.save_checkpoint(run_dir / f'epoch_{epoch + 1:03d}.pt', state(epoch))
            with open(run_dir / 'history.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(history[0].keys())); w.writeheader(); w.writerows(history)
            if bad >= t['patience']:
                print(f'Early stopping: {t["patience"]} epocas sin mejorar la validacion.')
                break
    except KeyboardInterrupt:
        print(f'\n[interrumpido] el ultimo checkpoint completo es la epoca {epoch + 1}. '
              f'Reanuda con: python scripts/train.py --instrument {args.instrument} --model {args.model} --size {args.size} --resume auto')
        sys.exit(130)

    # ---- fin: umbral de deteccion ajustado SOLO con validacion
    if (run_dir / 'best.pt').exists():
        model.load_state_dict(C.load_checkpoint(run_dir / 'best.pt', device)['model'])
        sweep = {}
        for thr in cfg['decode']['sweep']:
            sweep[str(thr)] = C.evaluate_split(model, va_recs, cfg, device, thr, full_ap=False)['note_f1']
        bt = max(cfg['decode']['sweep'], key=lambda x: sweep[str(x)])
        json.dump(dict(threshold=bt, val_note_f1=sweep[str(bt)], sweep=sweep, best_epoch=best_epoch + 1),
                  open(run_dir / 'thresholds.json', 'w'), indent=2)
        print(f'Umbral elegido en validacion: {bt} (F1={sweep[str(bt)]:.4f}). Guardado en {run_dir / "thresholds.json"}')
    print(f'Listo. Evalua en test con: python scripts/evaluate.py --instrument {args.instrument} --model {args.model} --size {args.size}')


if __name__ == '__main__':
    main()
