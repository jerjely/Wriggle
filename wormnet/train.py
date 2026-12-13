"""Step 2 (GPU machine or Colab): train WormNet from one or more packs.

    python -m wormnet.train gili01_wormtrack_pack_s2.npz --epochs 25

Writes wormnet.pt (the best network on the held-out hand-labelled frames, or the latest
one if no frames were labelled), wormnet_last.pt, and train_preview_*.jpg.
Runs on CUDA if available, else Apple MPS, else CPU.

Synthetic worms are drawn once before training (--pool, a few minutes) and then reused
with rotations, flips and noise, so that the GPU is not kept waiting for the CPU.
"""
import os, argparse, time
import numpy as np, cv2, torch
from torch.utils.data import IterableDataset, DataLoader
from . import data as D
from .model import WormNet, loss_fn

_PACKS = None


def _init(files):
    global _PACKS
    cv2.setNumThreads(0)
    _PACKS = [D.Pack(f) for f in files]


def _draw(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(len(_PACKS)))
    pk = _PACKS[k]
    P = D.random_shape(pk, rng, pk.crop)
    src = pk if len(pk.tex) else _PACKS[int(rng.choice([j for j, q in enumerate(_PACKS) if len(q.tex)]))]
    T = src.tex[int(rng.integers(len(src.tex)))]      # a pack without textures (e.g. a worm that is
    #                                                    coiled up all video) borrows another video's
    if rng.random() < 0.5:
        T = np.roll(T, int(rng.integers(-12, 13)), axis=0)
    f = rng.uniform(1.0, 1.3)
    w = T.shape[1]
    Tw = cv2.resize(T, (int(round(w * f)) // 2 * 2 + 1, T.shape[0]), interpolation=cv2.INTER_LINEAR)
    o = (Tw.shape[1] - w) // 2
    A = D.render(P, np.ascontiguousarray(Tw[:, o:o + w]), pk.crop, rng)
    return np.clip(A / 3 * 255, 0, 255).astype(np.uint8), P.astype(np.float32), k


def build_pool(files, n, workers):
    import multiprocessing as mp
    t0 = time.time()
    seeds = [int(s) for s in np.random.SeedSequence().generate_state(n)]
    if workers > 0:
        with mp.get_context('spawn').Pool(workers, initializer=_init, initargs=(files,)) as pool:
            res = pool.map(_draw, seeds, chunksize=16)
    else:
        _init(files)
        res = [_draw(s) for s in seeds]
    print(f'drew {n} synthetic worms in {time.time() - t0:.0f}s', flush=True)
    return (np.array([r[0] for r in res]), np.array([r[1] for r in res]),
            np.array([r[2] for r in res]))


class Stream(IterableDataset):
    def __init__(self, packs, pool, p_real=0.25, p_lab=0.25, seed=0):
        self.packs, self.pool, self.p_real, self.seed = packs, pool, p_real, seed
        self.lab = [pk for pk in packs if len(pk.lab_train)]
        self.p_lab = p_lab if self.lab else 0.0
        # frames where the tracker's own line counts as the truth: only from videos without
        # enough hand labels. Where the body was drawn by hand, the drawing is the truth.
        self.real = [pk for pk in packs if len(pk.real_img) and len(pk.lab_train) < 40]
        if not self.real:
            self.p_real = 0.0
            if self.lab:
                self.p_lab = p_lab + p_real

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + 1000 * (info.id if info else 0) + int(time.time()) % 100000)
        cv2.setNumThreads(0)
        img, cur, idx = self.pool
        while True:
            r = rng.random()
            if r < self.p_lab:
                a, t = self.lab[int(rng.integers(len(self.lab)))].labelled(rng)
            elif r < self.p_lab + self.p_real:
                a, t = self.real[int(rng.integers(len(self.real)))].real(rng)
            else:
                j = int(rng.integers(len(img)))
                pk = self.packs[int(idx[j])]
                crop = pk.crop
                a = img[j].astype(np.float32) / 255 * 3
                P = cur[j].astype(float)
                k = int(rng.integers(4))
                a = np.rot90(a, k).copy()
                for _ in range(k):
                    P = np.c_[P[:, 1], crop - 1 - P[:, 0]]
                if rng.random() < 0.5:
                    a = a[:, ::-1].copy(); P[:, 0] = crop - 1 - P[:, 0]
                a, t = D.degrade(a, rng), D.targets(P, crop, pk.Rw)
            yield torch.from_numpy(np.ascontiguousarray(a)[None] / 3.0), torch.from_numpy(t)


def preview(x, out, tgt, fn, n=6):
    rows = []
    p = torch.sigmoid(out).cpu().numpy(); x = x.cpu().numpy(); tgt = tgt.cpu().numpy()
    for i in range(min(n, len(x))):
        im = cv2.cvtColor((255 * np.exp(-3 * x[i, 0])).clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        def ov(m):
            o = im.copy()
            o[m[0] > 0.5] = (255, 255, 0); o[m[1] > 0.3] = (0, 0, 255); o[m[2] > 0.3] = (0, 255, 0)
            return o
        rows.append(np.hstack([im, ov(tgt[i]), ov(p[i])]))
    cv2.imwrite(fn, np.vstack(rows))


def evaluate(net, hold, dev):
    """Held-out hand-labelled frames: is the head / tail found within one body width,
    and does the network's midline follow the drawn body?"""
    hh, tt, mm = [], [], []
    for a, t, P, Rw in hold:
        with torch.no_grad():
            o = torch.sigmoid(net(torch.from_numpy(a[None, None] / 3.0).float().to(dev)))[0].cpu().numpy()
        for ch, target, acc in ((1, P[0], hh), (2, P[-1], tt)):
            j = int(o[ch].argmax()); y, x = divmod(j, o.shape[2])
            ok = o[ch, y, x] >= 0.5 and np.hypot(x - target[0], y - target[1]) <= 2 * Rw
            acc.append(bool(ok))
        truth = t[0] > 0.5
        mm.append(float((o[0][truth] > 0.5).mean()) if truth.any() else np.nan)
    return float(np.mean(hh)), float(np.mean(tt)), float(np.nanmean(mm))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('packs', nargs='+')
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--steps', type=int, default=500, help='steps per epoch')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--base', type=int, default=24)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--pool', type=int, default=3000, help='synthetic worms drawn before training')
    ap.add_argument('--out', default='wormnet.pt')
    ap.add_argument('--resume', default=None, help='continue from an existing network')
    a = ap.parse_args()
    from .devcheck import pick_device
    # the GPU only if its results (forward pass and weight gradients) match the CPU's
    dev = pick_device(training=True, log=lambda m: print(m, flush=True))
    print('device:', dev, flush=True)
    packs = [D.Pack(f) for f in a.packs]
    hold = [(x, t, P, pk.Rw) for pk in packs for x, t, P in pk.holdout()]
    ntrain = sum(len(pk.lab_train) for pk in packs)
    print(f'hand-labelled frames: {ntrain} for training, {len(hold)} held out for testing', flush=True)
    assert any(len(pk.tex) for pk in packs), 'no pack contains a worm texture: track a video in which the worm lies free'
    for f, pk in zip(a.packs, packs):
        print(f'  {os.path.basename(f)}: {len(pk.lab_train) + len(pk.lab_test)} labels, {len(pk.tex)} textures'
              + ('' if len(pk.tex) else ' (borrows the other videos\' textures)'), flush=True)
    pool = build_pool(a.packs, a.pool, a.workers)
    net = WormNet(a.base).to(dev)
    lr = a.lr
    if a.resume:
        net.load_state_dict(torch.load(a.resume, map_location=dev, weights_only=True)['state'])
        lr = a.lr / 4                      # fine-tuning: gentler steps
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=a.epochs * a.steps)
    stream = Stream(packs, pool)
    print(f'training mix: {100 * stream.p_lab:.0f}% hand-labelled frames, {100 * stream.p_real:.0f}% frames with the '
          f"tracker's line, {100 * (1 - stream.p_lab - stream.p_real):.0f}% synthetic worms", flush=True)
    dl = iter(DataLoader(stream, batch_size=a.batch, num_workers=a.workers))
    meta = dict(scale=packs[0].scale, crop=packs[0].crop, Rw=packs[0].Rw, base=a.base)
    last = a.out.replace('.pt', '_last.pt')
    best = -1.0
    if a.resume and hold:                  # only a network that beats the starting one is saved
        net.eval()
        hh, tt, mm = evaluate(net, hold, dev)
        best = hh + tt + 0.5 * mm
        print(f'starting network on the held-out frames: head found {100 * hh:.0f}%  '
              f'tail {100 * tt:.0f}%  midline {100 * mm:.0f}%', flush=True)
        if not os.path.exists(a.out):
            torch.save(dict(state=net.state_dict(), meta=meta), a.out)
    for ep in range(a.epochs):
        net.train(); t0 = time.time(); acc = np.zeros(2)
        for st in range(a.steps):
            x, t = next(dl); x, t = x.float().to(dev), t.to(dev)
            out = net(x)
            loss, h, c = loss_fn(out, t)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            acc += (h, c)
        net.eval()
        msg = (f'epoch {ep + 1}/{a.epochs}  heat {acc[0] / a.steps:.4f}  coord {acc[1] / a.steps:.3f}'
               f'  {time.time() - t0:.0f}s')
        state = dict(state=net.state_dict(), meta=meta)
        torch.save(state, last)
        if hold:
            hh, tt, mm = evaluate(net, hold, dev)
            score = hh + tt + 0.5 * mm
            msg += f'  | held-out: head found {100 * hh:.0f}%  tail {100 * tt:.0f}%  midline {100 * mm:.0f}%'
            if score > best:
                best = score
                torch.save(state, a.out)
                msg += '  <- best so far, saved'
        else:
            torch.save(state, a.out)
        print(msg, flush=True)
        with torch.no_grad():
            preview(x, net(x), t, f'train_preview_{ep + 1:03d}.jpg')


if __name__ == '__main__':
    main()
