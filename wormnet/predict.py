"""Step 3: run the trained network over a video and compare it with the tracker.

    python -m wormnet.predict gili01_wormtrack.npz gili01.avi wormnet.pt --preview 2130,5704,8543

Writes <project>_wormnet.npz (head and tail position + confidence per frame, full-res px),
prints how it compares with the tracker and with your validation clicks, and writes
wormnet_preview.jpg for the frames listed with --preview.
"""
import argparse, os
import numpy as np, cv2, torch
from . import data as D
from .model import WormNet


def peak(m):
    j = int(m.argmax()); y, x = divmod(j, m.shape[1])
    return x, y, float(m[y, x])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('project'); ap.add_argument('video'); ap.add_argument('weights')
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--preview', default='')
    ap.add_argument('--batch', type=int, default=16)
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    ck = torch.load(a.weights, map_location=dev)
    meta = ck['meta']; scale, crop = int(meta['scale']), int(meta['crop'])
    net = WormNet(int(meta['base'])).to(dev); net.load_state_dict(ck['state']); net.eval()
    src = D.Source(a.project, a.video, scale)
    tr = src.tr
    prev = [int(x) for x in a.preview.split(',') if x]
    frames = np.unique(np.r_[src.tracked[::a.step], prev]).astype(int)
    H = np.full((len(frames), 3), np.nan); T = np.full((len(frames), 3), np.nan)
    tiles = {}
    for b0 in range(0, len(frames), a.batch):
        fb = frames[b0:b0 + a.batch]
        xs, offs = [], []
        for i in fb:
            A = src.absorbance(int(i))
            c = tr.CL[i].astype(float).mean(0) / scale
            x, off = D.crop_at(A, c, crop)
            xs.append(x); offs.append(off)
        with torch.no_grad():
            out = torch.sigmoid(net(torch.from_numpy(np.array(xs)[:, None] / 3.0).float().to(dev))).cpu().numpy()
        for j, i in enumerate(fb):
            hx, hy, hc = peak(out[j, 1]); tx, ty, tc = peak(out[j, 2])
            H[b0 + j] = ((hx + offs[j][0]) * scale, (hy + offs[j][1]) * scale, hc)
            T[b0 + j] = ((tx + offs[j][0]) * scale, (ty + offs[j][1]) * scale, tc)
            if i in prev:
                im = cv2.cvtColor((255 * np.exp(-xs[j])).clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                ov = im.copy()
                ov[out[j, 0] > 0.5] = (255, 255, 0)
                cv2.circle(ov, (hx, hy), 5, (0, 0, 255), -1); cv2.circle(ov, (tx, ty), 5, (0, 255, 0), -1)
                trk = im.copy()
                P = (tr.CL[i].astype(float) / scale - offs[j]).astype(np.int32)
                cv2.polylines(trk, [P], False, (255, 255, 0), 1)
                cv2.circle(trk, tuple(P[0]), 5, (0, 0, 255), -1); cv2.circle(trk, tuple(P[-1]), 5, (0, 255, 0), -1)
                cv2.putText(trk, f'{i} tracker', (5, 16), 0, 0.5, (0, 0, 0), 1)
                cv2.putText(ov, f'network  head {hc:.2f} tail {tc:.2f}', (5, 16), 0, 0.5, (0, 0, 0), 1)
                tiles[i] = np.hstack([im, trk, ov])
        if b0 % (a.batch * 50) == 0:
            print(f'{b0}/{len(frames)}', flush=True)
    base = os.path.splitext(a.project)[0]
    np.savez_compressed(base + '_wormnet.npz', frames=frames, head=H, tail=T)
    if tiles:
        cv2.imwrite('wormnet_preview.jpg', np.vstack([tiles[i] for i in prev if i in tiles]))
    # ---- comparison with the tracker ------------------------------------------------------
    d = lambda p, q: np.linalg.norm(p - q, axis=1)
    Ht, Tt = tr.CL[frames, 0].astype(float), tr.CL[frames, -1].astype(float)
    conf = (H[:, 2] > 0.5) & (T[:, 2] > 0.5)
    trusted = np.isin(frames, src.trusted)
    m = trusted & conf
    w = 2 * tr.R * 4
    if m.any():
        same = d(H[m, :2], Ht[m]) + d(T[m, :2], Tt[m]) <= d(H[m, :2], Tt[m]) + d(T[m, :2], Ht[m])
        print(f'trusted frames (tracker reliable): n={m.sum()}, network confident in '
              f'{100 * m.sum() / trusted.sum():.0f}%, same head/tail as tracker in {100 * same.mean():.1f}%, '
              f'head distance median {np.median(d(H[m, :2], Ht[m])):.0f} px, '
              f'tail {np.median(d(T[m, :2], Tt[m])):.0f} px (body width {w:.0f} px)')
    o = ~trusted
    print(f'other frames: n={o.sum()}, network confident about the head in '
          f'{100 * np.mean(H[o, 2] > 0.5):.0f}%, about the tail in {100 * np.mean(T[o, 2] > 0.5):.0f}%')
    ex = src.extra
    if 'val_frames' in ex and len(ex['val_frames']):
        vf = np.asarray(ex['val_frames'], int); vh = np.asarray(ex['val_head'], float); vt = np.asarray(ex['val_tail'], float)
        idx = {int(f): k for k, f in enumerate(frames)}
        keep = [k for k, f in enumerate(vf) if int(f) in idx]
        if keep:
            j = np.array([idx[int(vf[k])] for k in keep])
            for nm, click, net_p, trk_p in (('head', vh[keep], H[j, :2], Ht[j]), ('tail', vt[keep], T[j, :2], Tt[j])):
                ok = np.isfinite(click[:, 0])
                if ok.any():
                    print(f'your clicks, {nm} (n={ok.sum()}): network median error '
                          f'{np.median(d(net_p[ok], click[ok])):.0f} px, tracker '
                          f'{np.median(d(trk_p[ok], click[ok])):.0f} px')


if __name__ == '__main__':
    main()
