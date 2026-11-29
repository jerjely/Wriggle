"""Optional WormNet support for the tracker: midline and tip evidence from the image.

The network (trained with the wormnet package) sees what the outline cannot: where the
body runs when it lies on or along itself, and where the two tips are. The tracker keeps
deciding which tip is the head; the network only says where body and tips are.
"""
import numpy as np, cv2
from scipy import ndimage as ndi


class NetHelper:
    def __init__(self, weights):
        """weights: one .pt file or a list of them. Several networks are combined: a tip
        counts if any of them finds it, and the last one in the list (by file name) decides
        whether a tip looks like a head or a tail when it has an opinion."""
        import torch
        from wormnet.model import WormNet
        self.torch = torch
        self.dev = 'cuda' if torch.cuda.is_available() else (
            'mps' if torch.backends.mps.is_available() else 'cpu')
        files = [weights] if isinstance(weights, str) else sorted(weights)
        self.nets = []
        for fn in files:
            ck = torch.load(fn, map_location=self.dev, weights_only=True)
            net = WormNet(int(ck['meta']['base'])).to(self.dev)
            net.load_state_dict(ck['state'])
            net.eval()
            self.nets.append(net)
            self.meta = ck['meta']
        self.scale = int(self.meta['scale'])            # network resolution = full / scale
        self.path = files
        if self.dev != 'cpu':                 # an older PyTorch may lack an operation on this device
            try:
                with torch.no_grad():
                    for net in self.nets:
                        net(torch.zeros(1, 1, 64, 64, device=self.dev))
            except Exception:
                self.dev = 'cpu'
                for net in self.nets:
                    net.to('cpu')
        self.min_conf = 0.25      # tip candidates below this are ignored
        self.reach = 8            # tracker px beyond the outline within which network evidence counts

    def infer(self, gray_net, bg_net, mask_q, q_scale=4):
        """gray_net / bg_net: frame and background at network resolution;
        mask_q: body mask at tracker (quarter) resolution.
        Returns dict with, in tracker-resolution coordinates:
          mid   - midline probability map (same shape as mask_q)
          pts   - (K, 2) points on the thinned midline
          tips  - (T, 5) x, y, confidence, head score, tail score of tip candidates"""
        f = q_scale / self.scale                         # tracker px -> network px
        ys, xs = np.nonzero(mask_q)
        if len(xs) == 0:
            return None
        pad = int(2.5 * self.meta['Rw'])
        x0 = max(int(xs.min() * f) - pad, 0); y0 = max(int(ys.min() * f) - pad, 0)
        x1 = min(int(xs.max() * f) + pad, gray_net.shape[1]); y1 = min(int(ys.max() * f) + pad, gray_net.shape[0])
        w = int(np.ceil((x1 - x0) / 32) * 32); h = int(np.ceil((y1 - y0) / 32) * 32)
        A = np.zeros((h, w), np.float32)
        g = gray_net[y0:y1, x0:x1].astype(np.float32)
        A[:y1 - y0, :x1 - x0] = np.clip(np.log((bg_net[y0:y1, x0:x1] + 1) / (g + 1)), 0, 3)
        t = self.torch
        with t.no_grad():
            x = t.from_numpy(A[None, None] / 3.0).to(self.dev)
            outs = [t.sigmoid(n(x))[0].cpu().numpy() for n in self.nets]
        # the network knows nothing beyond the edge of its window, and what it reports right
        # along that edge is an artefact (a line of "body" along the border): ignore a strip there
        b = max(int(self.meta['Rw']), 4)
        edge = np.ones((h, w), bool)
        edge[b:y1 - y0 - b, b:x1 - x0 - b] = False
        if x0 == 0: edge[b:y1 - y0 - b, :b] = False            # ... unless it is the image's own edge
        if y0 == 0: edge[:b, b:x1 - x0 - b] = False
        for o in outs:
            o[:3, edge] = 0.0
        mid = np.mean([o[0] for o in outs], axis=0)
        # the body is one piece that includes the outline: stretches of "body" that do not touch
        # the outline (dirt, scratches, a piece of the dish wall) are not the worm. A stretch that
        # starts at the outline and runs on beyond it stays - a faint end the outline misses.
        near = cv2.resize(cv2.dilate(mask_q.astype(np.uint8), cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * self.reach + 1,) * 2)), (gray_net.shape[1], gray_net.shape[0]),
            interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1] > 0
        lab, nl = ndi.label(mid > 0.5)
        if nl:
            touch = np.unique(lab[:y1 - y0, :x1 - x0][near])
            body = np.isin(lab, touch[touch > 0])
            mid = np.where((lab > 0) & ~body, 0.0, mid).astype(np.float32)
            ok = np.zeros((h, w), np.uint8)
            ok[:y1 - y0, :x1 - x0] = near
            ok |= body.astype(np.uint8)
            r = int(2 * self.meta['Rw']) | 1
            ok = cv2.dilate(ok, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))) > 0
            for o in outs:                              # tips only on or beside the body
                o[1:3] *= ok
        tipmap = np.max([np.maximum(o[1], o[2]) for o in outs], axis=0)
        last = outs[-1]
        sure = np.maximum(last[1], last[2]) >= 0.25      # the last network has an opinion here
        avg = np.mean(outs, axis=0)
        out = np.where(sure[None], last, avg)
        # tip candidates: local maxima of the pooled head/tail maps
        k = int(self.meta['Rw']) | 1
        peak = (tipmap == ndi.maximum_filter(tipmap, size=k)) & (tipmap > self.min_conf)
        py, px = np.nonzero(peak)
        tips = (np.c_[(px + x0) / f, (py + y0) / f, tipmap[py, px], out[1][py, px], out[2][py, px]]
                if len(px) else np.zeros((0, 5)))
        tips = tips[np.argsort(-tips[:, 2])][:4]
        # midline map and thinned midline points at tracker resolution
        mq = np.zeros(mask_q.shape, np.float32)
        small = cv2.resize(mid, (int(round(w / f)), int(round(h / f))), interpolation=cv2.INTER_AREA)
        qx, qy = int(round(x0 / f)), int(round(y0 / f))
        hh = min(small.shape[0], mq.shape[0] - qy); ww = min(small.shape[1], mq.shape[1] - qx)
        mq[qy:qy + hh, qx:qx + ww] = small[:hh, :ww]
        # thinned at the network's own, finer resolution: in a coil the turns of the body lie
        # side by side and would run together at the tracker's resolution
        from skimage.morphology import skeletonize
        sk = skeletonize(mid > 0.5)
        sy, sx = np.nonzero(sk)
        sx, sy = ((sx + x0) / f)[::2], ((sy + y0) / f)[::2]
        return dict(mid=mq, pts=np.c_[sx, sy].astype(float), tips=tips)



def path_len(P):
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def trace_midline(mid, head, tail, R, step=1.0, beam=40, Lexp=None):
    """Follow the network's body trace from the head tip to the tail tip.

    A coiled worm crosses itself, so the trace is not a simple line that could be thinned and
    read off: at a crossing there are three ways on. The body does not turn sharply, so the
    tracer keeps its direction: it looks a little ahead along a fan of directions and takes the
    one with the most "body" on it, preferring straight on and ground it has not covered yet.
    Where two ways on are about equally good it follows both; of the routes that arrive at the
    tail tip, the one that accounts for most of the trace wins.
    With tail=None the trace is followed from `head` until the body runs out: in a tight
    spiral the inner end often shows no tip the network is sure of, but the trace still ends
    there.
    Returns (path N x 2 in x/y of the map, share of the trace it accounts for) or (None, 0)."""
    ys, xs = np.nonzero(mid > 0.2)
    if len(xs) < 10:
        return None, 0.0
    pad = int(3 * R) + 4
    ox, oy = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
    M = np.ascontiguousarray(mid[oy:ys.max() + pad + 1, ox:xs.max() + pad + 1], np.float32)
    H, W = M.shape
    off = np.array([ox, oy], float)
    head = np.asarray(head, float) - off
    open_end = tail is None
    tail = head if open_end else np.asarray(tail, float) - off
    look = max(3.0, 1.2 * R)
    rs = np.arange(1.0, look + 0.5, 1.0)
    fan = np.deg2rad(np.arange(-70, 71, 10.0))
    turn = 0.25 * (fan / fan.max()) ** 2
    lag = int(round(2.5 * R / step))
    rad = max(1, int(round(0.5 * R)))
    near_tail = max(1.5, 0.6 * R)
    far_r = np.arange(look, 3.5 * R + 1.0, 1.0)

    def val(img, p):
        x = np.clip(p[..., 0], 0, W - 1.001); y = np.clip(p[..., 1], 0, H - 1.001)
        x0 = x.astype(int); y0 = y.astype(int); fx = x - x0; fy = y - y0
        return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
                + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)

    ang = np.deg2rad(np.arange(0, 360, 10.0))
    rays = head + rs[None, :, None] * np.stack([np.cos(ang), np.sin(ang)], -1)[:, None, :]
    th0 = ang[int(np.argmax(val(M, rays).mean(1)))]
    # a route: [position, direction, path, map of covered ground, sum of scores, forks left]
    live = [[head.copy(), th0, [head.copy()], np.zeros((H, W), np.float32), 0.0, 8]]
    done = []
    for it in range(int(12 * (H + W) / step)):
        if not live:
            break
        nxt = []
        for p, th, path, seen, sc, forks in live:
            a = th + fan
            u = np.stack([np.cos(a), np.sin(a)], -1)
            rays = p + rs[None, :, None] * u[:, None, :]
            body = val(M, rays).mean(1)
            score = (val(M, rays) * (1 - 0.8 * val(seen, rays))).mean(1) - turn
            k = int(np.argmax(score))
            if open_end and body[k] >= 0.25:
                # with no tip to aim at, the body ends where there is no new body ahead: at the
                # inner end of a spiral the only body left is the turn already followed
                # (where the body crosses itself, the ground just ahead has been covered too, but
                # new body follows right behind the crossing)
                fresh = (val(M, rays[k]) * (1 - val(seen, rays[k]))).mean()
                if fresh < 0.25:
                    far = p + far_r[:, None] * u[k][None, :]
                    if (val(M, far) * (1 - val(seen, far))).max() < 0.5:
                        body = body.copy(); body[k] = 0.0
            if body[k] < 0.25:
                if open_end and len(path) * step > 3 * R:
                    done.append([p, th, path, seen, sc, forks])   # the end of the body
                continue                                    # ran out of body: not the route
            ways = [k]
            if forks > 0:                                   # a second way on, clearly apart
                loc = [j for j in range(len(fan)) if abs(j - k) >= 3 and body[j] >= 0.45
                       and score[j] >= score[k] - 0.2
                       and score[j] >= score[max(j - 1, 0)] and score[j] >= score[min(j + 1, len(fan) - 1)]]
                if loc:
                    ways.append(max(loc, key=lambda j: score[j]))
            for n, j in enumerate(ways):
                q = p + step * u[j]
                pth = path + [q] if n == 0 else list(path) + [q]
                sn = seen if (n == 0 and len(ways) == 1) else seen.copy()
                if len(pth) > lag:
                    c = pth[-lag]
                    cv2.circle(sn, (int(round(c[0])), int(round(c[1]))), rad, 1.0, -1)
                r = [q, a[j], pth, sn, sc + float(score[j]), forks - (len(ways) > 1)]
                if not open_end and len(pth) * step > 3 * R and np.hypot(*(q - tail)) < near_tail:
                    done.append(r)
                else:
                    nxt.append(r)
        if len(nxt) > beam:
            nxt.sort(key=lambda r: -r[4] / len(r[2]))
            nxt = nxt[:beam]
        live = nxt
    if not done:
        return None, 0.0
    by, bx = np.nonzero(M > 0.5)
    cand = []
    for r in done:
        P = np.array(r[2] if open_end else r[2] + [tail])
        Q = P[::2]
        d2 = ((bx[:, None] - Q[None, :, 0]) ** 2 + (by[:, None] - Q[None, :, 1]) ** 2).min(1)
        cand.append((float((d2 <= R * R).mean()) if len(bx) else 0.0, len(P), P))
    top = max(c[0] for c in cand)
    # of the routes that account for the trace about equally well, the shortest: a longer one
    # has gone round some turn twice
    good = [c for c in cand if c[0] >= top - 0.02]
    if Lexp:
        bcov, _, best = min(good, key=lambda c: abs(path_len(c[2]) - Lexp))
    else:
        bcov, _, best = min(good, key=lambda c: c[1])
    return best + off, bcov
