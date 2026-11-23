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
        mid = np.mean([o[0] for o in outs], axis=0)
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
        from skimage.morphology import skeletonize
        sk = skeletonize(mq > 0.5)
        sy, sx = np.nonzero(sk)
        return dict(mid=mq, pts=np.c_[sx, sy].astype(float), tips=tips)
