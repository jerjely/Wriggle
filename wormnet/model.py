import torch, torch.nn as nn, torch.nn.functional as F


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))


class WormNet(nn.Module):
    """Small U-Net: absorbance image -> midline, head tip, tail tip, body coordinate."""

    def __init__(self, base=24, depth=4):
        super().__init__()
        ch = [base * 2 ** k for k in range(depth + 1)]
        self.down = nn.ModuleList([block(1 if k == 0 else ch[k - 1], ch[k])
                                   for k in range(depth + 1)])
        self.up = nn.ModuleList([block(ch[k] + ch[k + 1], ch[k]) for k in range(depth)])
        self.head = nn.Conv2d(ch[0], 4, 1)

    def forward(self, x):
        feats = []
        for k, d in enumerate(self.down):
            x = d(x if k == 0 else F.max_pool2d(x, 2))
            feats.append(x)
        for k in reversed(range(len(self.up))):
            x = F.interpolate(x, size=feats[k].shape[-2:], mode='bilinear', align_corners=False)
            x = self.up[k](torch.cat([feats[k], x], 1))
        return self.head(x)          # logits for ch 0-2, raw coordinate for ch 3


def loss_fn(out, tgt):
    p = torch.sigmoid(out[:, :3])
    t = tgt[:, :3]
    w = 1 + 30 * t
    w[:, 1:] = 1 + 150 * t[:, 1:]            # head / tail blobs are tiny
    heat = (w * (p - t) ** 2).mean()
    m = (tgt[:, 0] > 0.5).float()
    coord = (m * (torch.sigmoid(out[:, 3]) - tgt[:, 3]).abs()).sum() / (m.sum() + 1)
    return heat + 0.05 * coord, heat.item(), coord.item()
