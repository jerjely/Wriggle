"""Score one or more trained networks on the held-out hand-labelled frames of a pack.

    python -m wormnet.evaluate gili01_wormtrack_pack_s2.npz wormnet_a_epoch17.pt wormnet_b_final.pt

For each network: how often the head and the tail are found within one body width of
where you drew them, and how much of the drawn body the network's midline follows.
"""
import sys, torch
from . import data as D
from .model import WormNet
from .train import evaluate

if __name__ == '__main__':
    pk = D.Pack(sys.argv[1])
    hold = [(x, t, P, pk.Rw) for x, t, P in pk.holdout()]
    if not hold:
        sys.exit('this pack has no held-out labelled frames (label frames in Wriggle, then run wormnet.prepare)')
    dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'{len(hold)} held-out frames')
    for fn in sys.argv[2:]:
        ck = torch.load(fn, map_location=dev, weights_only=True)
        net = WormNet(int(ck['meta']['base'])).to(dev); net.load_state_dict(ck['state']); net.eval()
        hh, tt, mm = evaluate(net, hold, dev)
        print(f'{fn}: head found {100 * hh:.0f}%  tail {100 * tt:.0f}%  midline {100 * mm:.0f}%')
