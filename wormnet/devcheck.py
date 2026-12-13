"""Is the graphics processor safe to use for WormNet?

PyTorch's Apple-silicon backend (MPS) has given wrong numbers without any error for some
operations and layer sizes (seen with Conv3d in PyTorch 2.15). WormNet uses only 2D layers, but
rather than trust that, Wriggle compares the GPU with the CPU before using it:

    pick_device(net)  ->  'cuda' / 'mps' / 'cpu'

runs the network once on both, layer by layer, and (for training) compares the weight
gradients too. Any difference above 1e-3 and the CPU is used instead. The answer is
remembered for the session.

Run the full test by hand (each layer, the gradients, and a short training on both devices):

    python -m wormnet.devcheck                 (from the Wriggle folder)
    Wriggle --devcheck                         (the installed app: see the README)
"""
import os
import sys
import time

TOL = 1e-3


def safe_env():
    """Settings that must be made before PyTorch is imported.
    - PYTORCH_ENABLE_MPS_FALLBACK: an operation MPS lacks runs on the CPU instead of failing.
    - KMP_DUPLICATE_LIB_OK (macOS only): PyTorch from pip brings its own OpenMP library; if
      another one (e.g. conda's, used by numpy/scipy) is already loaded, the program would stop
      with "OMP: Error #15". This lets both live. Only set if the user has not set it."""
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    if sys.platform == 'darwin':
        os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')


safe_env()


# ---- WormNet, one operation at a time ------------------------------------------------------
def stepwise(net, x):
    """The same computation as WormNet.forward, returning every intermediate result with a
    name, so two devices can be compared operation by operation."""
    import torch
    import torch.nn.functional as F
    out = []
    feats = []
    for k, d in enumerate(net.down):
        if k:
            x = F.max_pool2d(x, 2)
            out.append((f'down{k}.maxpool', x))
        for j, layer in enumerate(d):
            x = layer(x)
            out.append((f'down{k}.{j}.{type(layer).__name__}', x))
        feats.append(x)
    for k in reversed(range(len(net.up))):
        x = F.interpolate(x, size=feats[k].shape[-2:], mode='bilinear', align_corners=False)
        out.append((f'up{k}.interpolate', x))
        x = torch.cat([feats[k], x], 1)
        out.append((f'up{k}.cat', x))
        for j, layer in enumerate(net.up[k]):
            x = layer(x)
            out.append((f'up{k}.{j}.{type(layer).__name__}', x))
    x = net.head(x)
    out.append(('head.Conv2d', x))
    return out


def rel(a, b):
    """Relative difference ||a - b|| / ||a|| (a = CPU result)."""
    import torch
    a = a.detach().float().cpu()
    b = b.detach().float().cpu()
    if not torch.isfinite(b).all():
        return float('inf')
    return float((a - b).norm() / a.norm().clamp_min(1e-12))


def _input(n=2, size=128, seed=0):
    """Something like an absorbance image: smooth blobs and lines, values about 0-1."""
    import torch
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, size // 8, size // 8, generator=g)
    x = torch.nn.functional.interpolate(x, size=(size, size), mode='bilinear', align_corners=False)
    return (x + 0.05 * torch.rand(n, 1, size, size, generator=g)).clamp(0, 1)


def _target(x):
    """A target with the shape of WormNet's: midline, head, tail, body coordinate."""
    import torch
    t = torch.zeros(x.shape[0], 4, *x.shape[-2:])
    t[:, 0] = (x[:, 0] > 0.6).float()
    t[:, 1] = (x[:, 0] > 0.85).float()
    t[:, 2] = ((x[:, 0] > 0.3) & (x[:, 0] < 0.33)).float()
    t[:, 3] = x[:, 0]
    return t


def compare_forward(net, dev, x):
    """[(name, relative difference)] for every operation, CPU vs dev (net in eval mode)."""
    import copy
    import torch
    a = copy.deepcopy(net).cpu().eval()
    b = copy.deepcopy(net).to(dev).eval()
    with torch.no_grad():
        ra = stepwise(a, x)
        rb = stepwise(b, x.to(dev))
    return [(n, rel(u, v)) for (n, u), (_, v) in zip(ra, rb)]


def compare_grads(net, dev, x):
    """[(parameter name, relative difference of its gradient)], CPU vs dev, one backward pass
    of the training loss (net in eval mode, so both see exactly the same computation)."""
    import copy
    from .model import loss_fn
    a = copy.deepcopy(net).cpu().eval()
    b = copy.deepcopy(net).to(dev).eval()
    t = _target(x)
    for m, xx, tt in ((a, x, t), (b, x.to(dev), t.to(dev))):
        m.zero_grad()
        loss_fn(m(xx), tt)[0].backward()
    pa = dict(a.named_parameters())
    return [(n, rel(pa[n].grad, p.grad)) for n, p in b.named_parameters()]


# ---- choosing the device -------------------------------------------------------------------
_checked = {}


def gpu_device():
    """'cuda' or 'mps' if PyTorch has one here, else None."""
    import torch
    if torch.cuda.is_available():
        return 'cuda'
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return 'mps'
    return None


def check(dev, net=None, grads=False, base=24):
    """(ok, worst relative difference, where) comparing dev with the CPU. net: the network to
    check (its own weights), or None for a fresh WormNet."""
    import torch
    from .model import WormNet
    if net is None:
        torch.manual_seed(0)
        net = WormNet(base)
    x = _input(2, 96)
    try:
        res = compare_forward(net, dev, x)
        if grads:
            res += [('grad ' + n, d) for n, d in compare_grads(net, dev, x)]
    except Exception as e:                       # an operation the device cannot do
        return False, float('inf'), f'{type(e).__name__}: {e}'
    where, worst = max(res, key=lambda r: r[1])
    return worst <= TOL, worst, where


def pick_device(net=None, training=False, log=None):
    """The device to run WormNet on: the GPU if PyTorch has one and it gives the same results as
    the CPU (forward pass; for training also the weight gradients), else the CPU.
    WRIGGLE_DEVICE=cpu (or mps / cuda) in the environment overrides the choice."""
    force = os.environ.get('WRIGGLE_DEVICE', '').strip().lower()
    if force in ('cpu', 'mps', 'cuda'):
        return force
    dev = gpu_device()
    if dev is None:
        return 'cpu'
    key = (dev, training, None if net is None else id(net))
    if key not in _checked:
        t0 = time.time()
        ok, worst, where = check(dev, net, grads=training)
        _checked[key] = ok
        msg = (f'{dev.upper()} checked against the CPU ({time.time() - t0:.1f} s): '
               + (f'same results (largest difference {worst:.1e})' if ok else
                  f'DIFFERENT results at {where} (relative difference {worst:.2g}) - using the CPU instead'))
        if log:
            log(msg)
        elif not ok:
            print(msg, file=sys.stderr, flush=True)
    return dev if _checked[key] else 'cpu'


# ---- the full test, by hand ----------------------------------------------------------------
def _train(dev, steps=60, seed=0, base=24):
    import torch
    from .model import WormNet, loss_fn
    torch.manual_seed(seed)
    net = WormNet(base).to(dev).train()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    losses = []
    for s in range(steps):
        x = _input(4, 64, seed=1000 + s)
        t = _target(x)
        loss = loss_fn(net(x.to(dev)), t.to(dev))[0]
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    x = _input(8, 64, seed=99999)                # a fresh test batch, eval mode
    net.eval()
    with torch.no_grad():
        test = float(loss_fn(net(x.to(dev)), _target(x).to(dev))[0])
    return losses, test


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Compare WormNet on the GPU (MPS/CUDA) with the CPU.')
    ap.add_argument('--device', default=None, help='device to test (default: the GPU PyTorch finds)')
    ap.add_argument('--steps', type=int, default=60, help='training steps for the learning test')
    ap.add_argument('--network', default=None, help='a wormnet .pt file to test with its own weights')
    a = ap.parse_args(argv)
    import platform
    import torch
    from .model import WormNet
    print(f'Python {platform.python_version()}, PyTorch {torch.__version__}, {platform.platform()}')
    print(f'MPS available: {torch.backends.mps.is_available()}, CUDA available: {torch.cuda.is_available()}')
    dev = a.device or gpu_device()
    if dev is None:
        print('No GPU that PyTorch can use here: Wriggle uses the CPU, nothing to compare.')
        return 0
    print(f'Comparing {dev} with cpu (tolerance {TOL:g}).\n')
    torch.manual_seed(0)
    net = WormNet(24)
    if a.network:
        ck = torch.load(a.network, map_location='cpu', weights_only=True)
        net = WormNet(int(ck['meta']['base']))
        net.load_state_dict(ck['state'])
        print(f'weights: {a.network}')
    else:
        print('weights: fresh (random)')
    net.eval()
    layers = sorted({type(m).__name__ for m in net.modules() if not list(m.children())})
    print('layer types in WormNet:', ', '.join(layers), '+ max_pool2d, bilinear interpolate, cat, sigmoid (functional)\n')
    bad = 0
    x = _input(2, 128)
    print('a) forward pass, eval mode, input 2x1x128x128')
    for n, d in compare_forward(net, dev, x):
        flag = 'WRONG' if not d <= TOL else 'ok'
        bad += flag == 'WRONG'
        print(f'   {n:32s} {d:10.2e}  {flag}')
    print('\nb) weight gradients, one backward pass of the training loss (eval mode)')
    for n, d in compare_grads(net, dev, x):
        flag = 'WRONG' if not d <= TOL else 'ok'
        bad += flag == 'WRONG'
        print(f'   {n:32s} {d:10.2e}  {flag}')
    print(f'\nc) training a fresh WormNet for {a.steps} steps on a small synthetic task (train mode)')
    res = {}
    for d in ('cpu', dev):
        t0 = time.time()
        losses, test = _train(d, a.steps)
        res[d] = (losses, test)
        print(f'   {d:5s} loss {losses[0]:.4f} -> {losses[-1]:.4f} (mean of last 10: {sum(losses[-10:]) / 10:.4f}), '
              f'test batch {test:.4f}   [{time.time() - t0:.0f} s]')
    lc, ld = res['cpu'][1], res[dev][1]
    learn_ok = ld <= 1.5 * lc + 0.01 and res[dev][0][-1] < 0.8 * res[dev][0][0]
    print(f'   -> {dev} ' + ('learns like the CPU' if learn_ok else 'does NOT learn like the CPU'))
    bad += not learn_ok
    print('\nRESULT: ' + (f'{dev} matches the CPU: Wriggle will use it.' if not bad else
                          f'{bad} problem(s) on {dev}: Wriggle will use the CPU on this computer.'))
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
