"""Track without the window (for Colab, a remote machine, or several CPU cores at once).

    python -m wormtrack.cli gili01_wormtrack.npz gili01.avi
    python -m wormtrack.cli gili01_wormtrack.npz gili01.avi --jobs 4

Re-tracks from --start (default 0; that frame must already have a fit) to --stop (default: end)
and writes the project back. Open the result in Wriggle as usual. Networks: every
wormnet*.pt in the current folder, or --networks.

--jobs N uses N cores. The video is cut into short pieces that are handed out as cores
become free. Each piece starts from the fit the project already has at its first frame, so
this needs a project that is tracked throughout (for a new video, track it once without
--jobs first). Where two pieces meet, the labels are compared over an overlap and a piece
is relabelled if it comes out the other way round; joins that do not match are reported.
Finished pieces are kept in <project>.partial.pkl: if the run is stopped, starting the same
command again continues with the pieces that are still missing.
"""
import argparse, glob, time
import numpy as np
from .tracker import Tracker

OVERLAP = 60


def checked_identity(CL, extra):
    """Frames the user checked by hand (validation clicks, drawn bodies) and whether the
    track has head and tail the right way round there."""
    fr, ok = [], []
    d = lambda a, b: float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))

    def add(f, h, t):
        X = CL[int(f)].astype(float)
        if np.isfinite(X).all() and np.isfinite(h).all() and np.isfinite(t).all():
            fr.append(int(f))
            ok.append(d(X[0], h) + d(X[-1], t) <= d(X[0], t) + d(X[-1], h))
    if extra is not None and 'val_frames' in extra:
        H = np.asarray(extra['val_head'], float).reshape(-1, 2)
        T = np.asarray(extra['val_tail'], float).reshape(-1, 2)
        for f, h, t in zip(np.asarray(extra['val_frames'], int), H, T):
            add(f, h, t)
    if extra is not None and 'lab_frames' in extra:
        for f, p in zip(np.asarray(extra['lab_frames'], int), extra['lab_pts']):
            p = np.asarray(p, float)
            p = p[np.isfinite(p[:, 0])] if p.ndim == 2 else p
            if len(p) >= 2:
                add(f, p[0], p[-1])
    return np.array(fr, int), np.array(ok, bool)


def apply_checked(tr, extra, a, b):
    """Head and tail as the user marked them win over what the tracker decided: one swap
    during re-tracking must not turn the rest of the video round."""
    fr, ok = checked_identity(tr.CL, extra)
    sel = (fr >= a) & (fr < b)
    fr, ok = fr[sel], ok[sel]
    if len(fr) < 2 or ok.all():
        if len(fr) >= 2:
            print(f'head/tail agree with all {len(fr)} hand-checked frames')
        return
    ranges = tr.fix_identity(fr, ok)
    print(f'head/tail set from your {len(fr)} hand-checked frames: exchanged in '
          + ', '.join(f'{x}-{y}' for x, y in ranges), flush=True)


def _load(project, video, nets, threads=None):
    tr, extra = Tracker.load(project, video)
    if nets:
        tr.load_network(nets if len(nets) > 1 else nets[0])
        if threads and tr.nh.dev == 'cpu':
            tr.nh.torch.set_num_threads(threads)
    return tr, extra


def use_checked(tr, extra):
    """Before tracking: what the bodies drawn by hand say about this worm. The line is laid
    along them where tracking reaches their frames (Tracker.set_anchors, done on loading), and
    if the body is clearly thicker in one part than elsewhere its width is measured on them."""
    note = tr.apply_size(list(tr.anchors.items())) if tr.anchors else ''
    if note:
        print(note, flush=True)
    had = tr.rprof is not None
    used = tr.learn_profile(extra)
    if tr.anchors:
        print(f'{len(tr.anchors)} bodies drawn by hand: the line starts afresh from each of them', flush=True)
    if tr.anchors_skipped:
        print('drawn bodies NOT used, far shorter than the others (drawn only in part? check them): frames '
              + ', '.join(str(f) for f in tr.anchors_skipped), flush=True)
    if used:
        r = tr.rprof
        print(f'uneven body (thickest part {r.max() / tr.R:.1f} x the usual half-width): '
              + ('its measured width is used' if not had else 'its width was measured again'), flush=True)
    return (tr.R, tr.L0, tr.wmax0, tr.rprof)


def _chunk(args):
    project, video, nets, a, b, k, size = args
    try:                                   # one thread per worker: the workers are the parallelism.
        import cv2                         # Otherwise every worker starts a thread per core and
        cv2.setNumThreads(1)               # they get in each other's way.
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    tr, _ = _load(project, video, nets, threads=1)
    R, L0, wmax0, rprof = size              # as measured once in the main process (use_checked)
    if (R, L0) != (tr.R, tr.L0):
        tr.R, tr.L0, tr.wmax0 = R, L0, wmax0
        tr.model = tr.pat = None
        tr._ensure_model()
        if tr.nh is not None:
            tr.model.set_net(None)
    tr.rprof = rprof
    tr.model.set_profile(rprof)
    if tr.pat is not None:
        tr.pat.reset()                     # each stretch learns the food pattern afresh
    t0 = time.time()

    def progress(i, fps, *_):
        pass

    tr.track(a, b, progress=progress, every=1)
    s = slice(a, b)
    return dict(a=a, b=b, CL=tr.CL[s].copy(), Q=tr.Q[s].copy(), PM=tr.PM[s].copy(),
                ES=tr.ES[s].copy(), NC=tr.NC[s].copy(), AC=tr.AC[s].copy(), MC=tr.MC[s].copy(), events=list(tr.events),
                secs=time.time() - t0)


def _flip(r):
    r['CL'] = r['CL'][:, ::-1].copy()
    r['PM'] = -r['PM']
    r['ES'] = r['ES'][:, [2, 3, 0, 1]].copy()
    r['NC'] = r['NC'][:, ::-1].copy()


def track_parallel(project, video, nets, start, stop, jobs, out, piece=900):
    """Cut the range into short pieces, hand them out as cores become free, and keep the
    finished pieces in <out>.partial.npz so that an interrupted run continues where it stopped."""
    import multiprocessing as mp, os, pickle
    tr, extra = Tracker.load(project, video)
    if not np.isfinite(tr.CL[start:stop, 0, 0]).all():
        raise SystemExit('--jobs needs a project that is already tracked over the whole range '
                         '(track once without --jobs first)')
    npieces = max(jobs, int(np.ceil((stop - start) / piece)))
    edges = np.linspace(start, stop, npieces + 1).astype(int)
    size = use_checked(tr, extra)
    tasks = [(project, video, nets, int(a), int(min(b + OVERLAP, stop)), k, size)
             for k, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    part = out + '.partial.pkl'
    import hashlib
    md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
    # pieces of an interrupted run are only used again for exactly the same project and networks
    # (a changed threshold, new labels or a newly trained network make them worthless)
    key = (os.path.basename(video), tuple(os.path.basename(n) for n in nets), start, stop, npieces,
           md5(project), tuple(md5(n) for n in nets))
    done = {}
    if os.path.exists(part):
        try:
            saved = pickle.load(open(part, 'rb'))
            if saved.get('key') == key:
                done = saved['done']
        except Exception:
            done = {}
    todo = [t for t in tasks if t[5] not in done]
    print(f'{npieces} pieces of about {int(np.diff(edges).mean())} frames on {jobs} cores'
          + (f'; {len(done)} already finished in an earlier run' if done else ''), flush=True)
    t0 = time.time()
    secs = []
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[v] = '1'                # inherited by the workers started below
    if todo:
        with mp.get_context('spawn').Pool(jobs) as pool:
            for r in pool.imap_unordered(_chunk, todo):
                k = [t[5] for t in tasks if t[3] == r['a']][0]
                done[k] = r
                pickle.dump(dict(key=key, done=done), open(part + '.tmp', 'wb'))
                os.replace(part + '.tmp', part)
                secs.append(r['secs'])       # time left: open pieces x time per piece / workers,
                open_ = npieces - len(done)  # less what the running ones have already done
                run_ = min(jobs, open_)
                left = max(0.0, np.mean(secs) * open_ / max(run_, 1) - 0.5 * np.mean(secs) * (run_ > 0)) / 60
                print(f'piece {k + 1}/{npieces} finished ({len(done)}/{npieces} done, '
                      f'about {left:.0f} min left)', flush=True)
    res = [done[k] for k in range(npieces)]
    width = 2 * (tr.R or 9.0) * 4
    bad = []
    for k in range(1, len(res)):               # make each piece agree with the one before it
        prev, cur = res[k - 1], res[k]
        lo, hi = cur['a'] + 1, min(prev['b'], cur['b'])
        if hi <= lo:
            continue
        A = prev['CL'][lo - prev['a']:hi - prev['a']].astype(float)
        B = cur['CL'][lo - cur['a']:hi - cur['a']].astype(float)
        direct = np.linalg.norm(A - B, axis=2).mean(1)
        swapped = np.linalg.norm(A - B[:, ::-1], axis=2).mean(1)
        if np.median(swapped) < np.median(direct):
            _flip(cur)
            print(f'join at frame {cur["a"]}: later piece relabelled (head/tail were the other way round)')
            direct = swapped
        if np.median(direct) >= width:
            bad.append((cur['a'], float(np.median(direct))))
    for k, r in enumerate(res):                # earlier piece wins inside an overlap
        a = r['a'] if k == 0 else res[k - 1]['b']
        if a >= r['b']:
            continue
        s, d = slice(a - r['a'], None), slice(a, r['b'])
        tr.CL[d], tr.Q[d], tr.PM[d], tr.ES[d], tr.NC[d] = r['CL'][s], r['Q'][s], r['PM'][s], r['ES'][s], r['NC'][s]
        if 'AC' in r:
            tr.AC[d] = r['AC'][s]
        if 'MC' in r:
            tr.MC[d] = r['MC'][s]
        tr.events += r['events']
    tr.events = sorted(set(tr.events))
    tr.refine_frame(start)                   # the first frame was fitted without the network
    apply_checked(tr, extra, start, stop)
    tr.smooth(start, stop)                   # also across the joins
    tr.save(out, extra)
    os.remove(part)
    if bad:
        print('pieces do NOT match at these frames (check them by eye): '
              + ', '.join(f'{f} ({d:.0f} px)' for f, d in bad))
    else:
        print(f'all {npieces - 1} joins between pieces match')
    return tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('project'); ap.add_argument('video')
    ap.add_argument('--networks', nargs='*', default=None,
                    help='wormnet .pt files (default: every wormnet*.pt in the current folder)')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--stop', type=int, default=None)
    ap.add_argument('--jobs', type=int, default=1, help='number of cores to use')
    ap.add_argument('--piece', type=int, default=900, help='frames per piece with --jobs')
    ap.add_argument('--out', default=None, help='output project (default: overwrite the input)')
    ap.add_argument('--save-every', type=int, default=1500)
    ap.add_argument('--resume', action='store_true',
                    help='one-core mode: continue after the last tracked frame of the project')
    a = ap.parse_args()
    nets = a.networks if a.networks is not None else sorted(f for f in glob.glob('wormnet*.pt')
                                                              if not f.endswith(('_last.pt', '_previous.pt')))
    out = a.out or a.project
    t0 = time.time()
    if a.jobs > 1:
        tr0, _ = Tracker.load(a.project, a.video)
        have0 = np.isfinite(tr0.CL[:, 0, 0])
        if have0[a.start:].any() and not have0[a.start]:       # tracked on from where the head was set
            a.start = a.start + int(np.argmax(have0[a.start:]))
            print(f'the track starts at frame {a.start}', flush=True)
        if not np.isfinite(tr0.CL[a.start:, 0, 0]).all():
            print('the project is not tracked throughout yet: tracking it on one core first '
                  '(several cores need an existing track to start each piece from)', flush=True)
            a.jobs = 1
    if a.jobs > 1:
        stop = min(a.stop + 1 if a.stop is not None else tr0.nfr, tr0.nfr)
        print('networks:', ', '.join(nets) if nets else 'none (outline only)', flush=True)
        tr = track_parallel(a.project, a.video, nets, a.start, stop, a.jobs, out, a.piece)
    else:
        import os
        src = a.project
        if os.path.exists(out) and out != a.project:        # continue an interrupted run
            try:
                n_out = int(np.isfinite(np.load(out, allow_pickle=True)['CL'][:, 0, 0]).sum())
                n_in = int(np.isfinite(np.load(a.project, allow_pickle=True)['CL'][:, 0, 0]).sum())
                if n_out > n_in:
                    src = out
            except Exception:
                pass
        try:
            import cv2
            cv2.setNumThreads(1)                             # one worker: one thread is fastest
        except Exception:
            pass
        tr, extra = _load(src, a.video, nets, threads=1)
        if nets:
            tr.nh.torch.set_num_threads(1)
        print(f'networks: {", ".join(tr.nh.path)} on {tr.nh.dev}' if nets
              else 'no network: tracking from the outline only', flush=True)
        stop = min(a.stop + 1 if a.stop is not None else tr.nfr, tr.nfr)
        have = np.isfinite(tr.CL[:, 0, 0])
        if not have[a.start:stop].any():
            raise SystemExit('this project has no fit to start from: open the video in Wriggle, press '
                             '"Draw the body here" on a frame, save, and run this again')
        first = a.start + int(np.argmax(have[a.start:stop]))
        if src == out or a.resume:                           # carry on after the last tracked frame
            run = np.flatnonzero(~have[first:stop])
            first = first + (int(run[0]) - 1 if len(run) else stop - first - 1)
        a.start = first
        if first >= stop - 1:
            print('already tracked to the end')
        else:
            print(f'tracking frames {first}-{stop - 1} one after the other', flush=True)
        use_checked(tr, extra)
        state = dict(last=a.start)

        def progress(i, fps, *_):
            if i % 300 == 0:
                print(f'frame {i}/{stop}  {fps:.1f} frames/s  about '
                      f'{(stop - i) / max(fps, 1e-3) / 60:.0f} min left', flush=True)
            if i - state['last'] >= a.save_every:
                tr.save(out + '.tmp.npz', extra)
                os.replace(out + '.tmp.npz', out)
                state['last'] = i

        tr.track(a.start, stop, progress=progress, every=1)
        tr.save(out + '.tmp.npz', extra)
        os.replace(out + '.tmp.npz', out)
    n = stop - a.start
    print(f'done: {n} frames in {(time.time() - t0) / 60:.1f} min '
          f'({n / (time.time() - t0):.1f} frames/s overall). Saved {out}')
    if nets:
        seen = lambda j: 100 * np.mean(tr.NC[a.start + 1:stop, j] >= 0.5)
        print(f'network found the head tip in {seen(0):.0f}% of frames, the tail tip in {seen(1):.0f}%')
    if tr.events:
        print('automatic head/tail corrections at frames:', tr.events)


if __name__ == '__main__':
    main()
