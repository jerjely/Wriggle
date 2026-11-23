"""Step 1 (on the computer that has the video): build the training pack.

    python -m wormnet.prepare gili01_wormtrack.npz gili01.avi --scale 2

Writes <project>_pack.npz: worm textures, body shapes and real frames the tracker got
right. Training needs only this file, so it is what you upload to the GPU machine / Colab.
Several packs (several videos) can be given to wormnet.train together.
"""
import argparse, os
from . import data as D

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('project'); ap.add_argument('video', nargs='?')
    ap.add_argument('--scale', type=int, default=2, help='working resolution = full / scale')
    ap.add_argument('--n-real', type=int, default=600)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    crop = (1152 // a.scale) // 16 * 16
    src = D.Source(a.project, a.video, a.scale)
    D.make_pack(src, a.out or os.path.splitext(a.project)[0] + f'_pack_s{a.scale}.npz', crop,
                a.n_real)
