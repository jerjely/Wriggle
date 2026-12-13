"""Compare WormNet on the Apple GPU (MPS) or an NVIDIA card (CUDA) with the CPU.

    a) every layer of the forward pass (eval mode), b) every weight gradient of one backward
    pass (eval mode), c) a short training of a fresh network on both devices.
Any layer or gradient more than 1e-3 off is marked WRONG.

Run from the Wriggle folder, with the Python that runs Wriggle:
    .venv/bin/python tools/mps_check.py                       (installed with install.command)
    conda activate wormtrack; python tools/mps_check.py       (conda environment)
Options: --network path/to/wormnet.pt (test with trained weights), --steps 60.
The installed app runs the same test with:  /Applications/Wriggle.app/Contents/MacOS/Wriggle --devcheck
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wormnet                     # noqa: E402  (sets the MPS fallback / OpenMP guard before torch loads)
from wormnet.devcheck import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())
