# PyInstaller build file — used identically on Windows, macOS and Linux.
#   pyinstaller --noconfirm Wriggle.spec
# Output: dist/Wriggle/ (Windows/Linux) or dist/Wriggle.app (macOS)
import os
import re
import sys

from PyInstaller.utils.hooks import collect_submodules, copy_metadata

APP = "Wriggle"
ROOT = os.path.abspath(SPECPATH)
VERSION = re.search(r'__version__\s*=\s*"([^"]+)"',
                    open(os.path.join(ROOT, "wormtrack", "_version.py")).read()).group(1)
NUM_VERSION = re.match(r"\d+(\.\d+){0,2}", VERSION).group(0) if re.match(r"\d", VERSION) else "0.0.0"

hidden = ["wormtrack.selftest", "wormtrack.demo", "wormtrack.export", "wormtrack.cli", "wormnet.model", "wormnet.data", "wormnet.train", "wormnet.devcheck", "wormtrack.batch", "wormtrack.updater", "certifi",
          "skimage.morphology", "skimage.measure", "scipy.ndimage", "scipy.optimize", "scipy.interpolate",
          "scipy.stats", "scipy.special"]
hidden += collect_submodules("pyqtgraph", filter=lambda n: "examples" not in n and "jupyter" not in n
                             and "opengl" not in n and ".tests" not in n)

datas = [(os.path.join(ROOT, "wormtrack", "resources"), os.path.join("wormtrack", "resources"))]
for pkg in ("numpy", "scipy", "scikit-image", "PySide6", "pyqtgraph", "torch"):
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass

# PyTorch (CPU; on Apple silicon it also uses the Mac's graphics processor) is bundled so that
# trained networks work in the installed app and "Train the network on this computer" can run.
# For an NVIDIA card the app is installed from source with the CUDA build of PyTorch.
excludes = ["tkinter", "matplotlib", "IPython", "jupyter", "notebook", "ipykernel", "pytest", "sphinx",
            "PyQt5", "PyQt6", "PySide2", "pandas", "tensorflow", "torchvision", "torchaudio",
            "tensorboard", "caffe2", "numba", "sklearn", "cupy", "dask"]

a = Analysis(
    [os.path.join(ROOT, "launcher.py")],
    pathex=[ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP,
    debug=False,
    strip=False,
    upx=False,
    console=False,            # windowed app; the self-test writes its result to a log file
    icon=os.path.join(ROOT, "wormtrack", "resources", "icon.ico" if sys.platform == "win32" else "icon.icns"),
    target_arch=None,         # native arch of the runner (arm64 on macos-15, x86_64 on macos-15-intel)
)

coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name=APP)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{APP}.app",
        icon=os.path.join(ROOT, "wormtrack", "resources", "icon.icns"),
        bundle_identifier="io.github.jerjely.wriggle",
        version=NUM_VERSION,
        info_plist={
            "CFBundleName": APP,
            "CFBundleDisplayName": APP,
            "CFBundleShortVersionString": NUM_VERSION,
            "CFBundleVersion": NUM_VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
            "NSHumanReadableCopyright": "© Gergely Szarka — MIT licence",
        },
    )
