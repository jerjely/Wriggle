"""Checking for a newer Wriggle on GitHub, and updating to it.

At start-up a background thread asks GitHub for the latest release (never blocking the start;
offline or any error: silent). The version label in the top-right corner shows when a newer one
exists. "Update now" downloads the installer for this computer (Windows .exe, macOS .pkg for this
processor) or, when running from the Python source, the source of the new version, then closes
Wriggle the normal way (so open work is saved) and installs it.

Settings, projects, networks and training packs live outside the program folder (next to the
videos and in the Wriggle folder in the home folder), so an update leaves them alone.

WRIGGLE_NO_UPDATE_CHECK=1 in the environment turns the check off.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import traceback
import urllib.request
import zipfile

from PySide6 import QtCore, QtWidgets

REPO = 'jerjely/Wriggle'
API_LATEST = f'https://api.github.com/repos/{REPO}/releases/latest'
RELEASES = f'https://github.com/{REPO}/releases'
SOURCE_ZIP = 'https://codeload.github.com/' + REPO + '/zip/refs/tags/{tag}'
ENV_OFF = 'WRIGGLE_NO_UPDATE_CHECK'
SETTINGS = os.path.join(os.path.expanduser('~'), 'Wriggle', 'settings.json')
UA = 'Wriggle-update-check'


# ---- versions and settings -------------------------------------------------------------------
def parse_version(v):
    """'v1.10.0' -> (1, 10, 0); anything after the numbers (e.g. '-dev') is ignored."""
    v = str(v).strip().lstrip('vV').lstrip('.')
    out = []
    for part in v.split('.'):
        num = ''
        for ch in part:
            if ch.isdigit():
                num += ch
            else:
                break
        if not num:
            break
        out.append(int(num))
    return tuple(out)


def is_newer(latest, current):
    a, b = parse_version(latest), parse_version(current)
    n = max(len(a), len(b))
    return bool(a) and a + (0,) * (n - len(a)) > b + (0,) * (n - len(b))


def load_settings():
    try:
        with open(SETTINGS, encoding='utf-8') as fh:
            return json.load(fh)
    except Exception:
        return {}


def save_settings(d):
    try:
        os.makedirs(os.path.dirname(SETTINGS), exist_ok=True)
        tmp = SETTINGS + '.part'
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(d, fh, indent=1)
        os.replace(tmp, SETTINGS)
    except Exception:
        pass


def check_disabled(argv=None):
    argv = sys.argv if argv is None else argv
    return bool(os.environ.get(ENV_OFF)) or '--selftest' in argv


# ---- GitHub ----------------------------------------------------------------------------------
def _ssl_context():
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _open(url, timeout):
    req = urllib.request.Request(url, headers={'User-Agent': UA, 'Accept': 'application/vnd.github+json'})
    return urllib.request.urlopen(req, timeout=timeout, context=_ssl_context())


def fetch_latest(timeout=6.0):
    """The latest published release, or None: dict(version, tag, url, assets=[dict(name, url, size)])."""
    with _open(API_LATEST, timeout) as r:
        d = json.loads(r.read().decode('utf-8'))
    if d.get('draft') or d.get('prerelease') or not d.get('tag_name'):
        return None
    return dict(version='.'.join(map(str, parse_version(d['tag_name']))), tag=d['tag_name'],
                url=d.get('html_url') or RELEASES,
                assets=[dict(name=a['name'], url=a['browser_download_url'], size=int(a.get('size') or 0))
                        for a in d.get('assets', [])])


def running_from_source():
    return not getattr(sys, 'frozen', False)


def pick_asset(assets, frozen=None, system=None, machine=None):
    """The release file for this computer: a dict from assets; 'source' when running from the
    Python source (the new source is downloaded instead); None when there is none (e.g. Linux)."""
    frozen = getattr(sys, 'frozen', False) if frozen is None else frozen
    system = platform.system() if system is None else system
    machine = (platform.machine() if machine is None else machine).lower()
    if not frozen:
        return 'source'
    names = [(a, a['name'].lower()) for a in assets]
    if system == 'Windows':
        for a, n in names:
            if n.endswith('.exe') and 'windows' in n:
                return a
        return None
    if system == 'Darwin':
        arm = machine in ('arm64', 'aarch64')
        keys = ('applesilicon', 'arm64') if arm else ('intel', 'x86_64')
        for a, n in names:
            if n.endswith('.pkg') and any(k in n for k in keys):
                return a
        return None
    return None


def source_root():
    """The folder that holds the wormtrack and wormnet packages (when running from source)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---- threads ---------------------------------------------------------------------------------
class CheckThread(QtCore.QThread):
    done = QtCore.Signal(object, str)            # release dict or None, error text

    def __init__(self, fetch=None):
        super().__init__()
        self.fetch = fetch or fetch_latest

    def run(self):
        try:
            self.done.emit(self.fetch(), '')
        except Exception as e:
            self.done.emit(None, f'{type(e).__name__}: {e}')


class DownloadThread(QtCore.QThread):
    progress = QtCore.Signal(int, int)           # bytes so far, total (0 = unknown)
    done = QtCore.Signal(str, str)               # file, error

    def __init__(self, url, dest, size=0, opener=None):
        super().__init__()
        self.url, self.dest, self.size = url, dest, int(size or 0)
        self.opener = opener or (lambda u: _open(u, 30))
        self.cancel = False

    def run(self):
        part = self.dest + '.part'
        try:
            with self.opener(self.url) as r, open(part, 'wb') as fh:
                total = self.size or int(r.headers.get('Content-Length') or 0)
                got = 0
                while True:
                    if self.cancel:
                        raise RuntimeError('cancelled')
                    b = r.read(1 << 18)
                    if not b:
                        break
                    fh.write(b)
                    got += len(b)
                    self.progress.emit(got, total)
            if self.size and got != self.size:
                raise RuntimeError(f'downloaded {got} bytes, expected {self.size}')
            os.replace(part, self.dest)
            self.done.emit(self.dest, '')
        except Exception as e:
            try:
                os.remove(part)
            except OSError:
                pass
            self.done.emit('', f'{type(e).__name__}: {e}')


# ---- installing ------------------------------------------------------------------------------
def restart_command(argv=None):
    """How to start this same Wriggle again with the same arguments (source runs)."""
    argv = list(sys.argv if argv is None else argv)
    a0 = os.path.abspath(argv[0]) if argv else ''
    if a0.endswith(os.path.join('wormtrack', '__main__.py')) or not argv:
        return [sys.executable, '-m', 'wormtrack'] + argv[1:]
    return [sys.executable, a0] + argv[1:]


def apply_source_zip(zpath, root, version):
    """Replace the wormtrack and wormnet packages (and requirements.txt) in root with those of the
    downloaded source zip, after checking that every Python file compiles and that the version is
    the new one. The old packages are kept as wormtrack.previous / wormnet.previous.
    Returns (ok, message, requirements_changed)."""
    if os.path.isdir(os.path.join(root, '.git')):
        return False, ('This Wriggle folder is a git repository: update it with git (e.g. GitHub Desktop: '
                       'Fetch, then Pull) instead.'), False
    tmp = tempfile.mkdtemp(prefix='wriggle_update_')
    try:
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp)
        tops = [d for d in os.listdir(tmp) if os.path.isdir(os.path.join(tmp, d))]
        new = os.path.join(tmp, tops[0]) if len(tops) == 1 else tmp
        vf = os.path.join(new, 'wormtrack', '_version.py')
        if not os.path.exists(vf):
            return False, 'The download is not a Wriggle source (no wormtrack/_version.py).', False
        txt = open(vf, encoding='utf-8').read()
        if f'"{version}"' not in txt and f"'{version}'" not in txt:
            return False, f'The downloaded source does not say version {version}.', False
        for pkg in ('wormtrack', 'wormnet'):
            for dp, _, files in os.walk(os.path.join(new, pkg)):
                for f in files:
                    if f.endswith('.py'):
                        p = os.path.join(dp, f)
                        compile(open(p, encoding='utf-8').read(), p, 'exec')
        old_req = open(os.path.join(root, 'requirements.txt'), encoding='utf-8').read() \
            if os.path.exists(os.path.join(root, 'requirements.txt')) else ''
        new_req = open(os.path.join(new, 'requirements.txt'), encoding='utf-8').read() \
            if os.path.exists(os.path.join(new, 'requirements.txt')) else old_req
        for pkg in ('wormtrack', 'wormnet'):
            cur, prev = os.path.join(root, pkg), os.path.join(root, pkg + '.previous')
            if os.path.isdir(prev):
                shutil.rmtree(prev)
            if os.path.isdir(cur):
                os.replace(cur, prev)
            shutil.copytree(os.path.join(new, pkg), cur)
        for f in ('requirements.txt', 'README.md', 'Wriggle_Colab.ipynb'):
            if os.path.exists(os.path.join(new, f)):
                shutil.copy2(os.path.join(new, f), os.path.join(root, f))
        return True, '', old_req.strip() != new_req.strip()
    except SyntaxError as e:
        return False, f'The downloaded source does not compile: {e}', False
    except Exception as e:
        return False, f'{type(e).__name__}: {e}', False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def start_windows_installer(path):
    flags = 0x00000008 | 0x00000200          # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([path, '/SILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/CLOSEAPPLICATIONS', '/RESTARTAPP'],
                     creationflags=flags, close_fds=True)


def open_mac_pkg(path):
    subprocess.Popen(['open', path], close_fds=True, start_new_session=True)


# ---- the window side -------------------------------------------------------------------------
class Updater(QtCore.QObject):
    """Owns the version label and the whole update flow for the main window."""

    def __init__(self, win, label, version, app_name='Wriggle'):
        super().__init__(win)
        self.win, self.label, self.version, self.name = win, label, version, app_name
        self.latest = None
        self.thread = None
        self.dl = None
        self.fetch = fetch_latest            # replaced in tests
        self.opener = None                   # replaced in tests
        self.popen = subprocess.Popen        # replaced in tests
        self.label.setText(f'v{version}')
        self.label.setToolTip('Click to check for a newer version')
        self.label.clicked.connect(lambda: self.check(manual=True))

    # -- checking --
    def check(self, manual=False):
        if self.thread is not None and self.thread.isRunning():
            return
        if manual:
            self.label.setText(f'v{self.version} · checking…')
        self.thread = CheckThread(self.fetch)
        self.thread.done.connect(lambda rel, err: self._checked(rel, err, manual))
        self.thread.start()

    def _checked(self, rel, err, manual):
        self.thread = None
        if err:
            print(f'update check: {err}', file=sys.stderr)
        newer = rel is not None and is_newer(rel['version'], self.version)
        if newer:
            self.latest = rel
            self.label.setText(f'v{self.version} · ⬆ {rel["version"]} available')
            self.label.setProperty('update', True)
            self.label.setStyleSheet('color: #e0527f; font-weight: 600;')
            self.label.setToolTip(f'{self.name} {rel["version"]} is available. Click to update.')
            skipped = load_settings().get('skip_version')
            if manual or skipped != rel['version']:
                self.offer(rel)
            return
        self.label.setText(f'v{self.version}')
        if manual:
            QtWidgets.QMessageBox.information(
                self.win, self.name, f'Could not reach GitHub to check for a newer version.\n({err})' if err
                else f'You have the latest version ({self.version}).')

    # -- the offer --
    def offer(self, rel):
        asset = pick_asset(rel['assets'])
        box = QtWidgets.QMessageBox(self.win)
        box.setWindowTitle(f'{self.name} update')
        box.setText(f'<b>{self.name} {rel["version"]} is available</b> - you have {self.version}.')
        box.setInformativeText(f'<a href="{rel["url"]}">What is new</a>')
        box.setTextFormat(QtCore.Qt.RichText)
        if asset is None:
            b_go = box.addButton('Download…', QtWidgets.QMessageBox.AcceptRole)
            b_go.setToolTip('There is no installer for this computer: opens the release page.')
        else:
            b_go = box.addButton('Update now', QtWidgets.QMessageBox.AcceptRole)
        box.addButton('Later', QtWidgets.QMessageBox.RejectRole)
        b_skip = box.addButton('Skip this version', QtWidgets.QMessageBox.DestructiveRole)
        box.setDefaultButton(b_go)
        self._box = box
        box.exec()
        hit = box.clickedButton()
        if hit is b_skip:
            s = load_settings()
            s['skip_version'] = rel['version']
            save_settings(s)
        elif hit is b_go:
            if asset is None:
                self.open_page(rel)
            else:
                self.download(rel, asset)

    def open_page(self, rel=None):
        from PySide6 import QtGui
        QtGui.QDesktopServices.openUrl(QtCore.QUrl((rel or self.latest or {}).get('url') or RELEASES))

    # -- downloading --
    def download(self, rel, asset):
        if asset == 'source':
            root = source_root()
            if os.path.isdir(os.path.join(root, '.git')):
                QtWidgets.QMessageBox.information(
                    self.win, self.name, 'This Wriggle runs from a git folder: update it with git (GitHub Desktop: '
                    'Fetch origin, then Pull), then start Wriggle again.')
                return
            url, size, name = SOURCE_ZIP.format(tag=rel['tag']), 0, f'Wriggle-{rel["version"]}-source.zip'
        else:
            url, size, name = asset['url'], asset['size'], asset['name']
        dest = os.path.join(tempfile.gettempdir(), name)
        pd = QtWidgets.QProgressDialog(f'Downloading {self.name} {rel["version"]}…', 'Cancel', 0, 1000, self.win)
        pd.setWindowTitle(f'{self.name} update')
        pd.setWindowModality(QtCore.Qt.WindowModal)
        pd.setMinimumDuration(0)
        pd.setAutoClose(False)
        pd.setAutoReset(False)
        pd.setValue(0)
        self._pd = pd
        self.dl = DownloadThread(url, dest, size, self.opener)

        def prog(got, total):
            mb = lambda x: f'{x / 1e6:.0f} MB' if x >= 1e7 else f'{x / 1e6:.1f} MB'
            if total:
                pd.setMaximum(1000)
                pd.setValue(int(1000 * got / total))
                pd.setLabelText(f'Downloading {self.name} {rel["version"]}…   {mb(got)} of {mb(total)}')
            else:
                pd.setMaximum(0)
                pd.setLabelText(f'Downloading {self.name} {rel["version"]}…   {mb(got)}')
        self.dl.progress.connect(prog)
        pd.canceled.connect(lambda: setattr(self.dl, 'cancel', True))
        self.dl.done.connect(lambda path, err: self._downloaded(rel, asset, path, err))
        self.dl.start()

    def _downloaded(self, rel, asset, path, err):
        self._pd.close()
        self.dl = None
        if err:
            print(f'update download failed: {err}', file=sys.stderr)
            if 'cancelled' in err:
                return
            r = QtWidgets.QMessageBox.warning(
                self.win, self.name, f'The download failed:\n{err}\n\nOpen the release page to download it yourself?',
                QtWidgets.QMessageBox.Open | QtWidgets.QMessageBox.Close)
            if r == QtWidgets.QMessageBox.Open:
                self.open_page(rel)
            return
        self.install(rel, asset, path)

    # -- installing --
    def install(self, rel, asset, path):
        system = platform.system()
        if asset == 'source':
            root = source_root()
            ok, msg, req = apply_source_zip(path, root, rel['version'])
            if not ok:
                print(f'update failed: {msg}', file=sys.stderr)
                r = QtWidgets.QMessageBox.warning(self.win, self.name, f'Could not update:\n{msg}\n\n'
                                                  'Open the release page?',
                                                  QtWidgets.QMessageBox.Open | QtWidgets.QMessageBox.Close)
                if r == QtWidgets.QMessageBox.Open:
                    self.open_page(rel)
                return False
            note = ('\n\nThe new version needs other Python packages: run install.command / install.bat once more '
                    'if it does not start.' if req else '')
            QtWidgets.QMessageBox.information(self.win, self.name, f'{self.name} {rel["version"]} is in place '
                                              f'(the old one is kept as wormtrack.previous). {self.name} restarts '
                                              f'now.{note}')
            if not self.win.close():          # the normal close: saves the open project
                return False
            self.popen(restart_command(), cwd=root, close_fds=True)
            QtWidgets.QApplication.instance().quit()
            return True
        if system == 'Darwin':
            QtWidgets.QMessageBox.information(
                self.win, self.name, f'{self.name} closes now and the macOS Installer opens. Click through it, '
                f'then open {self.name} again.')
            if not self.win.close():
                return False
            if self.popen is subprocess.Popen:
                open_mac_pkg(path)
            else:
                self.popen(['open', path])
            QtWidgets.QApplication.instance().quit()
            return True
        if system == 'Windows':
            if not self.win.close():
                return False
            if self.popen is subprocess.Popen:
                start_windows_installer(path)
            else:
                self.popen([path, '/SILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/CLOSEAPPLICATIONS', '/RESTARTAPP'])
            QtWidgets.QApplication.instance().quit()
            return True
        self.open_page(rel)
        return False


def make_label(parent=None):
    b = QtWidgets.QToolButton(parent)
    b.setObjectName('version')
    b.setAutoRaise(True)
    b.setCursor(QtCore.Qt.PointingHandCursor)
    return b


def safe(fn):
    """Run fn, logging any error instead of raising (the update check must never get in the way)."""
    try:
        return fn()
    except Exception:
        traceback.print_exc()
