"""Batch tracking: a folder of videos. Each video is opened in turn, you draw the body on one
frame, and its tracking then runs in the background (one video per processor core) while the
next video opens. The background is built for the next video while you draw on this one, so
you do not wait for it."""
import os
import re
import signal
import subprocess
import sys
import time
import traceback

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

VIDEO_EXTS = ('.avi', '.mp4', '.mov', '.mkv', '.m4v', '.mpg', '.mpeg', '.wmv')

# status: what is shown, and its colour
ST = {
    'draw': ('to draw', (60, 60, 60)),
    'open': ('open: draw the body', (224, 82, 127)),
    'queued': ('waiting to track', (120, 120, 120)),
    'running': ('tracking', (30, 110, 200)),
    'done': ('tracked', (30, 150, 60)),
    'failed': ('failed', (210, 40, 40)),
    'skipped': ('skipped', (150, 150, 150)),
}


def find_videos(folder):
    out = []
    for root, subs, files in os.walk(folder):
        subs[:] = sorted(x for x in subs if not x.startswith('.'))
        for f in sorted(files):
            if f.lower().endswith(VIDEO_EXTS) and not f.startswith('.'):
                out.append(os.path.join(root, f))
    return out


def project_for(video):
    return os.path.splitext(video)[0] + '_wormtrack.npz'


def track_state(project):
    """'none' (no project or no fit yet), 'partial' (a fit, not tracked to the end) or 'done'."""
    if not os.path.exists(project):
        return 'none'
    try:
        CL = np.load(project, allow_pickle=True)['CL']
    except Exception:
        return 'none'
    have = np.isfinite(CL[:, 0, 0])
    if not have.any():
        return 'none'
    last = len(have) - 1 - int(np.argmax(have[::-1]))
    return 'done' if last >= len(have) - 2 else 'partial'


def cli_command(project, video, nets, log):
    """The command that tracks one project on one core (the same entry point as "Re-track on
    all cores"); it saves as it goes and carries on from there if started again."""
    frozen = getattr(sys, 'frozen', False)
    args = [sys.executable] + (['--tracksplit'] if frozen else ['-m', 'wormtrack', '--tracksplit']) + \
        ['--tracklog', log, project, video] + (['--networks'] + list(nets) if nets else []) + ['--jobs', '1']
    env = dict(os.environ)
    kw = {}
    if not frozen:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env['PYTHONPATH'] = root + os.pathsep + env.get('PYTHONPATH', '')
    if sys.platform == 'win32':
        kw['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    else:
        kw['start_new_session'] = True
    return args, env, kw


def kill_tree(p):
    try:
        if sys.platform == 'win32':
            subprocess.run(['taskkill', '/PID', str(p.pid), '/T', '/F'], capture_output=True,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        else:
            os.killpg(p.pid, signal.SIGTERM)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass


class Prefetch(QtCore.QThread):
    """Opens the next video and builds its background while you draw on this one."""
    done = QtCore.Signal(str, object, str)          # video, tracker, error

    def __init__(self, video, thr):
        super().__init__()
        self.video, self.thr = video, thr

    def run(self):
        try:
            from .tracker import Tracker
            tr = Tracker(self.video, thr=self.thr)
            tr.build_background()
            self.done.emit(self.video, tr, '')
        except Exception:
            self.done.emit(self.video, None, traceback.format_exc())


class BatchWindow(QtWidgets.QDialog):
    def __init__(self, win, folder):
        super().__init__(win)
        self.win = win
        self.folder = folder
        self.setWindowTitle(f'Batch tracking — {os.path.basename(folder.rstrip(os.sep)) or folder}')
        self.setWindowFlag(QtCore.Qt.Tool, True)
        self.setModal(False)
        self.resize(640, 460)
        self.items = []
        self.cur = None                             # index of the video open in the main window
        self.pre = {}                               # video -> tracker with its background built
        self.pre_thread = None
        self.paused = False
        lay = QtWidgets.QVBoxLayout(self)
        self.lbl = QtWidgets.QLabel()
        self.lbl.setWordWrap(True)
        lay.addWidget(self.lbl)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['Video', 'Status', 'Progress'])
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.cellDoubleClicked.connect(lambda r, c: self.open_row(r))
        lay.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        self.b_go = QtWidgets.QPushButton('▶ Track this one in the background, open the next')
        self.b_go.setToolTip('Draw the body first ("Draw the body here", head to tail, Enter). The video is then '
                             'tracked from that frame to the end in the background, and the next video opens.')
        self.b_go.clicked.connect(self.track_and_next)
        f = self.b_go.font(); f.setBold(True); self.b_go.setFont(f)
        row.addWidget(self.b_go, 2)
        self.b_skip = QtWidgets.QPushButton('Skip this video')
        self.b_skip.clicked.connect(self.skip)
        row.addWidget(self.b_skip)
        lay.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel('Videos tracked at the same time'))
        ncpu = os.cpu_count() or 2
        self.spin_jobs = QtWidgets.QSpinBox(minimum=1, maximum=max(1, ncpu), value=max(1, ncpu - 1))
        self.spin_jobs.setToolTip(f'Each video uses one processor core; this computer has {ncpu}. '
                                  'Leave one free to keep working smoothly.')
        row.addWidget(self.spin_jobs)
        row.addStretch(1)
        b = QtWidgets.QPushButton('Open the selected video')
        b.setToolTip('Open a video from the list (also by double-clicking it), e.g. a tracked one to check and correct.')
        b.clicked.connect(lambda: self.open_row(self.table.currentRow()))
        row.addWidget(b)
        self.b_stop = QtWidgets.QPushButton('Stop all tracking')
        self.b_stop.setToolTip('Stops the videos being tracked. What is tracked so far is kept: start the batch on '
                               'the same folder again and they carry on.')
        self.b_stop.clicked.connect(self.stop_all)
        row.addWidget(self.b_stop)
        lay.addLayout(row)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.scan()
        self.timer.start(2000)

    # ---- list --------------------------------------------------------------------------
    def scan(self):
        for v in find_videos(self.folder):
            if v.endswith('_overlay.mp4') or v.endswith('_overlay.avi'):
                continue                            # videos exported by Wriggle itself
            p = project_for(v)
            st = track_state(p)
            it = dict(video=v, project=p, status='done' if st == 'done' else 'queued' if st == 'partial' else 'draw',
                      proc=None, log=os.path.splitext(p)[0] + '.batch_log.txt', progress='', t0=None, nets=None)
            if st == 'partial':
                it['progress'] = 'partly tracked: carries on'
            self.items.append(it)
        self.fill()

    def fill(self):
        self.table.setRowCount(len(self.items))
        for r, it in enumerate(self.items):
            name = os.path.relpath(it['video'], self.folder)
            st = 'open' if r == self.cur and it['status'] == 'draw' else it['status']
            txt, col = ST[st]
            for c, v in enumerate((name, txt, it['progress'])):
                cell = self.table.item(r, c)
                if cell is None:
                    cell = QtWidgets.QTableWidgetItem()
                    self.table.setItem(r, c, cell)
                cell.setText(v)
                if c == 1:
                    cell.setForeground(QtGui.QBrush(QtGui.QColor(*col)))
                    fnt = cell.font(); fnt.setBold(r == self.cur); cell.setFont(fnt)
        n = {k: sum(it['status'] == k for it in self.items) for k in ST}
        self.lbl.setText(
            f'<b>{len(self.items)} videos</b> in {self.folder}: {n["done"]} tracked, {n["running"]} tracking now, '
            f'{n["queued"]} waiting, {n["draw"]} still to draw' + (f', {n["failed"]} failed' if n['failed'] else '')
            + '.<br>For each video: scrub to an early frame where the worm is clear, press <b>Draw the body here</b> '
            '(group 3), draw it from the head to the tail, press Enter, then press the button below. '
            'Tracking runs from that frame to the end.')
        self.b_go.setEnabled(self.cur is not None and self.items[self.cur]['status'] == 'draw')
        self.b_skip.setEnabled(self.b_go.isEnabled())

    # ---- opening videos ------------------------------------------------------------------
    def next_to_draw(self, after=-1):
        order = list(range(after + 1, len(self.items))) + list(range(0, after + 1))
        for k in order:
            if self.items[k]['status'] == 'draw' and k != self.cur:
                return k
        return None

    def start(self):
        k = self.next_to_draw()
        if k is None:
            self.cur = None
            self.fill()
            QtWidgets.QMessageBox.information(self, 'Wriggle', 'Every video in this folder has been drawn on already.'
                                              if self.items else 'No videos found in this folder.')
            return
        self.open_index(k)

    def open_index(self, k):
        it = self.items[k]
        self.cur = k
        tr = self.pre.pop(it['video'], None)
        self.win.open_video(fn=it['video'], tracker=tr, ask=False)
        self.fill()
        self._prefetch_ahead()

    def prefetch(self, k):
        if k is None or self.items[k]['video'] in self.pre:
            return
        if self.pre_thread is not None and self.pre_thread.isRunning():
            return                                  # one at a time; the next one starts when it ends
        v = self.items[k]['video']
        self.pre_thread = Prefetch(v, self.win.spin_thr.value())
        self.pre_thread.done.connect(self._prefetched)
        self.pre_thread.start()

    def _prefetched(self, video, tr, err):
        if tr is not None:
            if len(self.pre) >= 2:                  # keep memory in check
                self.pre.pop(next(iter(self.pre)))
            self.pre[video] = tr
        self._prefetch_ahead()

    def _prefetch_ahead(self, ahead=2):
        """Build the backgrounds of the next videos to draw (up to two ahead)."""
        k = self.cur if self.cur is not None else -1
        for _ in range(ahead):
            k = self.next_to_draw(k)
            if k is None or k == self.cur:
                return
            if self.items[k]['video'] not in self.pre:
                self.prefetch(k)
                return

    def open_row(self, r):
        if r is None or r < 0 or r >= len(self.items):
            return
        it = self.items[r]
        if it['status'] in ('running', 'queued') and track_state(it['project']) != 'none':
            QtWidgets.QMessageBox.information(self, 'Wriggle', f'{os.path.basename(it["video"])} is '
                                              + ('being tracked' if it['status'] == 'running' else 'waiting to be tracked')
                                              + ' in the background. Open it when it is done.')
            return
        if it['status'] in ('draw', 'skipped', 'failed') and track_state(it['project']) == 'none':
            if it['status'] != 'draw':
                it['status'] = 'draw'
            self.open_index(r)
            return
        self.cur = r if it['status'] == 'draw' else None
        if os.path.exists(it['project']):
            self.win._load_project_file(it['project'], it['video'])
        else:
            self.win.open_video(fn=it['video'], ask=False)
        self.fill()

    # ---- queueing ----------------------------------------------------------------------
    def track_and_next(self):
        if self.cur is None:
            return
        w = self.win
        it = self.items[self.cur]
        if w.tr is None or os.path.abspath(w.tr.path) != os.path.abspath(it['video']):
            QtWidgets.QMessageBox.information(self, 'Wriggle', 'The video open in the main window is not the one '
                                              'the batch is at. Double-click it in the list to open it again.')
            return
        have = np.flatnonzero(np.isfinite(w.tr.CL[:, 0, 0]))
        if not len(have):
            QtWidgets.QMessageBox.information(
                self, 'Wriggle', 'Draw the body first: scrub to a frame where the worm is clear, press "Draw the '
                'body here" (group 3), draw it from the head to the tail and press Enter.')
            return
        w.project_fn = it['project']
        w.save_project(quiet=True)
        nh = w.tr.nh or getattr(w, '_nh_keep', None)
        it['nets'] = [] if nh is None else ([nh.path] if isinstance(nh.path, str) else list(nh.path))
        it['status'] = 'queued'
        it['progress'] = f'from frame {int(have[0])}'
        done = self.cur
        self.cur = None
        self.poll()
        k = self.next_to_draw(done)
        if k is None:
            self.fill()
            w.lbl_status.setText('Batch: every video is drawn. The rest is tracked in the background; '
                                 'the list shows how far each one is.')
            return
        self.open_index(k)

    def skip(self):
        if self.cur is None:
            return
        self.items[self.cur]['status'] = 'skipped'
        done = self.cur
        self.cur = None
        k = self.next_to_draw(done)
        if k is None:
            self.fill()
            return
        self.open_index(k)

    def poll(self):
        running = [it for it in self.items if it['status'] == 'running']
        for it in running:
            p = it['proc']
            lines = []
            try:
                with open(it['log'], encoding='utf-8', errors='replace') as fh:
                    lines = [ln.strip() for ln in fh.read().splitlines() if ln.strip()]
            except OSError:
                pass
            for ln in reversed(lines):
                m = re.search(r'frame (\d+)/(\d+)', ln)
                if m:
                    it['progress'] = f'{100 * int(m.group(1)) // max(int(m.group(2)), 1)} %  ({ln.split("about")[-1].strip()})'
                    break
            code = p.poll()
            if code is None:
                continue
            it['proc'] = None
            st = track_state(it['project'])
            if code == 0 and st == 'done':
                it['status'] = 'done'
                it['progress'] = f'{(time.time() - it["t0"]) / 60:.0f} min'
            else:
                it['status'] = 'failed'
                it['progress'] = (lines[-1][:120] if lines else f'exit code {code}')
        free = 0 if self.paused else self.spin_jobs.value() - sum(it['status'] == 'running' for it in self.items)
        for it in self.items:
            if free <= 0:
                break
            if it['status'] != 'queued':
                continue
            if it['nets'] is None:                  # partly tracked from an earlier batch: same network as now
                w = self.win
                nh = (w.tr.nh if w.tr is not None else None) or getattr(w, '_nh_keep', None)
                it['nets'] = [] if nh is None else ([nh.path] if isinstance(nh.path, str) else list(nh.path))
                if not it['nets']:
                    from .app import default_networks
                    it['nets'] = default_networks(it['video'])
            args, env, kw = cli_command(it['project'], it['video'], it['nets'], it['log'])
            open(it['log'], 'w').close()
            try:
                it['proc'] = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                              stderr=subprocess.DEVNULL, **kw)
            except Exception as e:
                it['status'], it['progress'] = 'failed', str(e)
                continue
            it['status'], it['t0'], it['progress'] = 'running', time.time(), 'starting'
            free -= 1
        self.fill()

    def running(self):
        return [it for it in self.items if it['status'] == 'running']

    def stop_all(self, ask=True):
        if self.paused and ask:                     # the button starts them again
            self.paused = False
            self.b_stop.setText('Stop all tracking')
            self.poll()
            return True
        if not self.running() and not any(it['status'] == 'queued' for it in self.items):
            return True
        if ask:
            r = QtWidgets.QMessageBox.question(
                self, 'Wriggle', 'Stop the tracking of the batch? What is tracked so far is kept: start the batch '
                'on this folder again and every video carries on where it stopped.')
            if r != QtWidgets.QMessageBox.Yes:
                return False
        for it in self.items:
            if it['status'] == 'running' and it['proc'] is not None:
                kill_tree(it['proc'])
                it['proc'] = None
                it['status'], it['progress'] = 'queued', 'stopped: carries on next time'
            elif it['status'] == 'queued':
                it['progress'] = 'not started'
        self.paused = True
        self.b_stop.setText('Start tracking again')
        self.fill()
        return True

    def closeEvent(self, ev):
        if self.running():
            r = QtWidgets.QMessageBox.question(
                self, 'Wriggle', 'Videos are still being tracked. Keep tracking them while this list is closed?\n\n'
                'Yes: they go on (the list comes back with "Batch…" on the same folder).\n'
                'No: stop them (they carry on where they stopped next time).',
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel)
            if r == QtWidgets.QMessageBox.Cancel:
                ev.ignore()
                return
            if r == QtWidgets.QMessageBox.No:
                self.stop_all(ask=False)
            else:
                self.hide()
                ev.ignore()
                return
        self.timer.stop()
        self.win.batch = None
        super().closeEvent(ev)
