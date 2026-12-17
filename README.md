# Wriggle

**Wriggle** tracks a single worm in a dish video and measures how it moves. It follows the whole body, also when the worm coils, crosses itself or tucks its head under its body, and it keeps head and tail apart, which is where point-tracking tools tend to fail on worms.

- fits a 50-point centreline to the body in every frame and carries it forward, so the head stays the head
- tells head from tail by continuity, by the pattern of food in the gut and, optionally, by a small neural network (WormNet) that you train on frames you label yourself
- marks the frames where a tip is not visible, so they can be left out of the analysis
- measures body length, head and tail angle, head and tail speed, straightness, compactness and coiling
- checks itself: you click head and tail on random frames and the app reports how often it was right
- gives statistics for one recording (Results tab) and compares recordings and groups (Compare tab)

Project files keep the ending `_wormtrack.npz` from the app's earlier name, WormTrack.

## Screenshots

![The Tracking tab: the fitted centreline with head (red) and tail (green) on the video, and length, angles, speeds, shape and coiling over time below.](docs/screenshots/01_tracking.jpg)

![Validation: random frames are shown without the fitted line, you click the head and then the tail, and the app scores the track against your clicks.](docs/screenshots/02_validation.jpg)

![Labelling a difficult frame by drawing the body from head to tail; these frames train the network and a quarter of them are kept aside as its test.](docs/screenshots/03_labelling.jpg)

![The Results tab: summary of one recording, distributions of each measure, and the same measures in time bins.](docs/screenshots/04_results.jpg)

![The Compare tab: one row per recording, with groups compared for the chosen measure (here coiling in control and treated worms).](docs/screenshots/05_compare.jpg)

The screenshots show a synthetic worm video (`python -m wormtrack.demo`), not a real recording.

## Install

Download the file for your computer from the [latest release](https://github.com/jerjely/Wriggle/releases/latest):

| System | File | Notes |
|---|---|---|
| Windows 10 / 11 (64-bit) | `Wriggle-<version>-Windows-setup.exe` | Installs for your user only (no admin rights). Adds a Start menu entry, and a desktop shortcut if you tick it. |
| macOS, Apple silicon (M1–M4) | `Wriggle-<version>-macOS-AppleSilicon.pkg` | Installs **Wriggle** into /Applications. |
| macOS, Intel | `Wriggle-<version>-macOS-Intel.pkg` | Installs **Wriggle** into /Applications. |

The installers are not code-signed, so your system will warn you the first time:

- **Windows:** SmartScreen says "Windows protected your PC". Click **More info → Run anyway**.
- **macOS:** the installer "cannot be opened". Open **System Settings → Privacy & Security**, scroll down, click **Open Anyway**, then open the .pkg again.

To check an installation, run the built-in self-test. It writes a small synthetic worm video, tracks it, compares the result with the known truth and opens the window offscreen (about a minute):

```
Windows:  "%LOCALAPPDATA%\Programs\Wriggle\Wriggle.exe" --selftest --log selftest.log
macOS:    /Applications/Wriggle.app/Contents/MacOS/Wriggle --selftest --log selftest.log
```

`selftest.log` should end with `SELFTEST OK`. **About** (top right; on a Mac in the Wriggle menu) shows the version.

### What is and is not inside the installer

- **Inside:** everything needed to track, validate, label and analyse, including PyTorch (CPU), so a trained network works straight away.
- **Inside: a trained network** (`wormnet_default.pt`), used when no network of your own lies next to the video or in the folder `Wriggle` in your home folder. It was trained on 674 hand-drawn bodies from five recordings of one setup (one earthworm in a petri dish, 2592×1944); on frames kept aside from those recordings it finds the head in 87 % and the tail in 80 %. On recordings that look different it may do worse: validate, and if needed train it further on your own labelled frames (see below).
- **Not inside: PyTorch for NVIDIA graphics cards** (it would add several GB). The installed app uses the processor, and on a Mac with Apple silicon also its graphics processor. Tracking with the network then runs at about 1–2 frames per second on the processor, and training there takes many hours. To use an NVIDIA card for tracking and training, install from source (below) with the CUDA build of PyTorch; otherwise train and track on Google Colab.

## Install from source (development)

You need Python 3.10–3.12. The installers use Python 3.11.

| | Windows (conda) | macOS |
|---|---|---|
| install | double-click `install.bat`: creates the conda environment `wormtrack` | double-click `install.command`: creates `.venv` |
| start | double-click `start.bat` | double-click `start.command` |

Or by hand, in any environment:

```
pip install -r requirements.txt
python -m wormtrack                 (python run_wormtrack.py does the same)
python -m wormtrack --selftest      (the self-test, from source)
```

macOS: the first time, right-click `start.command` → Open. For an NVIDIA card, install the CUDA build of PyTorch from https://pytorch.org/get-started/locally/ in place of the plain `torch`.

## How to use it
1. **Open video.** A background is built from 120 frames (~10–20 s).
2. **Check detection.** The white outline should hug the body. Adjust the threshold if not.
3. **Calibrate (optional).** Tick "Show detected dish rim" and enter the real diameter
   of the dashed circle, or type px/mm directly. Without calibration, units are px.
4. **Draw the body.** On any frame (coiled is fine), press "Draw the body here", draw the
   worm from the HEAD to the TAIL (drag, or click points) and press Enter. The drawn line is
   the start of the track, and the body's width and length are measured from it. Then "Track
   from current frame". The width is measured where the body lies free: if the worm is coiled
   in the frame you drew, also draw the body on one frame where part of it lies free (the head
   or tail sticking out is enough). Every drawn body also counts as a label, and the line is
   laid along it when tracking reaches that frame.
   To track only part of the video, scrub to where tracking should stop, press "Stop at this
   frame", go back and press Track ("to the end" undoes it). Where the line has gone wrong, go
   to that frame, draw the body, and press "Re-track from this frame". About 6–8 frames/s at 2592×1944;
   the project autosaves next to the video (`*_wormtrack.npz`).
5. **Review.** Scrub with the slider, the plots (drag the blue line) or ←/→ (Shift = 10 frames);
   Space plays. Red = head, green = tail.
6. **Fix errors.**
   - Labels switched → go to the first wrong frame → "Swap head/tail from this frame on".
   - Several stretches wrong → run a validation round and/or label frames, then
     "Fix head/tail from my clicks and labels": every hand-checked frame is used to put the
     labels right in between. Afterwards run a fresh validation round, because the clicks
     that were used for the fix no longer count as an independent test.
   - Fit lost the body → go to a frame where it is lost → "Draw the body here" → "Re-track
     from this frame".
7. **Seen tips.** A tip counts as seen when it is a free tip of the silhouette
   (background ahead of it, no unexplained body beside it) or, with a network loaded,
   when the network finds a tip there. Otherwise the model simply stopped there, so its
   position, angle and speed are not measurements. The "Not seen" strip shows these
   frames for head (red) and tail (green). Choose "Exclude: head / tail / either tip not
   seen" to leave them out of the summary table and the CSV. Body length is only
   meaningful when both tips are seen.
8. **Analyse.** Drag the blue region on the top plot (or type the range) to set the
   analysis window. The table updates live. Export per-frame CSV, summary CSV, overlay video.

9. **Leave out a stretch by hand.** Go to the first frame of a stretch you do not want in the
   analysis (a knot, a touched dish), press "Leave out from this frame…" in group 5 (or X),
   go to its last frame and press it again. The stretch turns grey on the plots and is left
   out of the table, the Results and Compare tabs and the CSV. "Put back the stretch here"
   undoes it. The track itself is not changed, and the stretches are saved in the project.
10. **Compare recordings.** In the Compare tab, "Add folders…" lets you pick several folders
    at once (Ctrl/Cmd- or Shift-click them). Every `*_wormtrack.npz` inside, also in sub-folders,
    is added, and the folder name becomes its group (e.g. pick `control` and `treated`).
    Groups you already typed are kept. "Add recordings…" adds single project files.
    Rows of the same group stay together. In the Groups list under the plot, drag a group (or
    use ▲▼) to change the order of the table, the plot and the CSV; double-click it (or
    "Colour…") to change its colour. "Save list…" keeps the order and the colours.

    **Statistics** (every group needs at least 3 recordings). With **Test: Automatic**, Wriggle
    checks every group with the Shapiro–Wilk test:
    - all groups look normal (p > 0.05) → parametric. Two groups: Welch's t-test. Three or more:
      the Brown–Forsythe (Levene, median-centred) test decides between one-way ANOVA with Tukey's HSD
      (equal variances) and Welch's ANOVA with Games–Howell (unequal variances);
    - otherwise → non-parametric. Two groups: Mann–Whitney U. Three or more: Kruskal–Wallis with
      Dunn's test, Holm-corrected.

    You can also force "Parametric" or "Non-parametric". The plot and the text show mean ± SD for
    parametric tests, and median with the interquartile range for non-parametric ones. The pairwise
    p values are always listed; when the overall test is not significant this is noted. "Export
    statistics (CSV)…" writes the test, the overall and the pairwise p values, the group summaries
    and the Shapiro–Wilk p values for every measure. With large groups Shapiro–Wilk flags even small
    departures from normality, so the automatic choice turns non-parametric more often; with small
    groups it rarely does, because it has little power. Report the test the app names.
11. **Head exploration behavior.** Some animals lie still while only the head moves about, exploring. Wriggle
    finds these stretches by itself: the rear half of the body moves less than 0.04 body lengths
    per second while the head tip covers more than 0.04 body lengths per second (both over about
    2 s; stretches shorter than 3 s are dropped, gaps under 1.5 s are joined). They are the orange
    bands on the "Head exploration behavior" strip of the plots, and "head exploration behavior" shows on the video
    while you play it. Drag the edges of a band to change a stretch; add one with "Head exploration behavior
    from this frame…" (or H, then H again at its last frame), remove one with "Remove the stretch
    here". "Find again…" (group 5) finds them again with settings you can change (it replaces
    changes made by hand). The share of time, the number of bouts and their length go into the
    summary, the Results and Compare tabs and the CSVs; the stretches are saved in the project.
12. **Where in the dish (rings).** The Results tab shows how much of the time the body centre
    spends in each of a number of rings from the dish centre to the inner wall (as in a Sholl
    analysis), with a map of where the body centre was. Choose the number of rings and whether
    they have equal width or equal area (equal area: an animal wandering at random spends the same
    time in each). The summary also gives the median distance from the centre (% of the radius,
    100 = the wall); Compare has the distance and the time in the centre and the outer ring.
    The dish is the one Wriggle detects (the dashed circle, "Show detected dish rim"), and its
    floor is taken to end at the inner wall line.
13. **Locomotion endpoints** (as used in zebrafish and earthworm behaviour studies, e.g. Audira et
    al. 2022, Biology 11:969, Table A1). From the path of the body centre, sampled every 1 s
    (settable in the Results tab):
    - *Average speed*: distance moved / time.
    - *Freezing / movement / rapid movement time ratio*: % of the 1-s intervals in which the body
      centre moved slower than 0.005 body lengths/s, between, and faster than 0.05 body lengths/s
      (both settable; body lengths, so the settings suit any magnification).
    - *Average angular velocity* (°/s) and *meandering* (°/unit of distance): the change of the
      direction of movement between successive intervals, only while the animal moves (the
      direction of a still animal is noise).
    - *Thigmotaxis*: mean distance of the body centre from the dish centre (unit and % of radius).
    - *Time in the central area*: % of time within a circle around the dish centre (default 50 %
      of the floor radius, settable; drawn dashed on the map).
    - *Fractal dimension*: following Audira et al. (section 2.4) literally: C(r) = share of steps
      longer than r, the slope of log C(r) against log r over small r (the 5th to 50th percentile
      of the step lengths), given as its absolute value.
    - *Entropy of turning* H(2): from the share of turns above and below 90° (bits, 0-1).
    For a slow animal like a worm, angular velocity, meandering and entropy depend strongly on
    the sampling interval and the freezing threshold: use the same settings for every group.
14. **Batch: a folder of videos.** "Batch: a folder of videos…" (group 1) lists every video in a
    folder (sub-folders too) and opens the first one. Scrub to an early frame where the worm is
    clear, "Draw the body here", draw it head to tail, press Enter, then "Track this one in the
    background, open the next". The video is tracked from that frame to the end in the
    background, one video per processor core (choose how many run at the same time), and the
    next video opens straight away: its background was built while you drew on the previous
    one. Videos already tracked are marked as such; stopped or interrupted ones carry on where
    they stopped when you start the batch on the folder again. Afterwards double-click any video
    in the list to check and correct it as usual.

## Head/tail check and validation
- **Head/tail plot.** The gut contents make a dark/light pattern along the body that stays
  with the worm. The tracker compares it in both orientations every frame: above 0 the
  labels agree with the pattern, below 0 the reversed labelling fits better. The tracker
  uses it to choose between alternative fits, and relabels a stretch that contradicts the
  pattern for 2–3 s (orange line = automatic correction). Low or negative stretches are
  where to look first.
- **Validation.** "Start validation" shows random frames from the analysis range without
  the fitted line. Click the head, then the tail ("This end is not visible" skips one).
  The app reports how often head/tail are right and how far the tracked ends are from
  your clicks. Clicks are saved in the project and re-scored after any re-tracking;
  green dots / red crosses in the Head/tail plot mark them. "Go to next disagreement"
  jumps to frames where the track and your clicks differ. Frames with a hand-drawn body,
  and the three frames either side, are never offered: the line is laid along the drawing
  there, so they would always agree.

## WormNet: a network for the cases the outline cannot show

When the head lies on or along the body, the outline does not show it. WormNet is a small network that finds the midline, the head tip and the tail tip from the image itself. Most of its training data is synthetic (the worm's own texture painted along new shapes, where the right answer is known); the frames you label by hand teach it the difficult cases and test it.

The routine for a new video:

1. Track it (outline, food pattern and, if you have one, a network).
2. Validate with about 40 clicks. If head and tail are right, analyse.
3. Only if validation fails: label 30–50 of the frames that went wrong, export for Colab, train and track there, validate again.

### Labelling difficult frames (makes the network better)
In Wriggle, group 7 "Labelling": set the analysis range, choose a number of frames and press
"Start labelling". The app picks mostly frames where a tip is not seen, shows them (the whole dish, so no part of the worm is cut off; zoom in with the wheel) and
without the fitted line, and you draw the body from the HEAD to the TAIL: press on the head,
drag along the body, release on the tail. Single clicks also add points, and strokes and clicks
can be mixed. With "Snap strokes to the body centre" on, a stroke is pulled to the middle of the
body where it is a single strand, and kept as drawn where the body touches or overlaps itself.
Right-click or Backspace undoes the last stroke or click, Enter accepts, S skips a frame you
cannot read. Hold Space and drag to move the view; the mouse wheel zooms. Labels are
saved in the project. To check them, "Next label" / "Previous label" step through the frames
with a drawn body (yellow line, head = larger dot); "Delete label on this frame" removes a wrong
one and "Delete all labels…" removes every label of the video. After deleting, export for Colab
again so the training pack in Drive is rebuilt without them. Every fourth labelled frame is kept aside and never trained on: those
frames are the test.

The drawn bodies also help the tracker directly, without any training. When tracking reaches a
frame with a drawn body, the line is laid along it, so a track that has lost the body gets it
back there. And if the worm is clearly thicker in one part than elsewhere (thickest part more
than 1.5 times the usual half-width, measured on at least 8 drawn bodies that do not touch
themselves), the line is given that width along its length instead of one width for all of it;
otherwise the thick part is never covered and the fit doubles the line back on itself. The
command-line tracker (and so Colab) measures this by itself and stores it in the project.

### Tracking and training on Google Colab

Tracking with a network is slow without a graphics card (1–2 frames per second), and training needs one. Both run on Google Colab:

1. In Wriggle, open the video, draw the body on one frame and save. The video does not have to be tracked.
2. Press **Export for Google Colab…** (group 3). It writes a folder `Wriggle_Colab` with the project, the video, the network in use, the notebook and, if the project is tracked and has hand labels, the training pack.
3. Put that folder into Google Drive, open `Wriggle_Colab.ipynb` from it in Colab with a GPU runtime and run the cells. Part 2 trains (skip it without a pack), part 3 tracks.
4. The results appear in the Drive folder `Wriggle`: the tracked project and, after training, the network. Put the project next to the video and open it in Wriggle.

A new project is tracked frame by frame from the frame where the body was drawn, at roughly 3 frames per second. A project that is already tracked is tracked again in pieces on all cores, about ten times faster. During training each epoch prints how often head and tail are found on the held-out frames, and only a network that beats the one it started from is saved.

### Training on your own computer

**Train the network on this computer…** (group 7) does the same as part 2 of the notebook, on your machine: it builds the training pack of the open video, adds the packs of every video trained here before (kept in `Wriggle/training` in your home folder), trains the network in use further and saves the result as `Wriggle/wormnet_trained.pt` in your home folder, where the app finds it by itself. As on Colab, only a network that beats the starting one on the frames kept aside replaces it. The button tells you what it will train on:

- **NVIDIA graphics card:** needs the install from source and the CUDA build of PyTorch (choose it at <https://pytorch.org/get-started/locally/> and run the `pip install` line it gives inside the `wormtrack` environment). About as fast as Colab.
- **Mac with Apple silicon:** works in the installed app and from source.
- **Processor only:** possible, but expect many hours; use Colab instead.

To include videos you trained on Colab, copy their `*_pack_s2.npz` files from `Wriggle_Colab` into `Wriggle/training`.

The same from the command line, on a computer with an NVIDIA card: `python -m wormnet.prepare gili01_wormtrack.npz gili01.avi --scale 2` writes the training pack, `python -m wormnet.train *_pack_s2.npz --epochs 15 --out wormnet.pt` trains (add `--resume old.pt` to continue from an existing network), and `python -m wormnet.evaluate <pack> <network.pt …>` scores networks on the held-out frames.

**Add labels from a folder of projects…** (group 7) brings in the drawn bodies of all your
finished videos at once: pick the folder (e.g. `completed wriggles`; sub-folders are searched too).
Every project with at least 8 drawn bodies that is tracked to the end gets its training pack
built (a few minutes per video), and `*_pack_s2.npz` files already lying there (e.g. made for
Colab) are copied in. The video must be where the project says, or next to the project. Packs
that are already up to date are not built again. Training on all packs keeps the network from
forgetting older videos while it learns the new one.

### Using the trained network
Put the network file (`wormnet*.pt`) next to the video, or in a folder called `Wriggle` in your home folder; it is loaded when a video
or project is opened (and takes the place of the network that comes with the app), or use "Load network (wormnet.pt)…". Frames tracked from then on use
it: the model is pulled along the network's midline, ends are routed to the network's tips,
and a tip counts as seen when the network finds it, even on or along the body. The tracker
still decides which tip is the head (your click, continuity, food pattern). To apply it to
an existing project, go to a frame with a good fit and press "Track from current frame".
Without a GPU, tracking with the network is slower (roughly 1.5-2 frames/s on two CPU cores).

## Updating
Wriggle checks GitHub for a newer release in the background a few seconds after it starts
(offline, or if anything goes wrong, it says nothing). The version in the top-right corner
(e.g. `v1.5.0`) turns into `v1.5.0 · ⬆ 1.6.0 available` when there is one, and a small window
offers **Update now**, **Later** or **Skip this version** (a skipped version is not offered again
at start-up; the corner still shows it). Click the version at any time to check again.

**Update now** downloads the installer for this computer (Windows: the setup .exe; Mac: the .pkg for
Apple silicon or Intel) with a progress bar, closes Wriggle the normal way (the open project is
saved; a running batch, split tracking or training asks first, and cancelling the close cancels
the update) and then
- Windows: runs the installer silently; Wriggle starts again by itself when it is done;
- Mac: opens the Installer: click through it, then open Wriggle again;
- running from the Python source (`start.command` / `start.bat`): downloads the new source, checks
  that it compiles and has the new version, keeps the old packages as `wormtrack.previous` /
  `wormnet.previous`, puts the new ones in place and restarts Wriggle with the same arguments. A
  git clone is not changed: pull it instead (GitHub Desktop). If the new version needs other
  Python packages, Wriggle says so: run `install.command` / `install.bat` again.

Projects, networks, training packs and settings live next to your videos and in the `Wriggle`
folder in your home folder, not in the program folder, so updates leave them alone. Set
`WRIGGLE_NO_UPDATE_CHECK=1` to turn the check off. Linux builds get a Download button that opens
the release page.

## Graphics processor (Apple MPS / NVIDIA CUDA): checked against the CPU
PyTorch's Apple-silicon backend (MPS) has been seen to give wrong numbers without any error for
some layers (3D convolutions in PyTorch 2.15). WormNet uses only 2D layers (Conv2d, BatchNorm2d,
ReLU, max-pooling, bilinear upsampling), but Wriggle does not take that on trust: before it runs
or trains the network on a graphics processor, it runs the network on both the GPU and the CPU
and compares every layer (for training also every weight gradient). If anything differs by more
than 1e-3 (relative), it uses the CPU and says so. Set `WRIGGLE_DEVICE=cpu` to force the CPU.

Full test by hand (each layer, each gradient, and a 60-step training on both devices):
`.venv/bin/python tools/mps_check.py` from the Wriggle folder, or
`/Applications/Wriggle.app/Contents/MacOS/Wriggle --devcheck` for the installed app.

On macOS Wriggle also sets `KMP_DUPLICATE_LIB_OK=TRUE` (unless you set it yourself) before
PyTorch loads: pip's PyTorch brings its own OpenMP library, and next to conda's this otherwise
stops the program with "OMP: Error #15".

## Tracking without the window, and on several cores

**In the app:** "Re-track on all cores…" (group 3) tracks the whole video again in pieces that run side by side on as many processor cores as you allow, with the network that is loaded. It needs a video that is already tracked to the end (a rough first track is enough). Finished pieces are kept, so after "Stop" the button continues with the rest, unless the project or the network has changed in between. At the end head and tail are set from your hand-checked frames, the project is saved, and the project as it was is kept as `…before_retrack.npz`. This is what part 3 of the Colab notebook does; on a computer with 6–8 cores expect roughly half an hour for a 5-minute video.

**From the command line:**

From the source folder:

```
python -m wormtrack.cli gili01_wormtrack.npz gili01.avi                       (one run, start to end)
python -m wormtrack.cli gili01_wormtrack.npz gili01.avi --jobs 5              (five pieces side by side)
python -m wormtrack.cli gili01_wormtrack.npz gili01.avi --networks wormnet.pt (choose the network)
```

Without `--networks`, every `wormnet*.pt` in the current folder is used. `--jobs N` uses N cores: the video is cut into short pieces that are handed out as cores become free. It needs a project that is already tracked throughout (each piece starts from the existing fit at its first frame), and it reports whether the pieces join up. Finished pieces are kept, so if the run is stopped, the same command continues where it left off. A project that is not tracked yet is tracked on one core whatever `--jobs` says. On Colab this is part 3 of `Wriggle_Colab.ipynb`.

## Measures
| Column | Meaning |
|---|---|
| activity | how much the animal moves, from its outline alone: the share of the body outline (in %) that was not body one second earlier. 0 = lying still, 100 = moved away completely. Needs no fitted line and no tips, so it also holds where the tracking is poor. "Time active" is the share of time it is above 5 % |
| distance | distance moved so far: the path of the centre of the body outline, added up. Movements smaller than 3 % of the body length are ignored, so a worm that only trembles in place does not collect distance. From the outline alone. The summary gives the distance within the analysis range, per minute, and the net displacement from start to end |
| centre_x, centre_y | position of the centre of the body outline |
| length | centreline length |
| straightness | head-to-tail distance divided by body length: 1 = stretched out, 0 = ends together. Needs both tips, so it is plotted and summarised only where both are seen |
| compactness | 1 − (spread of the body about its own centre) / (spread of a straight body of the same length): 0 = stretched out, higher = more balled up. Uses the whole body, so it is less sensitive to a misplaced tip |
| coiling | all bends along the body added up, in full turns: 0 = straight, 0.5 = a U, 1 = one closed loop, 2 = a double coil |
| head_angle / tail_angle | angle of the head (front 8 %) / tail (last 8 %) relative to the body axis (16 %→50 % of the body). The bends of the body in between decide which way round it is counted, so a head curled right back reads more than 180° |
| head_bend / tail_bend | angle between the end segment and the next 8 % (local bend) |
| head_speed / tail_speed | speed of the tip in the dish |
| head_rel_speed / tail_rel_speed | tip speed relative to the neck (16 %), i.e. with whole-body motion removed |
| centroid_speed | speed of the body centre |
| head_hidden / tail_hidden | 1 = the tip is not seen (not a free tip of the silhouette and not found by the network); its position is then only where the model stopped, so it is left out of the summary medians |
| sweeps/min | head or tail swings larger than 20° |
| head_exploration | 1 = the frame is in a stretch of head exploration (body still, head moving; found automatically, can be changed by hand) |
| dist_from_dish_centre_frac | distance of the body centre from the dish centre: 0 = centre, 1 = the inner wall (beyond 1 = on the wall) |
| ring_of_N | which of the N rings the body centre is in (1 = centre) |
| in_central_area | 1 = the body centre is in the central area |

Speeds are smoothed over 0.2 s (positions), plots over 0.5 s.

## Limits
Silhouette-based: in a tight knot, the route of the body through the knot is a best
guess. Check the overlay there before using the numbers.

## Making a release

The installers are built by GitHub Actions (`.github/workflows/build-installers.yml`) on Windows, macOS Apple silicon and macOS Intel. Each build runs the self-test from source, builds the app, runs the self-test again inside the built app, packages it, installs the package and runs the self-test a third time in the installed copy. A release is only published if all three systems pass.

- **Release:** push a tag such as `v1.0.0` (GitHub Desktop: Repository → Create tag… on the History tab, then Push), **or** on GitHub open Actions → Build installers → Run workflow and type `1.0.0` into the version box. That creates the tag and the release with the three files.
- **Test only:** Actions → Build installers → Run workflow with the version box empty. It builds and tests, and the installers can be downloaded from the run's Artifacts, but nothing is released.

The version shown in About comes from the tag. To rebuild the same pieces by hand:

```
pip install -r requirements-build.txt
pyinstaller --noconfirm Wriggle.spec
python tools/make_icon.py            (redraws the icon files)
python tools/make_screenshots.py     (redraws docs/screenshots from the synthetic video)
```

## Licence

MIT, © Gergely Szarka. See `LICENSE`.
