# Project plan: AR Word Search Solver

[النسخة العربية](TASKS_AR.md)

| Task | File | Share | Status |
|------|------|-------|--------|
| A: video and preprocessing | `video.py` | 12% | ✅ DONE (live tests left) |
| B: grid detection and warp | `grid.py` | 18% | ✅ DONE (live tests left) |
| C: letter reading | `letters.py` | 18% | To do |
| D: word search | `search.py` | 10% | To do |
| E: tracking and stability | `tracking.py` | 20% | To do |
| F: overlay, integration, deliverables | `overlay.py` | 22% | To do |

The shares are our estimate of the effort, not from the project description.
A and B are T1 and T2, C and D are T3, E is T4, and F is T5 plus the deliverables.

---

## 1. How the code works now

```
run.bat
  └─ python -m ar_wordsearch --source X      (__main__.py)
        loop, for every frame:
          video.VideoSource.read()   <- frame from camera / video / image / folder
          apply_view()               <- color, otsu or adaptive view
          grid.detect_grid(frame)    <- Grid or None
          draw_grid()                <- red outline and green cell centers
          show()                     <- FPS and grid size on screen
          keys                       <- q, space, s, v, g
```

**`video.py`** holds the video source (`VideoSource`), the timing (`Timer`) and
the preprocessing functions (gray, filters, Otsu, adaptive, PSNR, motion blur).

**`grid.py`** returns a `Grid` object. It is **what every later task connects to**:

| Item | What it is | Used by |
|------|------------|---------|
| `rows`, `cols` | grid size | C, D |
| `warped` | flat gray grid, 64x64 per cell | C, E, F |
| `cell_image(row, col)` | image of one cell | C |
| `corners` | four corners in the frame, clockwise | E, F |
| `H`, `H_inv` | frame to flat, and back | F |
| `cell_center(row, col)` | cell center in the frame | F |
| `neighbors(row, col)` | the eight neighbours | bonus B2 |

> Note: `warped` can be rotated or upside down. Finding the right orientation is
> part of tasks C and D.

### Files

| File | Needed? |
|------|---------|
| `ar_wordsearch/` | the application itself |
| `__init__.py`, `__main__.py` | needed for `python -m ar_wordsearch` |
| `tests/` | yes, unit tests are a deliverable |
| `experiments/`, `results/` | yes, experiment numbers for the report |
| `README.md`, `requirements.txt`, `AI_LOG.md` | yes, deliverables |
| `words.txt` | the words to find |
| `data/examples/` | example images, used by the tests |
| `run.bat` | not required, a Windows shortcut |
| `.gitignore` | keeps temporary Python files out of git |
| `Examples.zip`, the PDF | the original files we were given |

---

## 2. What is done

### ✅ A: video and preprocessing
- One source for camera, video, image and folder.
- Live loop with FPS, time of each stage and keys.
- Gaussian, median and bilateral filters, Otsu against adaptive, PSNR, motion blur.
- Results in `results/preprocessing.json`.

**Still left:**
- Live camera test on a printed sheet, with different rotation, distance and light.
- Save about 10 snapshots (key `s`).
- Effect of each filter on **reading accuracy** (after C).

### ✅ B: grid detection and warp
1. Copy 640 pixels wide, then adaptive threshold and contours.
2. Keep convex four sided shapes, smallest first.
3. Accept the first one with 8 to 16 evenly spaced rows and columns.
4. Order the corners and refine them on the full frame with `cornerSubPix`.
5. Homography and 64x64 cells.

**Still left:**
- Live camera test.
- **Speed:** detection takes about 35 to 65 ms. On the example image (1280x960)
  we measured about 10.7 FPS, and 15 is required. Task E solves this.
- A grid that is very small in the frame is not found.

---

## 3. What is left

### Shared data between C, D and F

With this agreed, each person can work alone:

```python
letters[row][col]      # "A"
confidence[row][col]   # number, higher means more certain
candidates[row][col]   # [("O", 0.81), ("Q", 0.79), ("D", 0.60)]  three letters

result = {"word": "PIXEL", "found": True,
          "cells": [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)],
          "corrected": []}    # cells fixed by the tolerant search
```

### C: letter reading, `letters.py`
**Input:** `Grid`. **Output:** `letters`, `confidence`, `candidates`.

1. **Templates:** A to Z in at least four fonts, saved as PNG in `data/templates/`.
   You can type the letters in any editor, take a screenshot and cut them with
   OpenCV. At run time the app must need only OpenCV and NumPy.
2. **Clean the cell:** cut a few pixels off the edges, then `binarize_otsu` and
   `cv.connectedComponentsWithStats`, and keep the largest component.
3. **Same size:** cut the bounding box and center it in a 32x32 square, **keeping
   the aspect ratio**. A stretched `I` becomes a black square.
4. **Match:** `cv.matchTemplate` with `TM_CCOEFF_NORMED` (lab 6). Take the best
   score of each letter over its fonts, then the best three letters.
5. **Similar letters:** a second feature, only when first and second are close:
   - The number of holes alone does not separate O, Q and D: each has one.
   - Q has a tail at the bottom right, D has a straight vertical left side.
   - I and L: width over height. U and V: ink width at the bottom.
6. **Evaluation:** `experiments/evaluate_letters.py`. Type the correct letters of
   both examples by hand, write a confusion matrix as CSV and analyse 5 errors.

**Careful:** do not cut templates from the example images, you test on them.

### D: word search, `search.py`
**Input:** the letter matrix and the words. **It can start now** on a hand-typed matrix.

1. **Exact search:** from every cell, in the eight directions `(dr, dc)`.
2. **Special cases:** repeated word (take one), palindrome (the same cells
   backwards count once), crossing words.
3. **Tolerant search:** only when the word was not found. Allow one or two wrong
   letters, only if the cell has low confidence **and the needed letter is among
   its candidates**. Mark them in `corrected`.
4. **Orientation:** read the grid in four rotations (`np.rot90(grid.warped, k)`)
   and search each time. The rotation that finds most words is correct. Rotating
   the letter matrix is not enough, the letters themselves are turned.
5. **Update the Grid:** once `k` is known, add `rotate_grid(found, gray, k)` to `grid.py`:
   - `corners = np.roll(found.corners, -k, axis=0)`
   - swap `rows` and `cols` when `k` is odd
   - compute `warped` and `H` again with `flatten`

   Then `cell_center` stays correct for drawing. Test it on a **non-square** grid.

**Test:** `tests/test_search.py`, every direction, a missing word, a correction.

### E: tracking and stability, `tracking.py`
**Idea:** detection and reading are expensive, so they happen once. Tracking is
cheap, so it happens on every frame.

**States:** `SEARCH -> LOCK -> READ -> TRACK -> LOST -> SEARCH`

| State | What it does |
|-------|--------------|
| SEARCH | `detect_grid` |
| LOCK | wait until the corners stay still for a few frames |
| READ | reading (C) and search (D), with voting over frames |
| TRACK | follow the sheet without full detection |
| LOST | go back to SEARCH |

1. `cv.goodFeaturesToTrack` inside the grid (mask), then
   `cv.calcOpticalFlowPyrLK` between the previous and current frame.
2. `cv.findHomography(old, new, cv.RANSAC, 3)`, move the corners with
   `cv.perspectiveTransform` and compute a new `H` from them.
3. Detect again when points get few or the reprojection error grows. In a still
   scene full detection must run on 20% of the frames or fewer.
4. Do not read from a blurred frame (low variance of `cv.Laplacian`).
5. **Voting:** the most frequent letter of each cell. Search again only when the
   matrix changes.

**Careful:**
- `order_corners` starts at the top left of the **image**. Detecting a turned sheet
  again can change the first corner. Compare with the previous corners and rotate
  them to match.
- Many cells changing at once means a new sheet: read and orient again.

**Measure:** smallest cell in pixels still read correctly, largest tilt, FPS, and
the share of frames with full detection.

### F: overlay and integration, `overlay.py`
1. **Canvas** the size of the flat grid, one thick colored line per word from the
   first cell center to the last. Redraw only when the results change.
2. **Projection:** `cv.warpPerspective(canvas, H_inv, frame size)`, then blend
   semi-transparently with a mask.
3. **Status bar** on the video: found words in their colors, missing ones in
   another color, the state and FPS.
4. **Hand:** compare each cell with its image at reading time. A very different
   cell is covered, do not draw over it.
5. **`--mirror`:** `cv.flip` the frame **before detection**, mirrored letters
   cannot be read.
6. **Smoothing:** `smooth = 0.7 * old + 0.3 * new` on the corners.
7. **Debug mode** and a **reset** key in `__main__.py`.
8. Measure the reprojection error at the corners.

### Final deliverables
- [ ] Tests, `README.md`, `requirements.txt`
- [ ] PDF report of 3 to 5 pages, including each member's contribution
- [ ] 2 to 4 minute video, one continuous recording on a live camera
- [ ] Snapshots and measurement results as JSON or CSV
- [ ] `AI_LOG.md`

**Optional:** T6 (algorithms from scratch) and the bonuses (Arabic letters, turning words).

---

## 4. Order and splitting the work

- **C** is next.
- **D** can run in parallel, on a hand-typed matrix.
- **E** can start from the existing `Grid`.
- **F** can start from a hand-typed `result`.

The discussion is **individual**, so everyone must understand the whole project,
not only their own task.
