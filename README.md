# Real-Time AR Word Search Solver

Fifth year mini project for the computer vision course: an AR word search that
finds the words inside a grid of letters.

Classical computer vision only (Python, OpenCV, NumPy).

## Run

    run.bat                                 (camera)
    run.bat data\examples\example_2.jpg    (image, folder or video)

Or without the script:

    conda activate base
    python -m ar_wordsearch --source 0 --words words.txt
    python -m pytest

Keys: `q` or `Esc` quit, `space` pause, `s` snapshot, `v` change view
(color, Otsu, adaptive), `g` flattened grid.

## One file per task (in `ar_wordsearch/`)

| Task | File | Job |
|------|------|-----|
| A | `video.py` | camera/video input, timing, filtering |
| B | `grid.py` | find the grid and flatten it |
| C | `letters.py` | read the letters |
| D | `search.py` | find the words |
| E | `tracking.py` | follow the sheet between frames |
| F | `overlay.py` | draw the solution on the video |

`__main__.py` connects them.
