# Real-Time AR Word Search Solver

Computer vision mini project: the camera looks at a printed word search and the
found words are drawn on the sheet. Classical computer vision only (Python,
OpenCV, NumPy).

## Run

    demo.bat                                  solves an example picture, no camera
    run.bat                                   camera
    run.bat data\sheets\space_14x14.png --words data\sheets\space_14x14_words.txt
    run.bat data\videos\animals_then_school.avi --words data\sheets\animals_8x8_words.txt
                                              (first: python tools/make_sheets.py)
    run.bat data\sheets\wasla_10x10.png --wasla --words data\sheets\wasla_10x10_words.txt

Or without the script:

    pip install -r requirements.txt
    python -m ar_wordsearch --source 0 --words words.txt
    python -m pytest

Options: `--source` camera number, video, image or folder; `--words`; `--mirror`;
`--debug`; `--wasla` (bonus: words may turn).

Keys: `q`/`Esc` quit, `space` pause, `s` snapshot (clean frame, solved picture
and JSON in `snapshots/`), `r` reset, `d` debug, `v` view, `g` flat grid,
`n` next path (with `--wasla`).

## Files

| Task | File in `ar_wordsearch/` | Job |
|------|------|-----|
| A | `video.py` | camera/video input, timing, filtering |
| B | `grid.py` | find the grid and flatten it |
| C | `letters.py` | read the letters |
| D | `search.py` | find the words and which way is up |
| E | `tracking.py` | follow the sheet between frames |
| F | `overlay.py` | draw the solution on the video |
| B2 | `paths.py` | words that turn |
| B | `lattice.py` | find a grid that has no outline |

`__main__.py` connects them.

## Tools and experiments

    python tools/make_sheets.py                 new sheets and the test video
    python -m experiments.evaluate_letters      letter accuracy
    python -m experiments.compare_preprocessing filters and thresholds
    python -m experiments.robustness            distance, tilt, rotation, speed
    python -m experiments.simulate_camera       hand held camera: shake, blur, a hand

The numbers are written to `results/`.

All run commands (Arabic): [RUN.md](RUN.md)
