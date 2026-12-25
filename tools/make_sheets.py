"""Make new word search sheets and test videos, different from the given examples.

Run: python tools/make_sheets.py
Sheets go to data/sheets/ (they can be printed), videos to data/videos/.
The letters come from the fonts in data/test_fonts, which the reader never
uses as templates, so these are honest tests.
"""
import random
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHEETS = ROOT / "data" / "sheets"
VIDEOS = ROOT / "data" / "videos"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CELL = 64
MARGIN = 90          # white paper left and right of the frame
TOP = 160            # room for the title
DIRECTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]

# name: (rows, cols, font, words hidden in the grid, words that are absent)
SHEET_LIST = {
    "animals_8x8": (8, 8, "tahoma_bold", ["TIGER", "ZEBRA", "HORSE", "PANDA", "LION"], ["WHALE"]),
    "school_10x12": (10, 12, "segoe", ["TEACHER", "PENCIL", "BOARD", "LESSON", "EXAM", "PAPER"], ["GUITAR"]),
    "space_14x14": (14, 14, "trebuchet_bold", ["PLANET", "COMET", "ORBIT", "ROCKET", "GALAXY",
                                               "SATURN", "METEOR"], ["JUPITER"]),
    "food_16x16": (16, 16, "tahoma_bold", ["BANANA", "ORANGE", "CHEESE", "BUTTER", "TOMATO",
                                           "PEPPER", "YOGURT", "OLIVE"], ["MANGO"]),
}
# words that turn (bonus B2)
WASLA_SHEET = ("wasla_10x10", 10, 10, "segoe", ["CAMERA", "DAMASCUS", "PYTHON", "VISION", "FILTER"], ["ROBOT"])


def empty_grid(rows, cols):
    matrix = []
    for row in range(rows):
        matrix.append([""] * cols)
    return matrix


def place_straight(matrix, word, rng):
    """Write the word on a straight line. Crossing is allowed on equal letters."""
    rows = len(matrix)
    cols = len(matrix[0])
    for attempt in range(2000):
        row = rng.randrange(rows)
        col = rng.randrange(cols)
        row_step, col_step = rng.choice(DIRECTIONS)
        fits = True
        for i in range(len(word)):
            r = row + row_step * i
            c = col + col_step * i
            if not (0 <= r < rows and 0 <= c < cols) or matrix[r][c] not in ["", word[i]]:
                fits = False
                break
        if fits:
            for i in range(len(word)):
                matrix[row + row_step * i][col + col_step * i] = word[i]
            return
    raise ValueError(f"no room for {word}")


def place_turning(matrix, word, rng):
    """Write the word as a random walk over empty neighbour cells."""
    rows = len(matrix)
    cols = len(matrix[0])
    for attempt in range(5000):
        row = rng.randrange(rows)
        col = rng.randrange(cols)
        path = []
        while len(path) < len(word) and matrix[row][col] == "" and (row, col) not in path:
            path.append((row, col))
            row_step, col_step = rng.choice(DIRECTIONS)
            row = min(max(row + row_step, 0), rows - 1)
            col = min(max(col + col_step, 0), cols - 1)
        if len(path) == len(word):
            for i in range(len(word)):
                r, c = path[i]
                matrix[r][c] = word[i]
            return
    raise ValueError(f"no room for {word}")


def fill_rest(matrix, rng):
    for row in matrix:
        for col in range(len(row)):
            if row[col] == "":
                row[col] = rng.choice(LETTERS)


def draw_page(matrix, font, words, title):
    """A white page: title, framed grid, word list."""
    rows = len(matrix)
    cols = len(matrix[0])
    strip = cv.imread(str(ROOT / "data" / "test_fonts" / f"{font}.png"), cv.IMREAD_GRAYSCALE)
    width = cols * CELL + 2 * MARGIN
    height = rows * CELL + TOP + 60 + 45 * ((len(words) + 2) // 3)
    page = np.full((height, width), 252, np.uint8)
    cv.putText(page, title, (MARGIN, 100), cv.FONT_HERSHEY_DUPLEX, 1.6, 20, 3, cv.LINE_AA)
    cv.rectangle(page, (MARGIN - 6, TOP - 6), (MARGIN + cols * CELL + 5, TOP + rows * CELL + 5), 10, 8)
    for row in range(rows):
        for col in range(cols):
            i = LETTERS.index(matrix[row][col])
            top = TOP + row * CELL
            left = MARGIN + col * CELL
            page[top:top + CELL, left:left + CELL] = np.minimum(
                page[top:top + CELL, left:left + CELL], strip[:, i * 64:(i + 1) * 64])
    for n in range(len(words)):
        x = MARGIN + (n % 3) * (cols * CELL // 3)
        y = TOP + rows * CELL + 55 + (n // 3) * 45
        cv.putText(page, words[n], (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.8, 40, 2, cv.LINE_AA)
    return cv.cvtColor(page, cv.COLOR_GRAY2BGR)


def make_sheet(name, rows, cols, font, hidden, absent, turning, seed):
    rng = random.Random(seed)  # the same sheets on every run
    matrix = empty_grid(rows, cols)
    for word in sorted(hidden, key=len, reverse=True):  # long words first
        if turning:
            place_turning(matrix, word, rng)
        else:
            place_straight(matrix, word, rng)
    fill_rest(matrix, rng)
    words = hidden + absent
    title = name.split("_")[0].upper() + " SEARCH"
    cv.imwrite(str(SHEETS / f"{name}.png"), draw_page(matrix, font, words, title))
    (SHEETS / f"{name}_words.txt").write_text("\n".join(words) + "\n")
    lines = []
    for row in matrix:
        lines.append("".join(row))
    (SHEETS / f"{name}_letters.txt").write_text("\n".join(lines) + "\n")
    print("sheet", name)


def camera_view(page, angle, height, shift_x, shift_y, tilt):
    """The page lying on a table, seen by a 1280x720 camera."""
    page_height, page_width = page.shape[:2]
    center = np.array([[1, 0, -page_width / 2], [0, 1, -page_height / 2], [0, 0, 1]])
    turn = np.eye(3)
    turn[:2] = cv.getRotationMatrix2D((0, 0), angle, height / page_height)
    lean = np.array([[1, 0, 0], [0, 1, 0], [tilt, tilt / 2, 1]])
    place = np.array([[1, 0, 640 + shift_x], [0, 1, 360 + shift_y], [0, 0, 1]])
    M = place @ lean @ turn @ center
    return cv.warpPerspective(page, M, (1280, 720), borderValue=(95, 120, 145))


def make_video(name, first_page, second_page):
    """20 seconds: hold, move and turn, a hand, sheet away, back, another sheet."""
    rng = np.random.default_rng(0)
    writer = cv.VideoWriter(str(VIDEOS / f"{name}.avi"), cv.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
    for i in range(600):
        angle = 8
        shift_x = 0
        if 90 <= i < 240:  # move and turn
            angle = 8 + (i - 90) * 0.6
            shift_x = 180 * np.sin((i - 90) / 150 * np.pi)
        elif i >= 240:
            angle = 98
        frame = camera_view(first_page, angle, 640, shift_x, 0, 0.00012)
        if 270 <= i < 360:  # a hand passes over the sheet
            x = int(250 + (i - 270) * 9)
            cv.ellipse(frame, (x, 300), (95, 65), 25, 0, 360, (110, 150, 200), -1)
        if 390 <= i < 450:  # the sheet is taken away
            frame[:] = (95, 120, 145)
        if i >= 510:        # another sheet
            frame = camera_view(second_page, -15, 650, 0, 0, 0.0001)
        noise = rng.normal(0, 3, frame.shape)
        writer.write(np.clip(frame + noise, 0, 255).astype(np.uint8))
    writer.release()
    print("video", name)


def main():
    SHEETS.mkdir(parents=True, exist_ok=True)
    VIDEOS.mkdir(parents=True, exist_ok=True)
    seed = 1
    for name, (rows, cols, font, hidden, absent) in SHEET_LIST.items():
        make_sheet(name, rows, cols, font, hidden, absent, False, seed)
        seed += 1
    name, rows, cols, font, hidden, absent = WASLA_SHEET
    make_sheet(name, rows, cols, font, hidden, absent, True, seed)

    animals = cv.imread(str(SHEETS / "animals_8x8.png"))
    school = cv.imread(str(SHEETS / "school_10x12.png"))
    make_video("animals_then_school", animals, school)


if __name__ == "__main__":
    main()
