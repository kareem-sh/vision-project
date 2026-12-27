"""Task C: read the letter of every cell with template matching."""
from pathlib import Path

import cv2 as cv
import numpy as np

from . import video

TEMPLATE_FOLDER = Path(__file__).resolve().parent.parent / "data" / "templates"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BOX = 64            # side of one letter in a template strip, same as a grid cell
SIZE = 32           # side of the normalized letter picture
LETTER_SIZE = 28    # longest side of the letter inside that picture
BORDER = 4          # pixels cut from every side of a cell
CLOSE = 0.05        # two scores this near are a tie
SHAPE_WEIGHT = 0.1  # how much the second feature counts in a tie

_template_letters = []  # the letter of every template, filled by load_templates
_template_rows = []     # every template as one prepared row of numbers
_matrix = []            # those rows stacked into one matrix
_shapes = {}        # letter -> average shape features of its templates


def normalize_letter(cell):
    """The letter of a gray cell as a SIZE x SIZE picture (white ink), or None."""
    inside = cell[BORDER:cell.shape[0] - BORDER, BORDER:cell.shape[1] - BORDER]
    if inside.std() < 10:  # flat cell: there is no ink to separate
        return None
    binary = video.binarize_otsu(inside)

    # the letter is the biggest connected blob that does not touch the edge
    count, labels, stats, centers = cv.connectedComponentsWithStats(binary)
    best = None
    best_area = 0
    for i in range(1, count):  # 0 is the background
        x, y, w, h, area = stats[i]
        touches_edge = x == 0 or y == 0 or x + w == binary.shape[1] or y + h == binary.shape[0]
        is_line = touches_edge and (w < 4 or h < 4)  # a piece of the frame
        # a square drawn around the letter: very wide and tall, but almost empty
        is_box = w > 0.75 * binary.shape[1] and h > 0.75 * binary.shape[0] and area < 0.35 * w * h
        if area > best_area and not is_line and not is_box:
            best = i
            best_area = area
    if best is None or best_area < 15:
        return None

    x, y, w, h, area = stats[best]
    letter = np.where(labels[y:y + h, x:x + w] == best, 255, 0).astype(np.uint8)

    # same size for every letter, keeping width/height so that I stays thin
    scale = LETTER_SIZE / max(w, h)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    letter = cv.resize(letter, (new_w, new_h), interpolation=cv.INTER_AREA)
    picture = np.zeros((SIZE, SIZE), np.uint8)
    top = (SIZE - new_h) // 2
    left = (SIZE - new_w) // 2
    picture[top:top + new_h, left:left + new_w] = letter
    return cv.GaussianBlur(picture, (3, 3), 0)  # forgives a 1 pixel shift


def count_holes(ink):
    """Closed background areas inside the letter: O has 1, B has 2, C has 0."""
    contours, hierarchy = cv.findContours(ink, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    holes = 0
    for info in hierarchy[0]:
        has_parent = info[3] != -1
        if has_parent:
            holes += 1
    return holes


def shape_features(picture):
    """Second feature for similar letters, every value between 0 and 1."""
    ink = np.where(picture > 127, 255, 0).astype(np.uint8)
    x, y, w, h = cv.boundingRect(ink)
    letter = ink[y:y + h, x:x + w] > 0
    left_side = letter[:, :max(1, w // 5)].mean()             # D, L: straight left side
    bottom_right = letter[h // 2:, w // 2:].mean()            # Q has a tail here
    bottom_width = letter[-max(1, h // 8):].any(axis=0).mean()  # U wide, V narrow
    holes = min(count_holes(ink), 2) / 2
    aspect = min(w / h, 1.0)                                  # I thin, L wider
    return np.array([holes, aspect, left_side, bottom_right, bottom_width])


def as_unit_vector(picture):
    """A picture as a list of numbers with mean 0 and length 1.

    The dot product of two of these is exactly what cv.matchTemplate returns
    with TM_CCOEFF_NORMED for two pictures of the same size.
    """
    values = picture.astype(np.float32).ravel()
    values = values - values.mean()
    length = np.linalg.norm(values)
    if length == 0:
        return values
    return values / length


def load_templates(folder=TEMPLATE_FOLDER):
    """Cut every font strip into 26 normalized letters. Done once."""
    if len(_template_letters) > 0:
        return
    features = {}
    for path in sorted(Path(folder).glob("*.png")):
        strip = video.read_image(path, cv.IMREAD_GRAYSCALE)
        for i, letter in enumerate(LETTERS):
            picture = normalize_letter(strip[:, i * BOX:(i + 1) * BOX])
            _template_letters.append(letter)
            _template_rows.append(as_unit_vector(picture))
            features.setdefault(letter, []).append(shape_features(picture))
    if len(_template_letters) == 0:
        raise IOError(f"no letter templates in {folder}")
    for letter in features:
        _shapes[letter] = np.mean(features[letter], axis=0)
    _matrix.append(np.array(_template_rows))


def read_cell(cell):
    """The three best letters for a gray cell: [(letter, score), ...], best first."""
    load_templates()
    picture = normalize_letter(cell)
    if picture is None:
        return [("?", 0.0)]

    # one matrix product compares the cell with all templates at once
    all_scores = _matrix[0] @ as_unit_vector(picture)
    # templates are stored font by font, A to Z: one row per font, one column per letter
    best_fonts = all_scores.reshape(-1, len(LETTERS)).max(axis=0).tolist()
    scores = {}  # letter -> best score over its fonts
    for i in range(len(LETTERS)):
        scores[LETTERS[i]] = best_fonts[i]
    ranked = sorted(scores, key=scores.get, reverse=True)

    # tie: let the shape decide between the letters that are close to the best
    if scores[ranked[0]] - scores[ranked[1]] < CLOSE:
        shape = shape_features(picture)
        best_score = scores[ranked[0]]
        for letter in ranked[:3]:
            if best_score - scores[letter] < CLOSE:
                distance = np.abs(shape - _shapes[letter]).mean()
                scores[letter] = scores[letter] - SHAPE_WEIGHT * float(distance)
        ranked = sorted(scores, key=scores.get, reverse=True)

    result = []
    for letter in ranked[:3]:
        result.append((letter, scores[letter]))
    return result


def read_grid(found):
    """Read every cell of a Grid. Returns (letters, confidence, candidates)."""
    letters = []
    confidence = []
    candidates = []
    flat = found.warped
    if video.is_light_on_dark(flat):
        flat = 255 - flat  # the templates are dark on light
    for row in range(found.rows):
        letters.append([])
        confidence.append([])
        candidates.append([])
        for col in range(found.cols):
            top = row * BOX
            left = col * BOX
            best = read_cell(flat[top:top + BOX, left:left + BOX])
            letters[row].append(best[0][0])
            confidence[row].append(best[0][1])
            candidates[row].append(best)
    return letters, confidence, candidates
