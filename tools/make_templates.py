"""Draw A-Z in real fonts and save one image strip per font.

A web browser (Microsoft Edge) draws the letters, OpenCV cuts the picture.
Run once: python tools/make_templates.py. The application only reads the PNGs.
"""
import subprocess
import tempfile
from pathlib import Path

import cv2 as cv

EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
ROOT = Path(__file__).resolve().parent.parent
SIZE = 64  # one letter box in pixels
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# name: (CSS font family, weight)
TEMPLATE_FONTS = {
    "arial": ("Arial", 400),
    "arial_bold": ("Arial", 700),
    "verdana_bold": ("Verdana", 700),
    "calibri_bold": ("Calibri", 700),
    "times_bold": ("Times New Roman", 700),
    "courier_bold": ("Courier New", 700),
    "gothic_bold": ("Yu Gothic", 700),  # R with a steep leg, like Helvetica
}
# never used as templates: the reader is tested on them
TEST_FONTS = {
    "tahoma_bold": ("Tahoma", 700),
    "segoe": ("Segoe UI", 400),
    "trebuchet_bold": ("Trebuchet MS", 700),
}


def draw_strip(family, weight, output):
    boxes = ""
    for letter in LETTERS:
        boxes += f"<div>{letter}</div>"
    page = f"""<html><body style="margin:0;background:white;width:{SIZE * 26}px">
<style>div{{float:left;width:{SIZE}px;height:{SIZE}px;line-height:{SIZE}px;
text-align:center;font:{weight} 46px '{family}';color:black}}</style>{boxes}</body></html>"""

    with tempfile.TemporaryDirectory() as folder:
        html_file = Path(folder) / "page.html"
        shot = Path(folder) / "shot.png"
        html_file.write_text(page, encoding="utf-8")
        subprocess.run([EDGE, "--headless", "--disable-gpu", "--hide-scrollbars",
                        "--force-device-scale-factor=1", f"--screenshot={shot}",
                        f"--window-size={SIZE * 26},300", html_file.as_uri()],
                       check=True, capture_output=True)
        image = cv.imread(str(shot), cv.IMREAD_GRAYSCALE)
    cv.imwrite(str(output), image[:SIZE, :SIZE * 26])
    print("saved", output.name)


def main():
    for folder, fonts in [("templates", TEMPLATE_FONTS), ("test_fonts", TEST_FONTS)]:
        for name, (family, weight) in fonts.items():
            draw_strip(family, weight, ROOT / "data" / folder / f"{name}.png")


if __name__ == "__main__":
    main()
