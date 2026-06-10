"""Generate synthetic sample inputs for trying the tool end to end."""

import os

import numpy as np
from PIL import Image

WHITE, ORANGE, BLACK, BG = (255, 255, 255), (232, 115, 44), (26, 26, 26), (240, 240, 240)


def disc(img, cy, cx, r, color):
    y, x = np.ogrid[: img.shape[0], : img.shape[1]]
    img[(y - cy) ** 2 + (x - cx) ** 2 <= r * r] = color


def main():
    out = os.path.join(os.path.dirname(__file__))
    size = 512
    img = np.empty((size, size, 3), dtype=np.uint8)
    img[...] = BG

    # donut with nested center dot (the classic bridge case)
    disc(img, 170, 170, 120, ORANGE)
    disc(img, 170, 170, 64, WHITE)
    disc(img, 170, 170, 24, BLACK)

    # concentric rings
    disc(img, 370, 360, 100, BLACK)
    disc(img, 370, 360, 78, WHITE)
    disc(img, 370, 360, 56, ORANGE)
    disc(img, 370, 360, 34, WHITE)
    disc(img, 370, 360, 14, BLACK)

    # a thin line (tests min-feature enforcement): 2px black slot
    img[40:44, 60:460] = BLACK

    Image.fromarray(img).save(os.path.join(out, "sample.png"))
    print("wrote", os.path.join(out, "sample.png"))


if __name__ == "__main__":
    main()
