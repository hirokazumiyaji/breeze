"""Writes small pictures and, with Pillow 12.3, their pixels as Muse should see them."""

import base64
import random

from PIL import Image

random.seed(28)


def noise(mode, width, height):
    return Image.frombytes(mode, (width, height), random.randbytes(width * height * len(mode)))


for name, picture, tokens in [
    ("tall.png", noise("RGB", 33, 50), (1, 2)),
    ("wide.jpg", noise("RGB", 50, 33), (2, 1)),
    ("clear.png", noise("RGBA", 20, 20), (1, 1)),
]:
    picture.save(name)
    picture = Image.open(name).convert("RGBA")
    white = Image.new("RGBA", picture.size, "white")
    picture = Image.alpha_composite(white, picture).convert("RGB")
    size = [28 * side for side in tokens]
    with open(name + ".rgb", "wb") as pixels:
        pixels.write(picture.resize(size, Image.Resampling.LANCZOS).tobytes())

Image.new("1", (8001, 1)).save("long.png")

# Every square is a token.
for name, rows in [("board.png", ["#..", ".##"]), ("post.png", [".", "#", "."])]:
    squares = [255 * (square == ".") for row in rows for square in row]
    board = Image.frombytes("L", (len(rows[0]), len(rows)), bytes(squares))
    board = board.resize([28 * side for side in board.size], Image.Resampling.NEAREST)
    board.save(name)
    with open(name, "rb") as file, open(name + ".base64", "wb") as text:
        text.write(base64.b64encode(file.read()))
