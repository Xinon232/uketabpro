"""Draw the UkeTabPro pixel-art ukulele (32x32) and export the app icon files.

    python scripts/make_icon.py

Writes src/uketabpro/assets/: icon-16/24/32/48/64/128/256.png and icon.ico (Windows).
The artwork is built from simple shapes on a 32x32 grid and scaled with nearest-neighbour, so it stays
crisp at every size.
"""

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "src" / "uketabpro" / "assets"

N = 32
OUTLINE = (52, 30, 16, 255)
WOOD_LIGHT = (238, 172, 92, 255)
WOOD = (211, 135, 58, 255)
WOOD_DARK = (163, 94, 38, 255)
NECK = (120, 70, 34, 255)
NECK_LIGHT = (146, 88, 44, 255)
HEAD = (92, 52, 24, 255)
FRET = (226, 222, 210, 255)
STRING = (226, 196, 150, 255)
HOLE = (40, 22, 10, 255)
HOLE_RIM = (120, 70, 34, 255)
BRIDGE = (70, 40, 18, 255)
TUNER = (205, 208, 214, 255)
SPARK = (255, 236, 160, 255)


def in_ellipse(x, y, cx, cy, rx, ry):
    return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0


def draw() -> Image.Image:
    px = {}

    def put(x, y, c):
        if 0 <= x < N and 0 <= y < N:
            px[(x, y)] = c

    # body: upper and lower bout (two ellipses give the figure-eight waist)
    for y in range(N):
        for x in range(N):
            upper = in_ellipse(x + 0.5, y + 0.5, 16, 17.5, 6.6, 5.2)
            lower = in_ellipse(x + 0.5, y + 0.5, 16, 24.6, 8.6, 5.6)
            if upper or lower:
                # light from the upper left: lighter on the left edge, darker on the right
                rel = (x + 0.5 - 16) / 8.6
                c = WOOD_LIGHT if rel < -0.45 else (WOOD_DARK if rel > 0.5 else WOOD)
                put(x, y, c)
    # neck (frets are drawn after the strings, so they sit on top)
    for y in range(5, 15):
        for x in range(14, 18):
            put(x, y, NECK_LIGHT if x == 14 else NECK)
    # headstock with tuners
    for y in range(1, 6):
        for x in range(13, 19):
            put(x, y, HEAD)
    for y in (2, 4):
        put(12, y, TUNER)
        put(19, y, TUNER)
    # sound hole with rim
    for y in range(N):
        for x in range(N):
            d = ((x + 0.5 - 16) ** 2 + (y + 0.5 - 19.5) ** 2) ** 0.5
            if d <= 2.6:
                put(x, y, HOLE)
            elif d <= 3.3 and (x, y) in px:
                put(x, y, HOLE_RIM)
    # bridge
    for x in range(12, 20):
        put(x, 26, BRIDGE)
    # strings from the nut over neck and body to the bridge (not over the sound hole)
    for x in (15, 16):
        for y in range(5, 26):
            if px.get((x, y)) not in (HOLE, HOLE_RIM):
                put(x, y, STRING)
    for y in (7, 9, 11, 13):
        for x in range(14, 18):
            put(x, y, FRET)
    for x in range(14, 18):  # nut
        put(x, 5, FRET)
    # a little highlight on the upper bout
    put(11, 15, SPARK)
    put(10, 16, SPARK)

    # outline: every empty pixel next to the instrument
    filled = set(px)
    for (x, y) in list(filled):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = (x + dx, y + dy)
            if q not in filled and 0 <= q[0] < N and 0 <= q[1] < N:
                px[q] = OUTLINE
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    for (x, y), c in px.items():
        img.putpixel((x, y), c)
    return img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    art = draw()
    sizes = [16, 24, 32, 48, 64, 128, 256]
    for s in sizes:
        art.resize((s, s), Image.NEAREST).save(OUT / f"icon-{s}.png")
    big = art.resize((256, 256), Image.NEAREST)
    big.save(OUT / "icon.ico", sizes=[(s, s) for s in sizes])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
