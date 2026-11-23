"""Draw the Wriggle app icon: rounded navy tile with one bright wriggling worm.
Writes PNG 512/256, .ico and .icns into wormtrack/resources (or the folder given)."""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

S = 2048                       # supersampled canvas
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "wormtrack", "resources")
os.makedirs(OUT, exist_ok=True)

# --- tile with vertical gradient #101d3d -> #060b1a
top, bot = np.array([0x10, 0x1d, 0x3d]), np.array([0x06, 0x0b, 0x1a])
ramp = np.linspace(0, 1, S)[:, None, None]
grad = Image.fromarray(np.broadcast_to(top + (bot - top) * ramp, (S, S, 3)).astype(np.uint8))
mask = Image.new("L", (S, S), 0)
m, r = int(S * 0.04), int(S * 0.20)
ImageDraw.Draw(mask).rounded_rectangle([m, m, S - m, S - m], radius=r, fill=255)
tile = Image.new("RGBA", (S, S), (0, 0, 0, 0))
tile.paste(grad, (0, 0), mask)

# --- the worm: one and a half waves, tail (mint) at the left, head (rose) at the right
t = np.linspace(0, 1, 1200)
xs = S * (0.20 + 0.60 * t)
ys = S * (0.50 - 0.17 * np.sin(2 * np.pi * (1.5 * t + 0.02)) * (0.75 + 0.25 * t))
seg = np.hypot(np.diff(xs), np.diff(ys)); L = np.r_[0, np.cumsum(seg)]
u = np.linspace(0, L[-1], int(L[-1] / 2))
xs, ys, tt = np.interp(u, L, xs), np.interp(u, L, ys), u / L[-1]
MINT, ROSE = np.array([0x5c, 0xf0, 0xc0]), np.array([0xff, 0x5c, 0x93])


def stroke(img, width, alpha=255, lighten=0.0):
    d = ImageDraw.Draw(img)
    for x, y, a in zip(xs, ys, tt):
        w = width * (0.55 + 0.45 * min(1, a / 0.12)) / 2          # the tail tapers
        c = MINT + (ROSE - MINT) * a
        c = c + (255 - c) * lighten
        d.ellipse([x - w, y - w, x + w, y + w], fill=(int(c[0]), int(c[1]), int(c[2]), alpha))


glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
stroke(glow, S * 0.17)
glow = glow.filter(ImageFilter.GaussianBlur(S * 0.035))
glow.putalpha(glow.getchannel("A").point(lambda a: int(a * 0.45)))
tile = Image.alpha_composite(tile, glow)
stroke(tile, S * 0.125)
stroke(tile, S * 0.045, lighten=0.45)                              # highlight along the back
d = ImageDraw.Draw(tile)                                           # the head: a white dot
hx, hy, hr = xs[-1] - S * 0.008, ys[-1], S * 0.021
d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=(255, 255, 255, 255))
tile.putalpha(Image.fromarray(np.minimum(np.array(tile.getchannel("A")), np.array(mask))))

big = tile.resize((1024, 1024), Image.LANCZOS)
big.resize((512, 512), Image.LANCZOS).save(os.path.join(OUT, "icon_512.png"))
big.resize((256, 256), Image.LANCZOS).save(os.path.join(OUT, "icon_256.png"))
big.save(os.path.join(OUT, "icon.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
big.save(os.path.join(OUT, "icon.icns"))
print("icons written to", os.path.abspath(OUT))
