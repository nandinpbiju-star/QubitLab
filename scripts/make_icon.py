"""Generates qubitlab.ico: a Bloch sphere with a sharp state-vector arrow."""

from pathlib import Path
import math
from PIL import Image, ImageDraw

S = 1024  # draw large, then downsample for smooth edges


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def make():
    # background: rounded square with a vertical navy gradient
    bg = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    grad = Image.new("RGBA", (S, S))
    gd = ImageDraw.Draw(grad)
    for y in range(S):
        gd.line([(0, y), (S, y)], fill=lerp((10, 22, 52), (28, 58, 140), y / S) + (255,))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.22), fill=255)
    bg.paste(grad, (0, 0), mask)

    layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy, R = S // 2, S // 2, int(S * 0.36)
    w = int(S * 0.020)
    ice = (205, 225, 255, 240)

    # sphere outline, equator and a meridian
    d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=ice, width=w)
    d.ellipse([cx - R, cy - R * 0.30, cx + R, cy + R * 0.30], outline=(150, 185, 245, 210), width=w)
    d.ellipse([cx - R * 0.32, cy - R, cx + R * 0.32, cy + R], outline=(150, 185, 245, 160), width=int(w * 0.8))
    d.line([(cx, cy - R * 1.10), (cx, cy + R * 1.10)], fill=(150, 185, 245, 150), width=int(w * 0.8))

    # state vector: thin shaft and a sharp, narrow arrow head
    ang = math.radians(-48)
    ux, uy = math.cos(ang), math.sin(ang)
    tip = (cx + R * 0.98 * ux, cy + R * 0.98 * uy)
    hl, hw = S * 0.13, S * 0.034            # head length / half-width
    base = (tip[0] - ux * hl, tip[1] - uy * hl)
    nx, ny = -uy, ux
    d.line([(cx, cy), base], fill=(255, 112, 82, 255), width=int(w * 1.6))
    d.polygon([tip, (base[0] + nx * hw, base[1] + ny * hw), (base[0] - nx * hw, base[1] - ny * hw)],
              fill=(255, 112, 82, 255))
    d.ellipse([cx - w * 1.6, cy - w * 1.6, cx + w * 1.6, cy + w * 1.6], fill=(255, 255, 255, 255))

    img = Image.alpha_composite(bg, layer)
    return img


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parents[1] / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    big = make()
    sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (24, 24), (16, 16)]
    big.resize((256, 256), Image.LANCZOS).save(out_dir / "qubitlab.ico", format="ICO", sizes=sizes)
    big.resize((512, 512), Image.LANCZOS).save(out_dir / "qubitlab_preview.png")
    print(f"Wrote {out_dir / 'qubitlab.ico'}")
