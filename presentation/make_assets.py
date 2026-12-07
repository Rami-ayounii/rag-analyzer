"""Extract the visual assets of the downloaded template for build_deck.js.

Reads the Canva template (.pptx), rebuilds its three backgrounds (base colour
plus blurred colour blobs at the template's opacity and position), and copies
the embedded Open Sauce fonts.

    python presentation/make_assets.py
"""
import io
import shutil
import sys
import zipfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
TEMPLATE = HERE / "template" / "White Blue and Grey Modern Startup Pitch Deck Presentation.pptx"
OUT = HERE / "assets"

W_IN, H_IN = 20.0, 11.25   # template slide size, inches
PX = 96                    # pixels per inch for the rendered backgrounds

# (media file, opacity, x, y, w, h in inches, clockwise rotation in degrees),
# copied from the template slides (cover, services and problem slides).
BACKGROUNDS = {
    "bg_light.png": ("D0D7DD", [("image1.png", 0.42, 9.08, -0.88, 13.99, 10.33, -32.95),
                                ("image2.png", 0.12, -1.60, -1.21, 6.58, 3.94, -177.66)]),
    "bg_light2.png": ("D0D7DD", [("image20.png", 0.24, 1.29, 2.44, 18.28, 11.83, 0),
                                 ("image1.png", 0.20, -4.0, -3.0, 12.0, 8.9, 25)]),
    "bg_dark.png": ("424242", [("image7.png", 0.21, 12.54, -4.42, 10.27, 11.55, 32.10),
                               ("image13.png", 0.11, -2.15, 6.74, 13.45, 5.62, 0)]),
}
FONTS = {"OpenSauce-Heavy.fntdata": "font20.fntdata", "OpenSauce-Light.fntdata": "font21.fntdata",
         "OpenSauce-Bold.fntdata": "font22.fntdata", "OpenSauce-Regular.fntdata": "font23.fntdata",
         "OpenSauce-SemiBold.fntdata": "font24.fntdata"}


def background(z, base, blobs):
    canvas = Image.new("RGBA", (int(W_IN * PX), int(H_IN * PX)), "#" + base)
    for name, alpha, x, y, w, h, rot in blobs:
        blob = Image.open(io.BytesIO(z.read(f"ppt/media/{name}"))).convert("RGBA")
        blob = blob.resize((int(w * PX), int(h * PX)), Image.LANCZOS)
        blob.putalpha(blob.getchannel("A").point(lambda v: int(v * alpha)))
        blob = blob.rotate(-rot, resample=Image.BICUBIC, expand=True)  # PowerPoint rotates clockwise
        cx, cy = (x + w / 2) * PX, (y + h / 2) * PX                    # rotation keeps the centre
        layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        layer.paste(blob, (int(cx - blob.width / 2), int(cy - blob.height / 2)))  # no mask: keeps colour
        canvas = Image.alpha_composite(canvas, layer)
    return canvas.convert("RGB")


def main():
    if not TEMPLATE.exists():
        sys.exit(f"template not found: {TEMPLATE}")
    OUT.mkdir(exist_ok=True)
    (OUT / "fonts").mkdir(exist_ok=True)
    with zipfile.ZipFile(TEMPLATE) as z:
        for out, (base, blobs) in BACKGROUNDS.items():
            background(z, base, blobs).save(OUT / out, optimize=True)
        for out, name in FONTS.items():
            with z.open(f"ppt/fonts/{name}") as src, open(OUT / "fonts" / out, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print("assets written to", OUT)


if __name__ == "__main__":
    main()
