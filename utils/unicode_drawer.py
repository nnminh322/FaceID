# utils/unicode_drawer.py
import os, glob, cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

class UnicodeDrawer:
    def __init__(self, font_path: str | None, size: int = 22):
        self.size = int(size)
        self.font = self._load_font(font_path, self.size)

    def _load_font(self, font_path, size):
        cands = []
        if font_path and os.path.exists(font_path):
            cands.append(font_path)
        cands += [
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\tahoma.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\verdana.ttf",
        ]
        cands += glob.glob("fonts/*.ttf") + glob.glob("fonts/**/*.ttf", recursive=True)
        for p in cands:
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
        print("[UI] WARNING: Không tìm thấy font Unicode phù hợp. Sẽ dùng default.")
        return ImageFont.load_default()

    @staticmethod
    def _bgr2rgb(c):  # (B,G,R) -> (R,G,B)
        return (c[2], c[1], c[0])

    def draw(self, img_bgr, text, xy, color_bgr=(0,255,0)):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(img_rgb)
        draw = ImageDraw.Draw(pil_im)
        draw.text(xy, text, font=self.font, fill=self._bgr2rgb(color_bgr))
        return cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)

    def draw_block_right(self, img_bgr, lines, top_right_xy, header_color=(0,255,0),
                         line_color=(0,255,255), pad=10, gap=6, with_panel=True, panel_alpha=0.25):
        if not lines: return img_bgr
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(img_rgb)
        draw = ImageDraw.Draw(pil_im)

        widths, heights = [], []
        for t in lines:
            bbox = draw.textbbox((0,0), t, font=self.font)
            widths.append(bbox[2]-bbox[0]); heights.append(bbox[3]-bbox[1])
        line_h = max(heights) if heights else self.size
        block_w = max(widths)+pad*2
        block_h = len(lines)*line_h + (len(lines)-1)*gap + pad*2

        W,H = pil_im.size
        x_right, y_top = top_right_xy
        x_left = max(0, x_right - block_w)
        y = max(0, y_top)

        if with_panel:
            from PIL import Image as _Image
            panel = _Image.new("RGBA", (block_w, block_h), (0,0,0,int(255*panel_alpha)))
            pil_im = pil_im.convert("RGBA")
            pil_im.alpha_composite(panel, dest=(x_left, y))
            draw = ImageDraw.Draw(pil_im)

        y_text = y + pad
        for i, t in enumerate(lines):
            color = header_color if i == 0 else line_color
            tw = draw.textbbox((0,0), t, font=self.font)[2]
            draw.text((x_left + block_w - pad - tw, y_text), t, font=self.font, fill=color)
            y_text += line_h + gap

        if pil_im.mode != "RGB":
            pil_im = pil_im.convert("RGB")
        return cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
