"""The live window: camera with a skeleton on the left, the last kick's stats and notes on the right.

Display only. It draws on a copy of the picture, after the pose model has already read the original.
Left leg is blue and right leg is red everywhere, like the two sides in a taekwondo match.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import stats as kick_stats

W, H = 1280, 720
CAMERA_MAX = 560            # widest the camera picture may be; the panel needs the rest
BACK, LINE = (17, 20, 27), (48, 54, 66)
TEXT, SOFT = (242, 244, 248), (152, 161, 177)
LEG = dict(left=(92, 160, 255), right=(255, 98, 88))
NOTE = (255, 208, 92)
FONTS = ('/System/Library/Fonts/HelveticaNeue.ttc', 'C:/Windows/Fonts/segoeui.ttf',
         '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
BOLD = {'/System/Library/Fonts/HelveticaNeue.ttc': 1, 'C:/Windows/Fonts/segoeui.ttf': 'C:/Windows/Fonts/segoeuib.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf': '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'}
_fonts = {}

BODY = ((11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16))
LEGS = dict(left=((23, 25), (25, 27), (27, 29), (29, 31), (27, 31)),
            right=((24, 26), (26, 28), (28, 30), (30, 32), (28, 32)))


def font(size, bold=False):
    if (size, bold) not in _fonts:
        made = None
        for path in FONTS:
            if Path(path).is_file():
                pick = BOLD[path] if bold else 0
                try:
                    made = (ImageFont.truetype(pick, size) if isinstance(pick, str)
                            else ImageFont.truetype(path, size, index=pick))
                    break
                except OSError:
                    continue
        _fonts[size, bold] = made or ImageFont.load_default(size)
    return _fonts[size, bold]


def camera(frame, image, vis):
    """Mirrored camera picture, 720 tall, with the tracked points drawn on it."""
    h, w = frame.shape[:2]
    scale = min(H / h, CAMERA_MAX / w)
    size = (round(w * scale), round(h * scale))
    view = cv2.flip(cv2.resize(frame, size), 1)

    def spot(j):
        if not np.isfinite(image[j]).all() or not vis[j] >= kick_stats.SEEN:
            return None
        return round(size[0] - 1 - image[j, 0] * scale), round(image[j, 1] * scale)
    for color, bones, thick in ((TEXT, BODY, 2), (LEG['left'], LEGS['left'], 4), (LEG['right'], LEGS['right'], 4)):
        for a, b in bones:
            p, q = spot(a), spot(b)
            if p and q:
                cv2.line(view, p, q, color[::-1], thick, cv2.LINE_AA)
                for point in (p, q):
                    cv2.circle(view, point, thick, color[::-1], -1, cv2.LINE_AA)
    out = np.full((H, size[0], 3), BACK[::-1], np.uint8)
    top = (H - size[1]) // 2
    out[top:top + size[1]] = view
    return out


def wrap(draw, text, face, width):
    out = ['']
    for word in text.split():
        longer = f'{out[-1]} {word}'.strip()
        if out[-1] and draw.textlength(longer, font=face) > width:
            out.append(word)
        else:
            out[-1] = longer
    return out


def panel(width, card, count, status):
    img = Image.new('RGB', (width, H), BACK)
    d = ImageDraw.Draw(img)
    x, right = 36, width - 36
    d.text((x, 28), 'Kicklytics', font=font(22, True), fill=TEXT)
    d.text((right, 30), status, font=font(19), fill=SOFT if status == 'Ready' else NOTE, anchor='ra')

    if card is None:
        d.text((x, 214), 'Throw a kick', font=font(68, True), fill=TEXT)
        d.text((x, 306), 'Front, side, roundhouse or hook. Left or right leg.', font=font(23), fill=SOFT)
    else:
        m = card['measures']
        d.text((x, 78), card['kind'].capitalize(), font=font(84, True), fill=TEXT)
        d.text((x + 3, 180), f"{card['leg'].capitalize()} leg", font=font(32, True), fill=LEG[card['leg']])

        def stat(left, y, label, value, detail):
            d.text((left, y), label, font=font(18), fill=SOFT)
            if value is None:
                d.text((left, y + 27), 'Not clear', font=font(32), fill=SOFT)
                return
            d.text((left, y + 22), value, font=font(38, True), fill=TEXT)
            d.text((left, y + 69), detail, font=font(18), fill=SOFT)

        d.line((x, 236, right, 236), fill=LINE, width=1)
        d.text((x, 250), 'Knee angle', font=font(18), fill=SOFT)
        third = (right - x) // 3
        for n, (key, label) in enumerate((('bent', 'knee lift'), ('reach', 'full reach'), ('back', 'pull back'))):
            v, at = m[key], x + n * third
            if v is None:
                d.text((at, 278), 'Not clear', font=font(32), fill=SOFT)
            else:
                d.text((at, 272), f'{5 * round(v / 5)}°', font=font(38, True), fill=TEXT)
            d.text((at, 319), label, font=font(18), fill=SOFT)
        words = kick_stats.height_words(m)
        d.line((x, 354, right, 354), fill=LINE, width=1)
        stat(x, 368, 'Kick height', words and words.capitalize(), f"{m['height']}% of hip height")
        d.line((x, 472, right, 472), fill=LINE, width=1)
        parts = ('' if m['rise_s'] is None else f"{m['rise_s']:.1f} s out, {m['return_s']:.1f} s back")
        stat(x + (right - x) * 50 // 100, 368, 'Time', m['total_s'] and f"{m['total_s']:.1f} s", parts)
        stat(x + (right - x) * 78 // 100, 368, 'Foot speed', m['speed'] and f"{m['speed']:.1f}", 'torso lengths/s')

        y = 490
        for note in card['notes']:
            for part in wrap(d, note, font(25), right - x):
                d.text((x, y), part, font=font(25), fill=NOTE)
                y += 32
            y += 6

    d.line((x, 624, right, 624), fill=LINE, width=1)
    step = (right - x) // 4
    for n, (kind, legs) in enumerate(count.items()):
        at = x + n * step
        d.text((at, 638), kind.capitalize(), font=font(18), fill=SOFT)
        for leg, dx in (('left', 0), ('right', 62)):
            d.text((at + dx, 662), leg[0].upper(), font=font(18), fill=LEG[leg])
            d.text((at + dx + 17, 656), str(legs[leg]), font=font(26, True), fill=TEXT)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


class Window:
    """Redraws the text side only when something on it changed, so the camera stays fast."""

    def __init__(self):
        self.key = self.side = None

    def draw(self, frame, image, vis, card, count, status):
        left = camera(frame, image, vis)
        width = W - left.shape[1]
        key = (width, id(card), str(count), status)
        if key != self.key:
            self.key, self.side = key, panel(width, card, count, status)
        return np.hstack([left, self.side])
