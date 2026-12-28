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
BACK, STRIP, LINE = (22, 24, 29), (36, 39, 46), (52, 56, 65)       # same dark as the website
TEXT, SOFT = (242, 244, 248), (152, 161, 177)
LEG = dict(left=(92, 160, 255), right=(255, 98, 88))
NOTE = (255, 198, 41)
TONE = dict(good=(74, 208, 122), fix=(255, 98, 88), info=NOTE)      # what went well, what to work on, other
# The website's fonts first, then what Windows and Linux have
FONTS = ('/System/Library/Fonts/Avenir Next.ttc', '/System/Library/Fonts/HelveticaNeue.ttc',
         'C:/Windows/Fonts/segoeui.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
REGULAR = {'/System/Library/Fonts/Avenir Next.ttc': 5}
BOLD = {'/System/Library/Fonts/Avenir Next.ttc': 2, '/System/Library/Fonts/HelveticaNeue.ttc': 1,
        'C:/Windows/Fonts/segoeui.ttf': 'C:/Windows/Fonts/segoeuib.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf': '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'}
TITLE = (('/System/Library/Fonts/Avenir Next Condensed.ttc', 8), ('C:/Windows/Fonts/bahnschrift.ttf', 0))    # website headings
_fonts = {}
LOGO = Image.open(Path(__file__).with_name('logo.png')).convert('RGBA').resize((52, 52), Image.LANCZOS)

BODY = ((11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16))
LEGS = dict(left=((23, 25), (25, 27), (27, 29), (29, 31), (27, 31)),
            right=((24, 26), (26, 28), (28, 30), (30, 32), (28, 32)))


def font(size, bold=False):
    if (size, bold) not in _fonts:
        made = None
        for path in FONTS:
            if Path(path).is_file():
                pick = BOLD[path] if bold else REGULAR.get(path, 0)
                try:
                    made = (ImageFont.truetype(pick, size) if isinstance(pick, str)
                            else ImageFont.truetype(path, size, index=pick))
                    break
                except OSError:
                    continue
        _fonts[size, bold] = made or ImageFont.load_default(size)
    return _fonts[size, bold]


def title(size):
    """The website's heavy condensed heading font, or plain bold where it isn't installed."""
    if ('title', size) not in _fonts:
        made = None
        for path, pick in TITLE:
            if Path(path).is_file():
                try:
                    made = ImageFont.truetype(path, size, index=pick)
                    break
                except OSError:
                    continue
        _fonts['title', size] = made or font(size * 4 // 5, True)
    return _fonts['title', size]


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
    joints = set()
    for color, bones, thick in ((TEXT, BODY, 2), (LEG['left'], LEGS['left'], 4), (LEG['right'], LEGS['right'], 4)):
        for a, b in bones:
            p, q = spot(a), spot(b)
            if p and q:
                cv2.line(view, p, q, color[::-1], thick, cv2.LINE_AA)
                joints |= {p, q}
    for point in joints:                                    # white dots with a dark ring, as on the website
        cv2.circle(view, point, 6, BACK[::-1], -1, cv2.LINE_AA)
        cv2.circle(view, point, 4, TEXT[::-1], -1, cv2.LINE_AA)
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
    x, right = 40, width - 40
    third = (right - x) // 3
    img.paste(LOGO, (x, 24), LOGO)
    d.text((x + 64, 50), 'Kicklytics', font=font(27, True), fill=TEXT, anchor='lm')
    d.text((right, 50), status, font=font(18), fill=SOFT if status == 'Ready' else NOTE, anchor='rm')

    if card is None:
        d.text((x - 3, 330), 'THROW A KICK', font=title(104), fill=TEXT, anchor='ls')
        d.text((x, 362), 'Front, side, roundhouse or hook. Left or right leg.', font=font(23), fill=SOFT)
    else:
        m = card['measures']
        d.text((x - 3, 184), card['kind'].upper(), font=title(108), fill=NOTE, anchor='ls')
        d.text((x, 222), f"{card['leg'].capitalize()} leg", font=font(28, True), fill=LEG[card['leg']], anchor='ls')
        d.line((x, 246, right, 246), fill=LINE, width=1)

        def stat(column, y, label, value, detail=''):
            at = x + column * third
            d.text((at, y), label, font=font(18), fill=SOFT, anchor='ls')
            if value is None:
                d.text((at, y + 41), 'Not clear', font=font(28), fill=SOFT, anchor='ls')
                return
            size = 38
            while size > 20 and d.textlength(value, font=font(size, True)) > third - 16:
                size -= 2
            d.text((at, y + 42), value, font=font(size, True), fill=TEXT, anchor='ls')
            d.text((at, y + 67), detail, font=font(17), fill=SOFT, anchor='ls')

        for n, (key, label) in enumerate((('bent', 'Knee at lift'), ('reach', 'Knee at full reach'),
                                          ('back', 'Knee at pull back'))):
            stat(n, 282, label, None if m[key] is None else f'{5 * round(m[key] / 5)}°')
        words = kick_stats.height_words(m)
        parts = '' if m['rise_s'] is None else f"{m['rise_s']:.1f} s out, {m['return_s']:.1f} s back"
        stat(0, 370, 'Kick height', words and words.capitalize(), f"{m['height']}% of hip height")
        stat(1, 370, 'Time', m['total_s'] and f"{m['total_s']:.1f} s", parts)
        stat(2, 370, 'Foot speed', m['speed'] and f"{m['speed']:.1f}", 'torso lengths/s')

        y = 470
        for note in card['notes']:
            top, color = y, TONE[getattr(note, 'tone', 'info')]
            for part in wrap(d, note, font(23), right - x - 22):
                d.text((x + 22, y), part, font=font(23), fill=color)
                y += 31
            d.rectangle((x, top + 2, x + 4, y - 3), fill=color)
            y += 10

    d.rectangle((0, 628, width, H), fill=STRIP)
    step = (right - x) // 4
    for n, (kind, legs) in enumerate(count.items()):
        at = x + n * step
        latest = card is not None and card['kind'] == kind
        d.text((at, 659), kind.capitalize(), font=font(18, latest), fill=TEXT if latest else SOFT, anchor='ls')
        for leg, dx in (('left', 0), ('right', 62)):
            d.text((at + dx, 695), leg[0].upper(), font=font(18, True), fill=LEG[leg], anchor='ls')
            d.text((at + dx + 18, 695), str(legs[leg]), font=font(26, True), fill=TEXT, anchor='ls')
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
