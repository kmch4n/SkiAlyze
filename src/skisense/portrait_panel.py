"""The two information columns of portrait video (zoom-and-rendering.md §11, PNL-01).

The left column holds the joint angles, the right one the shoulder tilt and
the edge-angle indicators; no score is drawn. Each column is drawn with Pillow
on its own pixels only: the frame region is blurred and tinted to a frosted
ground, then the labels, values, status marks and shin glyphs are composited
on top.
"""
import math
from functools import lru_cache
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LEFT_COLUMN = (14, 188)                # x range in 720-px-wide output
RIGHT_COLUMN = (532, 706)              # the mirror of the left column
COLUMN_WIDTH = LEFT_COLUMN[1] - LEFT_COLUMN[0]
PANEL_TOP = 150
PANEL_BOTTOM_LIMIT = 1216
PAD = 16
COLUMN_STEP = 78                      # x offset of the right-leg value
VALUE_WIDTH = COLUMN_STEP - 20        # room for one value after its mark and side letter
CORNER_RADIUS = 16
BLUR_SIGMA = 14.0
GLASS_ALPHA = 150 / 255

# RGB colours of the columns (spec §11).
GLASS = (16, 40, 58)
RIM = (190, 225, 240, 70)
SNOW = (244, 248, 250)
MIST = (166, 194, 210)
ICE = (120, 214, 255)
STATUS = {
    "good": (96, 214, 160),
    "warning": (242, 193, 78),
    "bad": (255, 112, 96),
    "info": (110, 135, 150),
}
DIM = STATUS["info"]
DASH = "–"

# First available system font wins; Pillow's built-in font is the fallback.
FONT_CANDIDATES = ("bahnschrift.ttf", "DejaVuSans.ttf", "Arial.ttf")
# role: (size, Bahnschrift variation)
FONT_ROLES = {
    "label": (19, b"SemiLight"),
    "side": (15, b"SemiLight"),
    "value": (27, b"Regular"),
}

# load_default(size) returns a bitmap ImageFont when FreeType is unavailable.
Font = Union[ImageFont.FreeTypeFont, ImageFont.ImageFont]

JOINT_ROWS = (("knee", "Knee bend"), ("hip", "Hip bend"), ("ankle", "Ankle flex"))


def _load(name: Optional[str], size: int, style: bytes) -> Font:
    if name is None:
        return ImageFont.load_default(size)
    font = ImageFont.truetype(name, size)
    try:
        font.set_variation_by_name(style)
    except (OSError, ValueError):
        pass  # not a variable font: its one weight is used
    return font


@lru_cache(maxsize=1)
def _fonts() -> Dict[str, Font]:
    """Load every role's font once; shrink the value font until ``188°`` fits."""
    name = None
    for candidate in FONT_CANDIDATES:
        try:
            ImageFont.truetype(candidate, 10)
        except OSError:
            continue
        name = candidate
        break
    fonts = {role: _load(name, size, style) for role, (size, style) in FONT_ROLES.items()}
    size, style = FONT_ROLES["value"]
    while size > 12 and fonts["value"].getlength("188°") > VALUE_WIDTH:
        size -= 1
        fonts["value"] = _load(name, size, style)
    return fonts


def _format(value: Optional[float]) -> str:
    return DASH if value is None else f"{abs(value):.0f}°"


def _metric(analysis: dict, key: str) -> Tuple[Optional[float], str]:
    """Value (None when unavailable) and status of one graded metric."""
    result = analysis["evaluations"].get(key, {"status": "info", "label": "N/A"})
    status = result.get("status", "info")
    if status == "info" or result.get("label") == "N/A":
        return None, "info"
    return analysis["angles"].get(key), status


def _joint_rows(analysis: dict) -> List[Tuple[str, List[Tuple[Optional[float], str]]]]:
    rows = []
    for key, label in JOINT_ROWS:
        values = [_metric(analysis, f"{side}_{key}") for side in ("left", "right")]
        if key == "ankle" and all(value is None for value, _ in values):
            continue  # COCO-17 backends never measure ankles
        rows.append((label, values))
    return rows


class _Column:
    """A transparent layer of one column's content, drawn top to bottom."""

    def __init__(self) -> None:
        self.fonts = _fonts()
        self.layer = Image.new("RGBA", (COLUMN_WIDTH, PANEL_BOTTOM_LIMIT - PANEL_TOP), (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.layer)
        self.y = 20
        self.bottom = 20

    def label(self, text: str) -> None:
        self.draw.text((PAD, self.y), text, font=self.fonts["label"], fill=MIST)
        self.y += 28

    def metric_row(self, text: str, values: List[Tuple[Optional[float], str]]) -> None:
        """A label over one value or an L/R pair, each with its status mark."""
        self.label(text)
        draw, y = self.draw, self.y
        for col, (value, status) in enumerate(values):
            x = PAD + col * COLUMN_STEP
            draw.rectangle((x, y + 4, x + 1, y + 27), fill=STATUS[status])
            if len(values) == 2:
                draw.text((x + 7, y + 11), "LR"[col], font=self.fonts["side"], fill=MIST)
                x += 13
            draw.text((x + 7, y), _format(value), font=self.fonts["value"],
                      fill=SNOW if value is not None else DIM)
        self.bottom = y + 48
        self.y += 54

    def edge_row(self, edge: dict) -> None:
        """The one emphasis: each shin drawn at its tilt from vertical."""
        self.label("Edge angle")
        draw, base = self.draw, self.y + 50
        for col, key in enumerate(("left", "right")):
            value = edge.get(key)
            cx = PAD + 22 + col * COLUMN_STEP
            draw.line((cx - 20, base, cx + 26, base), fill=MIST + (150,), width=1)
            draw.line((cx, base, cx, base - 44), fill=MIST + (110,), width=1)
            if value is not None:
                angle = math.radians(abs(value))  # unsigned: both glyphs lean right
                tip = (cx + 44 * math.sin(angle), base - 44 * math.cos(angle))
                draw.line((cx, base, *tip), fill=ICE, width=4)
                draw.ellipse((tip[0] - 4, tip[1] - 4, tip[0] + 4, tip[1] + 4), fill=ICE)
            draw.text((cx - 22, base + 15), "LR"[col], font=self.fonts["side"], fill=MIST)
            draw.text((cx - 9, base + 4), _format(value), font=self.fonts["value"],
                      fill=ICE if value is not None else DIM)
        self.bottom = base + 54
        self.y += 104

    def finish(self) -> Image.Image:
        height = self.bottom
        self.draw.rounded_rectangle((0, 0, COLUMN_WIDTH - 1, height - 1), CORNER_RADIUS,
                                    outline=RIM, width=1)
        return self.layer.crop((0, 0, COLUMN_WIDTH, height))


def _left_content(analysis: dict) -> Image.Image:
    """Joint angles: knee, hip and, when measured, ankle."""
    column = _Column()
    for text, values in _joint_rows(analysis):
        column.metric_row(text, values)
    return column.finish()


def _right_content(analysis: dict) -> Image.Image:
    """Shoulder tilt and the edge-angle indicators."""
    column = _Column()
    column.metric_row("Shoulder tilt", [_metric(analysis, "shoulder_tilt")])
    column.edge_row(analysis.get("edge") or {})
    return column.finish()


@lru_cache(maxsize=8)
def _rounded_mask(width: int, height: int) -> np.ndarray:
    """Boolean ``(height, width, 1)`` mask of a column's rounded rectangle."""
    image = Image.new("L", (width, height), 0)
    ImageDraw.Draw(image).rounded_rectangle((0, 0, width - 1, height - 1), CORNER_RADIUS, fill=255)
    return (np.asarray(image) > 0)[..., None]


def _composite(frame: np.ndarray, left: int, content: Image.Image) -> None:
    """Put one column's frosted ground and content on the frame in place."""
    bottom = min(PANEL_TOP + content.height, frame.shape[0])
    right = min(left + COLUMN_WIDTH, frame.shape[1])
    if bottom <= PANEL_TOP or right <= left:
        return
    region = frame[PANEL_TOP:bottom, left:right]
    height, width = region.shape[:2]

    # Frosted ground: blur (at quarter resolution, for speed) and tint, inside
    # a rounded rectangle.
    small = cv2.resize(region, (max(1, width // 4), max(1, height // 4)),
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), BLUR_SIGMA / 4)
    blurred = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    tint = np.empty_like(blurred)
    tint[:] = GLASS[::-1]
    glass = cv2.addWeighted(blurred, 1 - GLASS_ALPHA, tint, GLASS_ALPHA, 0)
    ground = region.copy()
    np.copyto(ground, glass, where=_rounded_mask(width, height))

    image = Image.fromarray(cv2.cvtColor(ground, cv2.COLOR_BGR2RGBA))
    image.alpha_composite(content.crop((0, 0, width, height)))
    region[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGBA2BGR)


def draw_portrait_info_panel(frame: np.ndarray, analysis: Optional[dict]) -> None:
    """Draw the two information columns on a BGR portrait frame in place."""
    if analysis is None:
        return
    _composite(frame, LEFT_COLUMN[0], _left_content(analysis))
    _composite(frame, RIGHT_COLUMN[0], _right_content(analysis))
