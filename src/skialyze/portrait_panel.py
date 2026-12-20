"""The two information columns of portrait video (zoom-and-rendering.md §11, PNL-01).

The left column holds the joint angles, the shoulder tilt and the angulation;
the right one the turn count, the edge-angle indicators, the inclination and
the edge trace (edge-angle.md §3 to §5); no score is drawn. Each column is
drawn with Pillow on its own pixels only: the frame region is blurred and
tinted to a frosted ground, then the labels, values, status marks, lean glyphs
and the trace are composited on top.
"""
import math
from functools import lru_cache
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .lean_history import LeanHistory

# x range in 720-px-wide output: 6 % side margins, the Reels side margin
# reported from Meta's ad guidance; the top is the owner's choice (spec §11).
LEFT_COLUMN = (44, 184)
RIGHT_COLUMN = (536, 676)              # the mirror of the left column
COLUMN_WIDTH = LEFT_COLUMN[1] - LEFT_COLUMN[0]
PANEL_TOP = 100
PANEL_BOTTOM_LIMIT = 1216
PAD = 10
LABEL_STEP = 23                       # label line height
ROW_STEP = 44                         # value line height after a label
COLUMN_STEP = 64                      # x offset of the right-leg value
VALUE_OFFSET = 17                     # value x after its status mark and side letter
VALUE_WIDTH = COLUMN_STEP - VALUE_OFFSET

# Lean glyphs: the shin pair of the edge row and the inclination glyph.
SHIN_CENTERS = (COLUMN_WIDTH // 4, COLUMN_WIDTH * 3 // 4)
SHIN_LENGTH = 30
SHIN_WIDTH = 3
SMALL_GLYPH_LENGTH = 20
SMALL_GLYPH_WIDTH = 2
# Edge trace: +-60 degrees at +-50 px, newest at the top.
TRACE_CENTER = COLUMN_WIDTH // 2
TRACE_RANGE = 60.0
TRACE_HALF_WIDTH = 50.0
TRACE_LEFT = TRACE_CENTER - TRACE_HALF_WIDTH
TRACE_RIGHT = TRACE_CENTER + TRACE_HALF_WIDTH
TRACE_HEIGHT = 80
TRACE_WIDTH = 2
CORNER_RADIUS = 14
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
MINUS = "-"  # ASCII: Bahnschrift and Pillow's built-in font lack U+2212

# First available system font wins; Pillow's built-in font is the fallback.
FONT_CANDIDATES = ("bahnschrift.ttf", "DejaVuSans.ttf", "Arial.ttf")
# role: (size, Bahnschrift variation)
FONT_ROLES = {
    "label": (16, b"SemiLight"),
    "side": (13, b"SemiLight"),
    "value": (22, b"Regular"),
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
    """Whole-degree magnitude, or a dash."""
    return DASH if value is None else f"{abs(value):.0f}°"


def _format_signed(value: Optional[float]) -> str:
    """Whole degrees with a leading minus when negative, or a dash."""
    if value is None:
        return DASH
    rounded = int(round(value))
    return f"{MINUS if rounded < 0 else ''}{abs(rounded)}°"


def _lean(analysis: dict, key: str) -> Optional[float]:
    return (analysis.get("lean") or {}).get(key)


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


def _trace_x(degrees: float) -> float:
    """Column x of a lean value on the trace, clipped to +-TRACE_RANGE."""
    clipped = max(-TRACE_RANGE, min(TRACE_RANGE, degrees))
    return TRACE_CENTER + clipped * TRACE_HALF_WIDTH / TRACE_RANGE


class _Column:
    """A transparent layer of one column's content, drawn top to bottom."""

    def __init__(self) -> None:
        self.fonts = _fonts()
        self.layer = Image.new("RGBA", (COLUMN_WIDTH, PANEL_BOTTOM_LIMIT - PANEL_TOP), (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.layer)
        self.y = 14
        self.bottom = 14

    def label(self, text: str) -> None:
        self.draw.text((PAD, self.y), text, font=self.fonts["label"], fill=MIST)
        self.y += LABEL_STEP

    def _end_row(self) -> None:
        self.bottom = self.y + ROW_STEP - 6
        self.y += ROW_STEP

    def metric_row(self, text: str, values: List[Tuple[Optional[float], str]]) -> None:
        """A label over one value or an L/R pair, each with its status mark."""
        self.label(text)
        draw, y = self.draw, self.y
        for col, (value, status) in enumerate(values):
            x = PAD + col * COLUMN_STEP
            draw.rectangle((x, y + 3, x + 1, y + 22), fill=STATUS[status])
            if len(values) == 2:
                draw.text((x + 6, y + 8), "LR"[col], font=self.fonts["side"], fill=MIST)
                x += VALUE_OFFSET - 6
            draw.text((x + 6, y), _format(value), font=self.fonts["value"],
                      fill=SNOW if value is not None else DIM)
        self._end_row()

    def _glyph(self, cx: float, base: float, value: Optional[float], length: int,
               width: int, ground: int) -> None:
        """A dim ground and vertical reference, and the value's lean in ice blue.

        The stroke leans the way the measured part leans on screen: a negative
        value tips it to the left.
        """
        draw = self.draw
        draw.line((cx - ground, base, cx + ground, base), fill=MIST + (150,), width=1)
        draw.line((cx, base, cx, base - length), fill=MIST + (110,), width=1)
        if value is None:
            return
        angle = math.radians(value)
        tip = (cx + length * math.sin(angle), base - length * math.cos(angle))
        draw.line((cx, base, *tip), fill=ICE, width=width)
        r = width
        draw.ellipse((tip[0] - r, tip[1] - r, tip[0] + r, tip[1] + r), fill=ICE)

    def indicator_row(self, text: str, value: Optional[float], signed: bool = False,
                      glyph: bool = False) -> None:
        """A label over one ungraded value in ice blue, with an optional lean glyph."""
        self.label(text)
        shown = _format_signed(value) if signed else _format(value)
        self.draw.text((PAD, self.y), shown, font=self.fonts["value"],
                       fill=ICE if value is not None else DIM)
        if glyph:
            cx = COLUMN_WIDTH - PAD - SMALL_GLYPH_LENGTH
            self._glyph(cx, self.y + 24, value, SMALL_GLYPH_LENGTH, SMALL_GLYPH_WIDTH, 13)
        self._end_row()

    def turn_row(self, history: Optional[LeanHistory]) -> None:
        """The turn count and its screen side; a dash before the first turn."""
        self.label("Turn")
        if history is None or history.turn_count == 0:
            self.draw.text((PAD, self.y), DASH, font=self.fonts["value"], fill=DIM)
        else:
            count = str(history.turn_count)
            self.draw.text((PAD, self.y), count, font=self.fonts["value"], fill=ICE)
            x = PAD + self.fonts["value"].getlength(count) + 8
            self.draw.text((x, self.y + 5), history.side, font=self.fonts["label"], fill=MIST)
        self._end_row()

    def edge_row(self, edge: dict) -> None:
        """The one emphasis: each shin drawn at its signed tilt from vertical."""
        self.label("Edge angle")
        draw, base = self.draw, self.y + SHIN_LENGTH + 6
        for col, key in enumerate(("left", "right")):
            value = edge.get(key)
            cx = SHIN_CENTERS[col]
            self._glyph(cx, base, value, SHIN_LENGTH, SHIN_WIDTH, 24)
            draw.text((cx - 24, base + 11), "LR"[col], font=self.fonts["side"], fill=MIST)
            draw.text((cx - 13, base + 3), _format(value), font=self.fonts["value"],
                      fill=ICE if value is not None else DIM)
        self.bottom = base + 40
        self.y = base + ROW_STEP

    def trace_row(self, history: Optional[LeanHistory]) -> None:
        """The lean signal of the last 3 s: lean across, time down, newest on top."""
        self.label("Edge, last 3 s")
        draw, top = self.draw, self.y + 4
        bottom = top + TRACE_HEIGHT
        draw.line((TRACE_CENTER, top, TRACE_CENTER, bottom), fill=MIST + (130,), width=1)
        for offset in (-30.0, 30.0):
            x = _trace_x(offset)
            draw.line((x, top, x, bottom), fill=MIST + (50,), width=1)
        if history is not None:
            slots = max(1, history.trace.maxlen - 1)
            newest = len(history.trace) - 1
            segment: List[float] = []
            segments = [segment]
            for i, value in enumerate(history.trace):
                if value is None:
                    segment = []
                    segments.append(segment)
                    continue
                segment.extend((_trace_x(value), top + (newest - i) * TRACE_HEIGHT / slots))
            for points in segments:
                if len(points) >= 4:
                    draw.line(points, fill=ICE, width=TRACE_WIDTH)
            last = history.trace[-1] if history.trace else None
            if last is not None:
                x = _trace_x(last)
                draw.ellipse((x - 3, top - 3, x + 3, top + 3), fill=ICE)
        self.bottom = bottom + 10
        self.y = bottom + 16

    def finish(self) -> Image.Image:
        height = self.bottom
        self.draw.rounded_rectangle((0, 0, COLUMN_WIDTH - 1, height - 1), CORNER_RADIUS,
                                    outline=RIM, width=1)
        return self.layer.crop((0, 0, COLUMN_WIDTH, height))


def _left_content(analysis: dict) -> Image.Image:
    """Posture: knee, hip, ankle when measured, shoulder tilt and angulation."""
    column = _Column()
    for text, values in _joint_rows(analysis):
        column.metric_row(text, values)
    column.metric_row("Shoulder tilt", [_metric(analysis, "shoulder_tilt")])
    column.indicator_row("Angulation", _lean(analysis, "angulation"), signed=True)
    return column.finish()


def _right_content(analysis: dict, history: Optional[LeanHistory]) -> Image.Image:
    """Lean: turn count and trace, then edge angle and inclination."""
    column = _Column()
    column.turn_row(history)
    column.trace_row(history)
    column.edge_row(analysis.get("edge") or {})
    column.indicator_row("Inclination", _lean(analysis, "inclination"), glyph=True)
    return column.finish()


@lru_cache(maxsize=8)
def _rounded_mask(width: int, height: int, radius: int = CORNER_RADIUS) -> np.ndarray:
    """Boolean ``(height, width, 1)`` mask of a column's rounded rectangle."""
    image = Image.new("L", (width, height), 0)
    ImageDraw.Draw(image).rounded_rectangle((0, 0, width - 1, height - 1), radius, fill=255)
    return (np.asarray(image) > 0)[..., None]


def _composite(frame: np.ndarray, left: int, content: Image.Image,
               top: int = PANEL_TOP, radius: int = CORNER_RADIUS) -> None:
    """Put one column's frosted ground and content on the frame in place."""
    bottom = min(top + content.height, frame.shape[0])
    right = min(left + content.width, frame.shape[1])
    if bottom <= top or right <= left:
        return
    region = frame[top:bottom, left:right]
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
    np.copyto(ground, glass, where=_rounded_mask(width, height, radius))

    image = Image.fromarray(cv2.cvtColor(ground, cv2.COLOR_BGR2RGBA))
    image.alpha_composite(content.crop((0, 0, width, height)))
    region[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGBA2BGR)


def draw_portrait_info_panel(frame: np.ndarray, analysis: Optional[dict],
                             history: Optional[LeanHistory] = None) -> None:
    """Draw the two information columns on a BGR portrait frame in place.

    ``history`` is read, never updated: the caller advances it once per frame.
    """
    if analysis is None:
        return
    _composite(frame, LEFT_COLUMN[0], _left_content(analysis))
    _composite(frame, RIGHT_COLUMN[0], _right_content(analysis, history))


def draw_source_info_panel(frame: np.ndarray, analysis: Optional[dict],
                           history: Optional[LeanHistory]) -> None:
    """Draw portrait-style columns along the edges of source-size video."""
    if analysis is None:
        return
    height, width = frame.shape[:2]
    scale = min(width / 720, height / 720)
    column_width = max(1, round(COLUMN_WIDTH * scale))
    margin = round(LEFT_COLUMN[0] * scale)
    top = round(PANEL_TOP * scale)
    radius = max(1, round(CORNER_RADIUS * scale))
    for left, content in (
        (margin, _left_content(analysis)),
        (width - margin - column_width, _right_content(analysis, history)),
    ):
        resized = content.resize(
            (column_width, max(1, round(content.height * scale))), Image.Resampling.LANCZOS,
        )
        _composite(frame, left, resized, top, radius)
