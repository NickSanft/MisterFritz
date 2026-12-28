"""The marks everything of his is drawn with: his face's, and those made to go
with them."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _marks(path):
    return json.loads(path.read_text(encoding="utf-8"))["marks"]


FACE = _marks(ROOT / "desktop" / "model" / "design" / "face.json")
OURS = _marks(ROOT / "art" / "design" / "marks.json")

# His six marks as they go round his public pictures, clockwise from the top.
# Never the spire at the top, and its crossbar always at full strength: small,
# a bare arrow that points up is close to a rune on the ADL's list of symbols
# of hate.
SIX = ("moon", "gate", "key", "wave", "fork", "spire")


def whole(mark):
    """That mark with nothing faint in it."""
    return [{**stroke, "alpha": 1.0} for stroke in mark]
