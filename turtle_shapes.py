"""Named turtle drawings: one builder per shape, registered in SHAPES.

Each builder takes an RNG and returns a complete program ending in ``end``.
Programs stay short so a caption plus the body still fit in MiniGPT's 128-character
context window. Adding a shape is one function plus one registry line.

``box`` shares the square builder on purpose (synonym, same drawing).
"""

from __future__ import annotations

import random
from collections.abc import Callable

from turtle_lang import DISTANCES

MAX_BODY_CHARS = 90

Builder = Callable[[random.Random], str]


def square(rng: random.Random) -> str:
    """Axis-aligned square."""
    distance = rng.choice(DISTANCES)
    return f"repeat 4 [ fd {distance} rt 90 ]\nend"


def triangle(rng: random.Random) -> str:
    """Equilateral triangle."""
    distance = rng.choice(DISTANCES)
    return f"repeat 3 [ fd {distance} rt 120 ]\nend"


def rectangle(rng: random.Random) -> str:
    """Rectangle from two side lengths."""
    wide = rng.choice(DISTANCES)
    high = rng.choice(DISTANCES)
    return f"repeat 2 [ fd {wide} rt 90 fd {high} rt 90 ]\nend"


def pentagon(rng: random.Random) -> str:
    """Regular pentagon."""
    return _regular_polygon(rng, sides=5)


def hexagon(rng: random.Random) -> str:
    """Regular hexagon."""
    return _regular_polygon(rng, sides=6)


def octagon(rng: random.Random) -> str:
    """Regular octagon."""
    return _regular_polygon(rng, sides=8)


def star(rng: random.Random) -> str:
    """Five-pointed star (external angle 144)."""
    distance = rng.choice(DISTANCES)
    return f"repeat 5 [ fd {distance} rt 144 ]\nend"


def circle(rng: random.Random) -> str:
    """12-sided polygon that reads as a circle at this scale."""
    distance = rng.choice((10, 15, 20))
    return f"repeat 12 [ fd {distance} rt 30 ]\nend"


def diamond(rng: random.Random) -> str:
    """Square rotated 45 degrees."""
    distance = rng.choice(DISTANCES)
    return f"rt 45\nrepeat 4 [ fd {distance} rt 90 ]\nend"


def flower(rng: random.Random) -> str:
    """Ring of squares (nested repeat)."""
    distance = rng.choice((20, 40))
    petals = rng.choice((5, 6, 8))
    angle = 360 // petals
    return (
        f"repeat {petals} [ repeat 4 [ fd {distance} rt 90 ] rt {angle} ]\nend"
    )


def house(rng: random.Random) -> str:
    """Square body plus a two-stroke roof."""
    distance = rng.choice(DISTANCES)
    rafter = max(1, distance * 7 // 10)
    return "\n".join(
        [
            f"repeat 4 [ fd {distance} rt 90 ]",
            f"fd {distance}",
            "lt 135",
            f"fd {rafter}",
            "rt 90",
            f"fd {rafter}",
            "end",
        ]
    )


def _regular_polygon(rng: random.Random, sides: int) -> str:
    """Regular polygon with ``360 / sides`` external angle."""
    distance = rng.choice(DISTANCES)
    angle = 360 // sides
    return f"repeat {sides} [ fd {distance} rt {angle} ]\nend"


SHAPES: dict[str, Builder] = {
    "square": square,
    "box": square,
    "triangle": triangle,
    "rectangle": rectangle,
    "pentagon": pentagon,
    "hexagon": hexagon,
    "octagon": octagon,
    "star": star,
    "circle": circle,
    "diamond": diamond,
    "flower": flower,
    "house": house,
}
