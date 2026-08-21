"""Labeled turtle2 corpus: English caption, then a valid turtle program.

Eight prompt templates are filled with each shape name from the SHAPES registry.
The trainer never talks to a window; it only writes text. ``parse()`` skips the
caption because keywords are whole words (see turtle_lang.tokenize).

    draw a square
    repeat 4 [ fd 50 rt 90 ]
    end

Run:
    python turtle2_corpus.py --write-data data/turtle2.txt
"""

from __future__ import annotations

import argparse
import os
import random

from turtle_shapes import SHAPES

PROMPT_TEMPLATES = (
    "draw a {name}",
    "sketch a {name}",
    "make a {name}",
    "draw me a {name}",
    "doodle a {name}",
    "please draw a {name}",
    "draw the {name}",
    "a {name}",
)

SHAPE_NAMES = tuple(SHAPES.keys())


def captions_for(name: str) -> tuple[str, ...]:
    """Return the eight prompts for one shape name.

    Args:
        name: A key in ``SHAPES`` (for example ``square`` or ``box``).

    Returns:
        Eight caption strings.

    Raises:
        KeyError: If ``name`` is not a registered shape.
    """
    if name not in SHAPES:
        raise KeyError(name)
    return tuple(template.format(name=name) for template in PROMPT_TEMPLATES)


def make_labeled_example(rng: random.Random | None = None) -> str:
    """Return one caption plus a matching program.

    Args:
        rng: Optional RNG so the corpus can be reproduced from a seed.

    Returns:
        Text of the form ``caption\\nprogram``.
    """
    rng = rng or random.Random()
    name = rng.choice(SHAPE_NAMES)
    caption = rng.choice(captions_for(name))
    body = SHAPES[name](rng)
    return f"{caption}\n{body}"


def write_corpus(path: str, n_programs: int = 4000, seed: int = 1337) -> None:
    """Write a character-level training file of labeled programs.

    Args:
        path: Destination text file.
        n_programs: How many labeled examples to generate.
        seed: RNG seed for a reproducible corpus.
    """
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    rng = random.Random(seed)
    examples = [make_labeled_example(rng) for _ in range(n_programs)]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n\n".join(examples))
        handle.write("\n")
    print(f"Wrote {n_programs} labeled programs to {path}")


def main() -> None:
    """Write a labeled turtle2 training file."""
    parser = argparse.ArgumentParser(
        description="Write a labeled turtle corpus (caption + program)."
    )
    parser.add_argument(
        "--write-data",
        metavar="PATH",
        required=True,
        help="Destination training file, for example data/turtle2.txt.",
    )
    parser.add_argument("--n-programs", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    write_corpus(args.write_data, args.n_programs, args.seed)


if __name__ == "__main__":
    main()
