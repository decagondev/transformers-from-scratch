"""
A tiny Logo-style turtle dialect the MiniGPT can actually run.

The language is small on purpose. A whole program fits in the model's 128-character
context window, identifiers are a closed set, and every training example is valid
by construction. That is the same trick as TinyStories, applied to code.

    fd 50
    rt 90
    repeat 4 [ fd 50 rt 90 ]
    end

Python's stdlib `turtle` module is the artist. The executor only needs an object
with forward/backward/right/left/penup/pendown, so tests can pass a fake turtle
and never open a window.

Run:
    python turtle_lang.py --write-data data/turtle.txt
    python turtle_lang.py --run data/turtle_sample.txt
"""

from __future__ import annotations

import argparse
import os
import random
import re
from typing import Any

DISTANCES = (20, 40, 50, 80)
TURN_ANGLES = (45, 60, 90, 120)
SIDES = (3, 4, 5, 6, 8)

_TOKEN_RE = re.compile(r"\b(?:repeat|end|fd|bk|rt|lt|pu|pd)\b|\[|\]|\d+")

Command = tuple[Any, ...]


class ParseError(Exception):
    """Raised when text is not a valid turtle program."""


# ---------------------------------------------------------------------------
# 1. Tokenize + parse
# ---------------------------------------------------------------------------
def tokenize(source: str) -> list[str]:
    """Split source into commands, numbers, and brackets.

    Keywords are matched as whole words so English captions like ``draw a square``
    or accidental substrings (``friend``, ``left``) are not treated as code.
    Unknown characters are ignored, which lets a noisy model sample still parse
    if the actual tokens are valid.

    Args:
        source: Raw program text or model output.

    Returns:
        Lowercase tokens in left-to-right order.
    """
    return _TOKEN_RE.findall(source.lower())


def parse(source: str) -> list[Command]:
    """Parse source into command tuples, stopping at the first `end`.

    Args:
        source: Program text.

    Returns:
        Commands such as ``("fd", 50)`` or ``("repeat", 4, [...])``.

    Raises:
        ParseError: If the text is empty or not a valid program.
    """
    tokens = tokenize(source)
    if not tokens:
        raise ParseError("empty program")
    commands, _index = _parse_block(tokens, 0, stop_at_end=True)
    if not commands:
        raise ParseError("no commands before end")
    return commands


def first_program(source: str) -> str:
    """Return source truncated through the first ``end`` token.

    Args:
        source: Model output that may contain trailing garbage.

    Returns:
        The first program, or the original text if ``end`` never appears.
    """
    match = re.search(r"\bend\b", source, flags=re.IGNORECASE)
    if match is None:
        return source.strip()
    return source[: match.end()].strip()


def _parse_block(
    tokens: list[str], index: int, stop_at_end: bool
) -> tuple[list[Command], int]:
    """Parse statements until ``end``, ``]``, or the token list is exhausted."""
    commands: list[Command] = []
    while index < len(tokens):
        token = tokens[index]
        if stop_at_end and token == "end":
            return commands, index + 1
        if token == "]":
            return commands, index
        command, index = _parse_statement(tokens, index)
        commands.append(command)
    return commands, index


def _parse_statement(tokens: list[str], index: int) -> tuple[Command, int]:
    """Parse one statement starting at ``index``."""
    if index >= len(tokens):
        raise ParseError("unexpected end of tokens")

    token = tokens[index]
    if token in {"fd", "bk", "rt", "lt"}:
        if index + 1 >= len(tokens) or not tokens[index + 1].isdigit():
            raise ParseError(f"{token} requires a number")
        return (token, int(tokens[index + 1])), index + 2

    if token in {"pu", "pd"}:
        return (token,), index + 1

    if token == "repeat":
        if index + 1 >= len(tokens) or not tokens[index + 1].isdigit():
            raise ParseError("repeat requires a count")
        if index + 2 >= len(tokens) or tokens[index + 2] != "[":
            raise ParseError("repeat requires [")
        count = int(tokens[index + 1])
        body, next_index = _parse_block(tokens, index + 3, stop_at_end=False)
        if next_index >= len(tokens) or tokens[next_index] != "]":
            raise ParseError("repeat is missing ]")
        return ("repeat", count, body), next_index + 1

    raise ParseError(f"unknown token {token!r}")


# ---------------------------------------------------------------------------
# 2. Execute (depends on an artist, not on tkinter)
# ---------------------------------------------------------------------------
def execute(commands: list[Command], artist: Any) -> None:
    """Run parsed commands on a turtle-like artist.

    Args:
        commands: Output of :func:`parse`.
        artist: Any object with ``forward``, ``backward``, ``right``, ``left``,
            ``penup``, and ``pendown`` (Python's ``turtle.Turtle`` qualifies).
    """
    for command in commands:
        op = command[0]
        if op == "fd":
            artist.forward(command[1])
        elif op == "bk":
            artist.backward(command[1])
        elif op == "rt":
            artist.right(command[1])
        elif op == "lt":
            artist.left(command[1])
        elif op == "pu":
            artist.penup()
        elif op == "pd":
            artist.pendown()
        elif op == "repeat":
            for _ in range(command[1]):
                execute(command[2], artist)


def run_with_turtle(source: str) -> None:
    """Parse source and draw it with the stdlib turtle. Click the window to close.

    Args:
        source: Program text from the model or a file.

    Raises:
        ParseError: If the program is invalid.
    """
    import turtle

    commands = parse(source)
    screen = turtle.Screen()
    screen.title("MiniGPT turtle")
    artist = turtle.Turtle()
    artist.speed("fastest")
    execute(commands, artist)
    print("Drawing done. Click the window to close.")
    screen.exitonclick()


# ---------------------------------------------------------------------------
# 3. Synthetic corpus — every program is valid by construction
# ---------------------------------------------------------------------------
def make_program(rng: random.Random | None = None) -> str:
    """Return one random valid program ending with ``end``.

    Args:
        rng: Optional RNG so the corpus can be reproduced from a seed.

    Returns:
        A complete program as text.
    """
    rng = rng or random.Random()
    roll = rng.random()
    if roll < 0.35:
        return _square_unrolled(rng)
    if roll < 0.70:
        return _polygon_repeat(rng)
    if roll < 0.85:
        return _rectangle(rng)
    return _random_walk(rng)


def write_corpus(path: str, n_programs: int = 4000, seed: int = 1337) -> None:
    """Write a character-level training file of concatenated programs.

    Args:
        path: Destination text file.
        n_programs: How many programs to generate.
        seed: RNG seed for a reproducible corpus.
    """
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    rng = random.Random(seed)
    programs = [make_program(rng) for _ in range(n_programs)]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n\n".join(programs))
        handle.write("\n")
    print(f"Wrote {n_programs} programs to {path}")


def _square_unrolled(rng: random.Random) -> str:
    distance = rng.choice(DISTANCES)
    lines = []
    for _ in range(4):
        lines.append(f"fd {distance}")
        lines.append("rt 90")
    lines.append("end")
    return "\n".join(lines)


def _polygon_repeat(rng: random.Random) -> str:
    sides = rng.choice(SIDES)
    distance = rng.choice(DISTANCES)
    angle = 360 // sides
    return f"repeat {sides} [ fd {distance} rt {angle} ]\nend"


def _rectangle(rng: random.Random) -> str:
    wide = rng.choice(DISTANCES)
    high = rng.choice(DISTANCES)
    return "\n".join(
        [
            f"fd {wide}",
            "rt 90",
            f"fd {high}",
            "rt 90",
            f"fd {wide}",
            "rt 90",
            f"fd {high}",
            "rt 90",
            "end",
        ]
    )


def _random_walk(rng: random.Random) -> str:
    lines = []
    for _ in range(rng.randint(4, 8)):
        if rng.random() < 0.6:
            lines.append(f"fd {rng.choice(DISTANCES)}")
        else:
            turn = rng.choice(("rt", "lt"))
            lines.append(f"{turn} {rng.choice(TURN_ANGLES)}")
    lines.append("end")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. CLI
# ---------------------------------------------------------------------------
def main() -> None:
    """Write a training corpus or draw a program file."""
    parser = argparse.ArgumentParser(
        description="Generate a turtle corpus or draw a program with stdlib turtle."
    )
    parser.add_argument(
        "--write-data",
        metavar="PATH",
        help="Write a synthetic training file of valid programs.",
    )
    parser.add_argument(
        "--run",
        metavar="PATH",
        help="Parse a program file and draw it (click the window to close).",
    )
    parser.add_argument("--n-programs", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    if args.write_data:
        write_corpus(args.write_data, args.n_programs, args.seed)
        return
    if args.run:
        with open(args.run, encoding="utf-8") as handle:
            run_with_turtle(handle.read())
        return
    parser.error("pass --write-data data/turtle.txt or --run data/turtle_sample.txt")


if __name__ == "__main__":
    main()
