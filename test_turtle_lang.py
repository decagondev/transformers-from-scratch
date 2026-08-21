"""Tests for the turtle dialect: parse, execute, and corpus validity."""

import os
import unittest

from turtle_lang import ParseError, execute, first_program, make_program, parse, tokenize

SAMPLE_PATH = os.path.join(os.path.dirname(__file__), "data", "turtle_sample.txt")


class FakeTurtle:
    """Records drawing calls so tests never open a window."""

    def __init__(self):
        self.log = []

    def forward(self, n):
        self.log.append(("fd", n))

    def backward(self, n):
        self.log.append(("bk", n))

    def right(self, n):
        self.log.append(("rt", n))

    def left(self, n):
        self.log.append(("lt", n))

    def penup(self):
        self.log.append(("pu",))

    def pendown(self):
        self.log.append(("pd",))


class TokenizeTests(unittest.TestCase):
    def test_splits_commands_numbers_and_brackets(self):
        tokens = tokenize("repeat 4 [ fd 50 rt 90 ]\nend")
        self.assertEqual(
            tokens,
            ["repeat", "4", "[", "fd", "50", "rt", "90", "]", "end"],
        )

    def test_is_case_insensitive_and_skips_junk(self):
        tokens = tokenize("FD 50 !!! RT 90")
        self.assertEqual(tokens, ["fd", "50", "rt", "90"])

    def test_keywords_are_whole_words(self):
        self.assertEqual(tokenize("friend left repeatable"), [])


class ParseTests(unittest.TestCase):
    def test_unrolled_square(self):
        source = "\n".join(["fd 50", "rt 90"] * 4 + ["end"])
        commands = parse(source)
        self.assertEqual(commands, [("fd", 50), ("rt", 90)] * 4)

    def test_repeat_polygon(self):
        commands = parse("repeat 4 [ fd 50 rt 90 ]\nend")
        self.assertEqual(
            commands,
            [("repeat", 4, [("fd", 50), ("rt", 90)])],
        )

    def test_stops_at_end_and_ignores_trailing_tokens(self):
        commands = parse("fd 20\nend\nfd 99")
        self.assertEqual(commands, [("fd", 20)])

    def test_pen_commands(self):
        commands = parse("pu\nfd 20\npd\nend")
        self.assertEqual(commands, [("pu",), ("fd", 20), ("pd",)])

    def test_rejects_unknown_token(self):
        with self.assertRaises(ParseError):
            parse("go 50\nend")

    def test_rejects_missing_number(self):
        with self.assertRaises(ParseError):
            parse("fd\nend")

    def test_rejects_unclosed_repeat(self):
        with self.assertRaises(ParseError):
            parse("repeat 4 [ fd 50 rt 90\nend")

    def test_rejects_empty_program(self):
        with self.assertRaises(ParseError):
            parse("end")

    def test_labeled_caption_is_ignored(self):
        source = "draw a square\nrepeat 4 [ fd 50 rt 90 ]\nend"
        self.assertEqual(
            parse(source),
            [("repeat", 4, [("fd", 50), ("rt", 90)])],
        )


class FirstProgramTests(unittest.TestCase):
    def test_truncates_through_end(self):
        source = "fd 50\nend\nGARBAGE"
        self.assertEqual(first_program(source), "fd 50\nend")

    def test_returns_stripped_text_when_end_missing(self):
        self.assertEqual(first_program("  fd 50  "), "fd 50")


class ExecuteTests(unittest.TestCase):
    def test_repeat_unrolls_onto_the_artist(self):
        artist = FakeTurtle()
        execute(parse("repeat 4 [ fd 50 rt 90 ]\nend"), artist)
        self.assertEqual(artist.log, [("fd", 50), ("rt", 90)] * 4)

    def test_nested_repeat(self):
        artist = FakeTurtle()
        execute(parse("repeat 2 [ repeat 2 [ fd 10 ] ]\nend"), artist)
        self.assertEqual(artist.log, [("fd", 10)] * 4)


class CorpusTests(unittest.TestCase):
    def test_bundled_sample_parses_and_draws_a_square(self):
        with open(SAMPLE_PATH, encoding="utf-8") as handle:
            source = handle.read()
        artist = FakeTurtle()
        execute(parse(source), artist)
        self.assertEqual(artist.log, [("fd", 50), ("rt", 90)] * 4)

    def test_every_generated_program_parses(self):
        import random

        rng = random.Random(0)
        for _ in range(50):
            source = make_program(rng)
            commands = parse(source)
            self.assertTrue(commands)
            execute(commands, FakeTurtle())


if __name__ == "__main__":
    unittest.main()
