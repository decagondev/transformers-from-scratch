"""Tests for named turtle shape builders."""

import random
import unittest

from turtle_lang import execute, parse
from turtle_shapes import MAX_BODY_CHARS, SHAPES
from test_turtle_lang import FakeTurtle


class ShapeRegistryTests(unittest.TestCase):
    def test_box_shares_the_square_builder(self):
        self.assertIs(SHAPES["box"], SHAPES["square"])

    def test_every_builder_parses_and_stays_short(self):
        rng = random.Random(0)
        for name, builder in SHAPES.items():
            with self.subTest(name=name):
                source = builder(rng)
                self.assertLessEqual(len(source), MAX_BODY_CHARS, source)
                commands = parse(source)
                self.assertTrue(commands)
                execute(commands, FakeTurtle())

    def test_star_uses_the_pentagram_angle(self):
        source = SHAPES["star"](random.Random(0))
        self.assertIn("rt 144", source)

    def test_flower_nests_repeat(self):
        source = SHAPES["flower"](random.Random(1))
        self.assertEqual(source.count("repeat"), 2)


if __name__ == "__main__":
    unittest.main()
