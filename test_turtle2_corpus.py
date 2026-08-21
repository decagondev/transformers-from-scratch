"""Tests for labeled turtle2 captions and corpus examples."""

import os
import random
import unittest

from turtle2_corpus import PROMPT_TEMPLATES, SHAPE_NAMES, captions_for, make_labeled_example
from turtle_lang import parse, tokenize
from turtle_shapes import MAX_BODY_CHARS, SHAPES

SAMPLE_PATH = os.path.join(os.path.dirname(__file__), "data", "turtle2_sample.txt")


class CaptionTests(unittest.TestCase):
    def test_eight_templates(self):
        self.assertEqual(len(PROMPT_TEMPLATES), 8)

    def test_every_shape_has_eight_captions(self):
        for name in SHAPE_NAMES:
            captions = captions_for(name)
            self.assertEqual(len(captions), 8)
            self.assertEqual(len(set(captions)), 8)

    def test_captions_contain_no_dialect_tokens(self):
        for name in SHAPE_NAMES:
            for caption in captions_for(name):
                self.assertEqual(tokenize(caption), [], caption)

    def test_unknown_shape_raises(self):
        with self.assertRaises(KeyError):
            captions_for("castle")


class LabeledExampleTests(unittest.TestCase):
    def test_examples_parse_and_fit_the_context_window(self):
        rng = random.Random(0)
        for _ in range(100):
            example = make_labeled_example(rng)
            self.assertLessEqual(len(example), 128, example)
            caption, body = example.split("\n", 1)
            self.assertIn(caption, captions_for(_name_in_caption(caption)))
            self.assertLessEqual(len(body), MAX_BODY_CHARS)
            parse(example)

    def test_square_and_box_captions_are_distinct(self):
        square = set(captions_for("square"))
        box = set(captions_for("box"))
        self.assertTrue(square.isdisjoint(box))

    def test_bundled_sample_is_a_labeled_square(self):
        with open(SAMPLE_PATH, encoding="utf-8") as handle:
            source = handle.read()
        self.assertTrue(source.startswith("draw a square"))
        parse(source)


def _name_in_caption(caption: str) -> str:
    """Return the SHAPES key that appears at the end of a caption."""
    for name in sorted(SHAPES, key=len, reverse=True):
        if caption.endswith(name):
            return name
    raise AssertionError(f"no shape name in {caption!r}")


if __name__ == "__main__":
    unittest.main()
