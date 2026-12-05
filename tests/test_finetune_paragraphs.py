import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "indian_sample", Path(__file__).parent.parent / "finetune" / "indian_sample.py"
)
indian_sample = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(indian_sample)
paragraphs = indian_sample.paragraphs


def test_short_blocks_join_the_next_one():
    body = "We collect your name and phone number to deliver orders. " * 5
    assert paragraphs(f"## Data we collect\n\n{body}") == [f"## Data we collect\n\n{body}"]


def test_long_blocks_split_at_sentence_ends():
    text = "This sentence is about forty characters. " * 60
    parts = paragraphs(text)
    assert len(parts) > 1
    assert all(len(p) <= indian_sample.MAX_CHARS for p in parts)


def test_a_trailing_short_block_joins_the_one_before():
    body = "x" * 250
    assert paragraphs(f"{body}\n\nContact us.") == [f"{body}\n\nContact us."]
