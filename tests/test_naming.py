"""From bias-naming baselines' names to DOVE's --extra_prompts files."""

import json
from types import SimpleNamespace

from clip_debias.discovery import load_prompt_file
from clip_debias.naming import (
    concept_to_phrase,
    drop_target,
    proposals,
    to_prompts,
    write_variants,
)


def test_concept_to_phrase():
    assert concept_to_phrase("street_s") == "street"
    assert concept_to_phrase("chest_of_drawers") == "chest of drawers"
    assert concept_to_phrase("forest") == "forest"


def test_to_prompts_words_like_dove():
    assert to_prompts(["forest", "a lake", "forest", ""]) == [
        "a photo of forest",
        "a lake",
    ]


def test_drop_target_prefix_rule():
    no_wordnet = SimpleNamespace(synsets=lambda w, pos=None: [])
    kept = drop_target(
        ["blonde", "blond hair", "woman", "lipstick"], ["blond"], no_wordnet
    )
    assert kept == ["woman", "lipstick"]


def test_files_are_read_by_training(tmp_path):
    variants = {
        "auto": (["ocean", "beach"], ["forest"]),
        "empty": ([], ["forest"]),
    }
    stale = tmp_path / "prompts_empty.json"
    stale.write_text("{}")
    report = write_variants("samyna", variants, str(tmp_path), meta=dict(run_dir="x"))
    assert not stale.exists() and report["empty"]["file"] is None
    pairs = load_prompt_file(report["auto"]["file"])
    assert pairs == [(["a photo of ocean", "a photo of beach"], ["a photo of forest"])]
    content = json.loads((tmp_path / "prompts_auto.json").read_text())
    assert content["run_dir"] == "x" and content["method"] == "samyna_auto"
    assert proposals("disc", "auto", ["a"], ["b"])["proposals"][0]["accept"] is True
