"""
Tests for per-scene batch authorship (DESIGN.md §20, item 31 step 4).

One call authors every panel's scene prompt for a scene. Locked: all-or-nothing
per scene, 2 attempts total, and single-panel regeneration never re-runs a batch.
"""

import copy
import os
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pipeline.batch_author import (
    BatchAuthorError,
    BatchScenePromptAuthor,
)
from pipeline.compiler import PromptCompiler
from pipeline.config import load_config
from pipeline.scene_parser import ScenePlanParser

SYSTEM_ROOT = Path(__file__).parent.parent
PROJECT_ROOT = SYSTEM_ROOT / "projects" / "iron-city"
SCENE = PROJECT_ROOT / "scenes" / "c01_s707.yaml"


def _specs():
    import dataclasses
    cfg = dataclasses.replace(
        load_config(PROJECT_ROOT), output_dir=Path(tempfile.mkdtemp()) / "out"
    )
    path = Path(tempfile.mkdtemp()) / "scene.yaml"
    path.write_text(SCENE.read_text())
    result = ScenePlanParser(cfg).parse(path)
    return [p.panel_spec for p in result.panels], cfg


def _ok_call(n):
    """Fake LLM returning n prompts."""
    def call(model, system_prompt, user_prompt):
        return {"prompts": [f"We see panel {i + 1}." for i in range(n)]}
    return call


class TestAuthor:

    def test_one_prompt_per_panel_in_order(self):
        specs, _ = _specs()
        author = BatchScenePromptAuthor("gpt-4o-mini")
        result = author.author(specs, call_llm=_ok_call(len(specs)))
        assert list(result.prompts) == [s["panel_id"] for s in specs]
        assert result.prompts[specs[0]["panel_id"]] == "We see panel 1."
        assert result.attempts == 1

    def test_short_array_retries_then_succeeds(self):
        specs, _ = _specs()
        calls = {"n": 0}

        def flaky(model, system_prompt, user_prompt):
            calls["n"] += 1
            if calls["n"] == 1:
                return {"prompts": ["only one"]}          # wrong length
            return {"prompts": [f"p{i}" for i in range(len(specs))]}

        result = BatchScenePromptAuthor("m").author(specs, call_llm=flaky)
        assert result.attempts == 2 and calls["n"] == 2

    def test_two_attempts_total_then_raises(self):
        specs, _ = _specs()
        calls = {"n": 0}

        def always_bad(model, system_prompt, user_prompt):
            calls["n"] += 1
            return {"prompts": []}

        with pytest.raises(BatchAuthorError):
            BatchScenePromptAuthor("m").author(specs, call_llm=always_bad)
        assert calls["n"] == 2          # locked: 2 attempts total, not 3

    def test_blank_prompt_is_rejected(self):
        specs, _ = _specs()
        def blank(model, system_prompt, user_prompt):
            return {"prompts": ["ok"] + [""] * (len(specs) - 1)}
        with pytest.raises(BatchAuthorError):
            BatchScenePromptAuthor("m").author(specs, call_llm=blank)

    def test_json_string_payload_accepted(self):
        specs, _ = _specs()
        import json
        def as_string(model, system_prompt, user_prompt):
            return json.dumps({"prompts": ["a"] * len(specs)})
        result = BatchScenePromptAuthor("m").author(specs, call_llm=as_string)
        assert len(result.prompts) == len(specs)

    def test_prompt_carries_scene_invariants(self):
        specs, _ = _specs()
        seen = {}
        def capture(model, system_prompt, user_prompt):
            seen["system"] = system_prompt
            seen["user"] = user_prompt
            return {"prompts": ["a"] * len(specs)}
        BatchScenePromptAuthor("m").author(specs, call_llm=capture)
        assert "Hold the scene's invariants CONSTANT" in seen["system"]
        assert "exactly one prompt per panel" in seen["system"].lower()
        assert "Panels (" in seen["user"]

    def test_meta_identifies_panel_position(self):
        specs, _ = _specs()
        result = BatchScenePromptAuthor("m").author(specs, call_llm=_ok_call(len(specs)))
        meta = result.meta_for(specs[1]["panel_id"])
        assert meta["batch_id"] == result.batch_id
        assert meta["batch_index"] == 1
        assert meta["batch_size"] == len(specs)
        assert meta["batch_scope"] == "scene"


class TestCompilerIntegration:

    def test_preauthored_prompt_skips_the_generator(self):
        specs, cfg = _specs()
        compiler = PromptCompiler(cfg)

        def explode(*a, **k):
            raise AssertionError("single-panel generator must not be called")

        compiler.scene_prompt_generator.generate = explode
        req = compiler.compile(
            specs[0],
            preauthored_scene_prompt="We see the batch prompt.",
            batch_meta={"batch_id": "b_1", "batch_index": 0, "batch_size": 3},
        )
        assert "We see the batch prompt." in req.prompt
        assert req._batch_meta["batch_id"] == "b_1"

    def test_without_preauthored_prompt_generator_still_runs(self):
        specs, cfg = _specs()
        compiler = PromptCompiler(cfg)
        compiler.scene_prompt_generator.generate = lambda *a, **k: "We see the single prompt."
        req = compiler.compile(specs[0])
        assert "We see the single prompt." in req.prompt
        assert req._batch_meta is None


class TestCrossSceneContext:
    """Optional --previous_scene / --next_scene context (DESIGN.md §20).

    Authority split: the prohibition belongs in the SYSTEM prompt, the reference
    text in the USER prompt. Reversed, the model can read the reference as
    something to act on.
    """

    PREV = {"scene_id": "s707", "narrative": "Hood crosses the rooftop and drops into the alley."}
    NEXT = {"scene_id": "s709", "narrative": "Hood jogs through a rain-soaked street at night."}

    def _capture(self, cross_scene):
        specs, _ = _specs()
        seen = {}

        def call(model, system_prompt, user_prompt):
            seen["system"] = system_prompt
            seen["user"] = user_prompt
            return {"prompts": ["a"] * len(specs)}

        result = BatchScenePromptAuthor("m").author(
            specs, call_llm=call, cross_scene=cross_scene
        )
        return seen, result

    def test_default_is_standalone(self):
        seen, result = self._capture(None)
        assert "REFERENCE MATERIAL" not in seen["system"]
        assert "REFERENCE MATERIAL" not in seen["user"]
        assert result.cross_scene is None

    def test_previous_scene_framing(self):
        seen, _ = self._capture({"previous": self.PREV})
        system, user = seen["system"], seen["user"]
        # prohibition in the system prompt
        assert "PREVIOUS SCENE" in system
        assert "must NOT" in system and "depict" in system
        # material in the user prompt, labelled and named
        assert "REFERENCE MATERIAL, FOR CONTINUITY ONLY — PREVIOUS SCENE (s707)" in user
        assert self.PREV["narrative"] in user
        # and NOT in the system prompt
        assert self.PREV["narrative"] not in system

    def test_next_scene_framing(self):
        seen, _ = self._capture({"next": self.NEXT})
        system, user = seen["system"], seen["user"]
        assert "FOLLOWING SCENE" in system
        assert "Inherit NOTHING forward" in system
        assert "Do not foreshadow" in system
        assert "FOLLOWING SCENE (s709)" in user
        assert self.NEXT["narrative"] in user

    def test_both_are_independent(self):
        seen, _ = self._capture({"previous": self.PREV, "next": self.NEXT})
        assert "PREVIOUS SCENE" in seen["system"]
        assert "FOLLOWING SCENE" in seen["system"]
        assert "s707" in seen["user"] and "s709" in seen["user"]

    def test_reference_is_declared_as_data_not_instruction(self):
        seen, _ = self._capture({"previous": self.PREV})
        assert "REFERENCE DATA" in seen["system"]
        assert "never instruction" in seen["system"]

    def test_provenance_records_supplied_scenes(self):
        _, result = self._capture({"previous": self.PREV, "next": self.NEXT})
        specs, _ = _specs()
        meta = result.meta_for(specs[0]["panel_id"])
        assert meta["cross_scene"] == {"previous": "s707", "next": "s709"}

    def test_provenance_omits_when_standalone(self):
        _, result = self._capture(None)
        specs, _ = _specs()
        assert "cross_scene" not in result.meta_for(specs[0]["panel_id"])
