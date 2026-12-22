"""
Tests for the per-panel condition fields (DESIGN.md §20, item 31 steps 1b and 2):
`condition` on each character entry, and `environment_condition` on the panel.

Character condition is state with a TIMELINE: an injury acquired in one panel
must persist forward until the story changes it. It travels deterministically
inside the character layer, so the Scene Prompt Generator cannot rephrase it
away.
"""

import copy
import os
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pipeline.compiler import PromptCompiler
from pipeline.config import load_config
from pipeline.scene_parser import ScenePlanParser
from scene_producer import SceneProducer

SYSTEM_ROOT = Path(__file__).parent.parent
PROJECT_ROOT = SYSTEM_ROOT / "projects" / "iron-city"
SCENE = PROJECT_ROOT / "scenes" / "c01_s707.yaml"


def _parse(scene_dict):
    import dataclasses
    cfg = dataclasses.replace(
        load_config(PROJECT_ROOT), output_dir=Path(tempfile.mkdtemp()) / "out"
    )
    path = Path(tempfile.mkdtemp()) / "scene.yaml"
    path.write_text(yaml.safe_dump(scene_dict, sort_keys=False))
    return ScenePlanParser(cfg).parse(path), cfg


def _scene(condition=None):
    scene = copy.deepcopy(yaml.safe_load(SCENE.read_text()))
    for panel in scene["panels"].values():
        for entry in panel.get("characters", []):
            if condition is not None:
                entry["condition"] = condition
            else:
                entry.pop("condition", None)
    return scene


class TestSchema:

    def test_condition_accepted(self):
        result, _ = _parse(_scene("bruised left cheek, split lip"))
        assert result.total_panels > 0

    def test_unknown_key_still_rejected(self):
        scene = _scene()
        for panel in scene["panels"].values():
            for entry in panel.get("characters", []):
                entry["mood_ring"] = "gold"
        with pytest.raises(Exception):
            _parse(scene)


class TestParserCarry:

    def test_condition_reaches_every_panel_spec(self):
        result, _ = _parse(_scene("soaked through, hair plastered down"))
        for spec in result.panels:
            for char in spec.panel_spec["characters"]:
                assert char["condition"] == "soaked through, hair plastered down"

    def test_absent_condition_leaves_spec_clean(self):
        result, _ = _parse(_scene())
        for spec in result.panels:
            for char in spec.panel_spec["characters"]:
                assert "condition" not in char


class TestCompilerRender:

    def _prompt(self, condition):
        result, cfg = _parse(_scene(condition))
        compiler = PromptCompiler(cfg)
        compiler.scene_prompt_generator.generate = lambda *a, **k: "We see the rooftop."
        return compiler.compile(result.panels[0].panel_spec).prompt

    def test_condition_renders_deterministically(self):
        prompt = self._prompt("bruised left cheek")
        assert "Current physical condition: bruised left cheek" in prompt

    def test_no_condition_no_clause(self):
        assert "Current physical condition" not in self._prompt(None)


class TestProducerNormalization:

    def test_null_condition_and_costume_are_dropped(self):
        panels = [{
            "description": "d", "environment": "city_exterior",
            "shot_type": "wide", "mood": "calm",
            "characters": [
                {"id": "hood", "costume": None, "condition": None},
                {"id": "alyssa", "costume": "roadwork", "condition": "muddy boots"},
            ],
        }]
        SceneProducer._normalize_panel_characters(panels)
        hood, alyssa = panels[0]["characters"]
        assert hood == {"id": "hood"}
        assert alyssa == {"id": "alyssa", "costume": "roadwork", "condition": "muddy boots"}


class TestEnvironmentCondition:
    """Per-panel damage/debris — distinct from the scene-constant environment_state."""

    ENV_COND = "overturned table, shattered window, papers scattered across the floor"

    def _scene_with_env_condition(self, condition):
        scene = copy.deepcopy(yaml.safe_load(SCENE.read_text()))
        for panel in scene["panels"].values():
            if condition is not None:
                panel["environment_condition"] = condition
            else:
                panel.pop("environment_condition", None)
        return scene

    def test_schema_accepts_it(self):
        result, _ = _parse(self._scene_with_env_condition(self.ENV_COND))
        assert result.total_panels > 0

    def test_parser_carries_it_to_every_panel(self):
        result, _ = _parse(self._scene_with_env_condition(self.ENV_COND))
        for spec in result.panels:
            assert spec.panel_spec["environment_condition"] == self.ENV_COND

    def test_absent_leaves_spec_clean(self):
        result, _ = _parse(self._scene_with_env_condition(None))
        for spec in result.panels:
            assert "environment_condition" not in spec.panel_spec

    def test_compiler_renders_its_own_layer(self):
        result, cfg = _parse(self._scene_with_env_condition(self.ENV_COND))
        compiler = PromptCompiler(cfg)
        compiler.scene_prompt_generator.generate = lambda *a, **k: "We see the bar."
        prompt = compiler.compile(result.panels[0].panel_spec).prompt
        assert f"Environment condition in this panel: {self.ENV_COND}" in prompt

    def test_distinct_from_scene_constant_state(self):
        """Both can appear, and they must not be confused in the prompt."""
        scene = self._scene_with_env_condition(self.ENV_COND)
        scene["environment_state"] = {
            "time_of_day": "night", "sky": "overcast",
            "weather": "rain", "lighting": "dim streetlight",
        }
        result, cfg = _parse(scene)
        compiler = PromptCompiler(cfg)
        compiler.scene_prompt_generator.generate = lambda *a, **k: "We see the bar."
        prompt = compiler.compile(result.panels[0].panel_spec).prompt
        assert "Environment state (constant for the whole scene)" in prompt
        assert "Environment condition in this panel" in prompt

    def test_no_layer_when_absent(self):
        result, cfg = _parse(self._scene_with_env_condition(None))
        compiler = PromptCompiler(cfg)
        compiler.scene_prompt_generator.generate = lambda *a, **k: "We see the bar."
        assert "Environment condition" not in compiler.compile(result.panels[0].panel_spec).prompt

    def test_null_dropped_by_normalization(self):
        panels = [{
            "description": "d", "environment": "city_exterior",
            "shot_type": "wide", "mood": "calm",
            "characters": [{"id": "hood", "costume": None, "condition": None}],
            "environment_condition": None,
        }]
        SceneProducer._normalize_panel_characters(panels)
        assert "environment_condition" not in panels[0]
