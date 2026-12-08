"""
Tests for environment_state (DESIGN.md §20, item 31 step 1).

The invariant carrier for ambient world state: authored by producer stage 1,
stored in the scene header, carried into every PanelSpec, and rendered as a
deterministic prompt layer the Scene Prompt Generator cannot drop.
"""

import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pipeline.config import load_config
from pipeline.compiler import PromptCompiler
from pipeline.scene_parser import ScenePlanParser
from pipeline.asset_validation import AssetValidationError

SYSTEM_ROOT = Path(__file__).parent.parent
PROJECT_ROOT = SYSTEM_ROOT / "projects" / "iron-city"
SCENE = PROJECT_ROOT / "scenes" / "c01_s707.yaml"
SCHEMAS = SYSTEM_ROOT / "schemas"

ENV_STATE = {
    "time_of_day": "late afternoon",
    "sky": "clear pale blue grading warm at the horizon",
    "weather": "still, no precipitation",
    "lighting": "low warm key from frame left, long shadows",
}


def _parse_scene(scene_dict: dict):
    """Parse a scene dict against the real project, output redirected to tmp."""
    import dataclasses
    cfg = dataclasses.replace(
        load_config(PROJECT_ROOT), output_dir=Path(tempfile.mkdtemp()) / "out"
    )
    path = Path(tempfile.mkdtemp()) / "scene.yaml"
    path.write_text(yaml.safe_dump(scene_dict, sort_keys=False))
    return ScenePlanParser(cfg).parse(path), cfg


def _scene_with_state(state=None) -> dict:
    scene = copy.deepcopy(yaml.safe_load(SCENE.read_text()))
    if state is not None:
        scene["environment_state"] = state
    return scene


class TestSchema:

    def test_header_accepts_environment_state(self):
        scene = _scene_with_state(ENV_STATE)
        result, _ = _parse_scene(scene)          # schema validation passes
        assert result.total_panels > 0

    def test_scene_without_it_still_parses(self):
        result, _ = _parse_scene(_scene_with_state(None))
        assert result.panels[0].panel_spec["environment_state"] == {}

    def test_speculative_scalar_key_accepted(self):
        state = dict(ENV_STATE, cloud_cover="8 oktas", wind_force=3)
        result, _ = _parse_scene(_scene_with_state(state))
        carried = result.panels[0].panel_spec["environment_state"]
        assert carried["cloud_cover"] == "8 oktas" and carried["wind_force"] == 3

    def test_nested_object_rejected(self):
        bad = dict(ENV_STATE, sky={"colour": "blue"})   # scalars only
        with pytest.raises(Exception):
            _parse_scene(_scene_with_state(bad))


class TestParserCarry:

    def test_every_panel_carries_the_state(self):
        result, _ = _parse_scene(_scene_with_state(ENV_STATE))
        for spec in result.panels:
            assert spec.panel_spec["environment_state"] == ENV_STATE


class TestCompilerLayer:

    def _prompt(self, state) -> str:
        result, cfg = _parse_scene(_scene_with_state(state))
        spec = result.panels[0].panel_spec
        compiler = PromptCompiler(cfg)
        compiler.scene_prompt_generator.generate = lambda *a, **k: "We see the rooftop."
        return compiler.compile(spec).prompt

    def test_layer_renders_generically(self):
        prompt = self._prompt(ENV_STATE)
        assert "Environment state (constant for the whole scene)" in prompt
        assert "time of day: late afternoon" in prompt          # key humanised
        assert "lighting: low warm key from frame left" in prompt

    def test_layer_follows_environment_identity(self):
        prompt = self._prompt(ENV_STATE)
        env_line = prompt.index("rooftop")            # environment identity layer
        assert prompt.index("Environment state") > env_line

    def test_speculative_key_reaches_the_prompt(self):
        prompt = self._prompt(dict(ENV_STATE, cloud_cover="8 oktas"))
        assert "cloud cover: 8 oktas" in prompt

    def test_no_layer_when_absent(self):
        prompt = self._prompt(None)
        assert "Environment state" not in prompt

    def test_spg_receives_state_as_read_only(self):
        result, cfg = _parse_scene(_scene_with_state(ENV_STATE))
        spec = result.panels[0].panel_spec
        compiler = PromptCompiler(cfg)
        seen = {}

        def capture(panel_spec, surrounding_descriptions=None, user_feedback=None, **kw):
            seen["prompt"] = compiler.scene_prompt_generator._build_user_prompt(
                panel_spec, surrounding_descriptions, user_feedback
            )
            return "We see the rooftop."

        compiler.scene_prompt_generator.generate = capture
        compiler.compile(spec)
        assert "fixed for this scene, do not change" in seen["prompt"]
        assert "late afternoon" in seen["prompt"]
