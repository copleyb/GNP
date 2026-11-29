"""
Tests for the regeneration control system (orchestrator.py + compiler.py).

Covers:
- Category inference (replay, reroll, revise, regenerate)
- PanelSpec patching (non-destructive)
- Structured diff computation
- Scene prompt mode determination
- Compile-for-replay (no LLM call)
- Preservation mode (prior prompt + diff)
- Full regenerate_panel for each category
- Auto-regeneration loop
- Provenance recording with regeneration metadata
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pipeline.config import load_config
from pipeline.compiler import PromptCompiler, GenerationRequest
from pipeline.orchestrator import Orchestrator, PanelResult
from pipeline.provenance import ProvenanceStore
from pipeline.backend import GenerationResult

SYSTEM_ROOT = Path(__file__).parent.parent
PROJECT_ROOT = Path(__file__).parent.parent / "projects" / "iron-city"


# -- Fixtures ----------------------------------------------------------------

@pytest.fixture
def config():
    return load_config(str(PROJECT_ROOT))


FIXTURES_DIR = SYSTEM_ROOT / "tests" / "fixtures"


@pytest.fixture
def panel_spec():
    """Single-character fixture PanelSpec (alyssa, default costume)."""
    with (FIXTURES_DIR / "fixture_single_char.panelspec.json").open() as f:
        return json.load(f)


@pytest.fixture
def multi_char_spec():
    """Multi-character fixture PanelSpec (alyssa + hood)."""
    with (FIXTURES_DIR / "fixture_multi_char.panelspec.json").open() as f:
        return json.load(f)


# -- Mock helpers ------------------------------------------------------------

MOCK_SCENE_PROMPT = "We see a character in a room, warm light filtering through blinds."
MOCK_PRESERVATION_PROMPT = "We see a character in a room, warm light filtering through blinds, now with a dutch angle perspective."


def mock_call_llm(model, system_prompt, user_prompt):
    return MOCK_SCENE_PROMPT


def mock_call_llm_preservation(model, system_prompt, user_prompt):
    # Verify preservation context is present in the user prompt
    assert "PREVIOUS SCENE PROMPT" in user_prompt
    assert "REQUESTED CHANGES" in user_prompt
    return MOCK_PRESERVATION_PROMPT


def make_mock_backend(output_bytes=b"fake-png-data", status="success"):
    """Create a mock backend that returns a fake GenerationResult."""
    mock = MagicMock()
    mock.generate.return_value = GenerationResult(
        status=status,
        output_bytes=output_bytes if status == "success" else None,
        api_response_id="mock-resp-123",
        model="gpt-image-2",
        error=None if status == "success" else "Mock error",
    )
    return mock


# -- Category inference tests ------------------------------------------------

class TestCategoryInference:
    """Tests for Orchestrator._infer_category()."""

    def test_no_overrides_is_replay(self):
        assert Orchestrator._infer_category({}) == "replay"

    def test_seed_only_is_reroll(self):
        assert Orchestrator._infer_category({"seed": 42}) == "reroll"

    def test_quality_only_is_reroll(self):
        assert Orchestrator._infer_category({"quality": "high"}) == "reroll"

    def test_thinking_only_is_reroll(self):
        assert Orchestrator._infer_category({"thinking": "high"}) == "reroll"

    def test_feedback_only_is_revise(self):
        assert Orchestrator._infer_category({"feedback": "warmer"}) == "revise"

    def test_fresh_prompt_only_is_revise(self):
        assert Orchestrator._infer_category({"fresh_prompt": True}) == "revise"

    def test_scene_prompt_only_is_revise(self):
        assert Orchestrator._infer_category({"scene_prompt": "custom text"}) == "revise"

    def test_costume_only_is_regenerate(self):
        assert Orchestrator._infer_category({"costume": "morning_routine"}) == "regenerate"

    def test_shot_type_only_is_regenerate(self):
        assert Orchestrator._infer_category({"shot_type": "dutch_angle"}) == "regenerate"

    def test_mood_only_is_regenerate(self):
        assert Orchestrator._infer_category({"mood": "tense"}) == "regenerate"

    def test_description_only_is_regenerate(self):
        assert Orchestrator._infer_category({"description": "new desc"}) == "regenerate"

    def test_priority_panelspec_over_scene_prompt(self):
        # Both costume and feedback → regenerate (deeper layer wins)
        overrides = {"costume": "morning_routine", "feedback": "warmer"}
        assert Orchestrator._infer_category(overrides) == "regenerate"

    def test_priority_scene_prompt_over_backend(self):
        # Both feedback and seed → revise (deeper layer wins)
        overrides = {"feedback": "warmer", "seed": 42}
        assert Orchestrator._infer_category(overrides) == "revise"

    def test_compose_all_layers(self):
        overrides = {
            "costume": "morning_routine",
            "feedback": "warmer",
            "seed": 42,
            "thinking": "high",
        }
        assert Orchestrator._infer_category(overrides) == "regenerate"


# -- PanelSpec patching tests ------------------------------------------------

class TestPanelSpecPatching:
    """Tests for Orchestrator._apply_panelspec_patches()."""

    @pytest.fixture
    def orchestrator(self, config):
        """Create a real Orchestrator instance for patching tests."""
        return Orchestrator(config)

    def test_shot_type_patch(self, orchestrator, panel_spec):
        overrides = {"shot_type": "dutch_angle"}
        patched = orchestrator._apply_panelspec_patches(panel_spec, overrides)
        assert patched["shot_type"] == "dutch_angle"
        # Original unchanged
        assert panel_spec["shot_type"] != "dutch_angle"

    def test_mood_patch(self, orchestrator, panel_spec):
        overrides = {"mood": "tense"}
        patched = orchestrator._apply_panelspec_patches(panel_spec, overrides)
        assert patched["mood"] == "tense"

    def test_description_patch(self, orchestrator, panel_spec):
        original_desc = panel_spec["description"]
        overrides = {"description": "A completely new scene."}
        patched = orchestrator._apply_panelspec_patches(panel_spec, overrides)
        assert patched["description"] == "A completely new scene."
        assert panel_spec["description"] == original_desc

    def test_no_patches_returns_copy(self, orchestrator, panel_spec):
        patched = orchestrator._apply_panelspec_patches(panel_spec, {})
        assert patched == panel_spec
        assert patched is not panel_spec  # different object

    def test_costume_patch_filters_refs(self, orchestrator, multi_char_spec):
        """Costume patch updates variants and refs for characters that have
        the variant; characters without it fall back to default WITH a
        warning (per DESIGN.md costume design). The warning is asserted
        here, not leaked to the suite."""
        overrides = {"costume": "morning_routine"}
        with pytest.warns(UserWarning, match="hood.*morning_routine"):
            patched = orchestrator._apply_panelspec_patches(multi_char_spec, overrides)

        # alyssa has the morning_routine variant: updated, refs filtered
        alyssa = next(
            c for c in patched["characters"] if c["character_id"] == "alyssa"
        )
        assert alyssa["costume_variant"] == "morning_routine"
        assert alyssa["references"], "morning_routine refs should exist"
        for ref in alyssa["references"]:
            assert ref.get("costume") == "morning_routine"

        # hood has no morning_routine variant: falls back to default
        hood = next(
            c for c in patched["characters"] if c["character_id"] == "hood"
        )
        assert hood["costume_variant"] == "default"
        for ref in hood["references"]:
            assert ref.get("costume") == "default"

    def test_non_destructive(self, orchestrator, panel_spec):
        """Original PanelSpec is never modified."""
        original = json.dumps(panel_spec, sort_keys=True)
        overrides = {"shot_type": "dutch_angle", "mood": "tense", "description": "new"}
        orchestrator._apply_panelspec_patches(panel_spec, overrides)
        assert json.dumps(panel_spec, sort_keys=True) == original


# -- Structured diff tests ---------------------------------------------------

class TestComputeDiff:
    """Tests for Orchestrator._compute_diff()."""

    def test_empty_overrides_empty_diff(self, panel_spec):
        diff = Orchestrator._compute_diff(panel_spec, {})
        assert diff == {}

    def test_shot_type_diff(self, panel_spec):
        original = panel_spec["shot_type"]
        diff = Orchestrator._compute_diff(panel_spec, {"shot_type": "dutch_angle"})
        assert diff["shot_type"] == {"from": original, "to": "dutch_angle"}

    def test_mood_diff(self, panel_spec):
        original = panel_spec["mood"]
        diff = Orchestrator._compute_diff(panel_spec, {"mood": "tense"})
        assert diff["mood"] == {"from": original, "to": "tense"}

    def test_description_diff(self, panel_spec):
        original = panel_spec["description"]
        diff = Orchestrator._compute_diff(panel_spec, {"description": "new"})
        assert diff["description"] == {"from": original, "to": "new"}

    def test_feedback_in_diff(self, panel_spec):
        diff = Orchestrator._compute_diff(panel_spec, {"feedback": "warmer"})
        assert diff["feedback"] == "warmer"

    def test_composed_diff(self, panel_spec):
        overrides = {"shot_type": "dutch_angle", "feedback": "darker"}
        diff = Orchestrator._compute_diff(panel_spec, overrides)
        assert "shot_type" in diff
        assert "feedback" in diff
        assert diff["shot_type"]["to"] == "dutch_angle"
        assert diff["feedback"] == "darker"

    def test_seed_not_in_diff(self, panel_spec):
        """Backend overrides don't appear in the diff (not scene-prompt relevant)."""
        diff = Orchestrator._compute_diff(panel_spec, {"seed": 42})
        assert "seed" not in diff


# -- Scene prompt mode tests -------------------------------------------------

class TestScenePromptMode:
    """Tests for Orchestrator._determine_scene_prompt_mode()."""

    def test_no_flags_is_preservation(self):
        assert Orchestrator._determine_scene_prompt_mode({}) == "preservation"

    def test_feedback_is_preservation_with_feedback(self):
        assert Orchestrator._determine_scene_prompt_mode({"feedback": "warmer"}) == "preservation_with_feedback"

    def test_fresh_prompt_is_cold_start(self):
        assert Orchestrator._determine_scene_prompt_mode({"fresh_prompt": True}) == "cold_start"

    def test_scene_prompt_is_direct(self):
        assert Orchestrator._determine_scene_prompt_mode({"scene_prompt": "custom"}) == "direct"


# -- Compile-for-replay tests ------------------------------------------------

class TestCompileForReplay:
    """Tests for PromptCompiler.compile_for_replay()."""

    def test_replay_uses_stored_prompt(self, config, panel_spec):
        compiler = PromptCompiler(config)
        stored = "This is the exact stored prompt from provenance."
        req = compiler.compile_for_replay(panel_spec, stored_prompt=stored)

        assert req.prompt == stored
        assert req.panel_id == panel_spec["panel_id"]
        assert req.model == config.image_generation.model

    def test_replay_seed_override(self, config, panel_spec):
        compiler = PromptCompiler(config)
        req = compiler.compile_for_replay(panel_spec, "stored prompt", seed=42)
        assert req.seed == 42

    def test_replay_quality_override(self, config, panel_spec):
        compiler = PromptCompiler(config)
        req = compiler.compile_for_replay(panel_spec, "stored prompt", quality="high")
        assert req.quality == "high"

    def test_replay_thinking_override(self, config, panel_spec):
        compiler = PromptCompiler(config)
        req = compiler.compile_for_replay(panel_spec, "stored prompt", thinking="high")
        assert req.thinking == "high"

    def test_replay_no_overrides_uses_config_defaults(self, config, panel_spec):
        compiler = PromptCompiler(config)
        req = compiler.compile_for_replay(panel_spec, "stored prompt")
        assert req.seed == config.image_generation.seed
        assert req.quality == config.image_generation.quality
        assert req.thinking == config.image_generation.thinking

    def test_replay_has_reference_images(self, config, panel_spec):
        compiler = PromptCompiler(config)
        req = compiler.compile_for_replay(panel_spec, "stored prompt")
        assert len(req.reference_images) > 0

    def test_replay_no_llm_call(self, config, panel_spec):
        """compile_for_replay must not make any LLM call."""
        compiler = PromptCompiler(config)
        # If this works without any mock, no LLM call was made
        req = compiler.compile_for_replay(panel_spec, "stored prompt")
        assert req.prompt == "stored prompt"


# -- Preservation mode tests -------------------------------------------------

class TestPreservationMode:
    """Tests for ScenePromptGenerator preservation mode."""

    def test_preservation_system_prompt_differs(self, config):
        gen = PromptCompiler(config).scene_prompt_generator
        normal = gen._build_system_prompt()
        preservation = gen._build_preservation_system_prompt()
        assert normal != preservation
        assert "revising" in preservation.lower()

    def test_preservation_user_prompt_includes_prior(self, config, panel_spec):
        gen = PromptCompiler(config).scene_prompt_generator
        prior = "The previous scene prompt text."
        diff = {"shot_type": {"from": "wide", "to": "dutch_angle"}}
        prompt = gen._build_preservation_user_prompt(
            panel_spec, None, prior, diff
        )
        assert "PREVIOUS SCENE PROMPT" in prompt
        assert prior in prompt
        assert "REQUESTED CHANGES" in prompt
        assert "shot_type" in prompt
        assert "dutch_angle" in prompt

    def test_preservation_with_feedback(self, config, panel_spec):
        gen = PromptCompiler(config).scene_prompt_generator
        prior = "The previous scene prompt."
        diff = {"feedback": "make it darker"}
        prompt = gen._build_preservation_user_prompt(
            panel_spec, None, prior, diff, feedback="make it darker"
        )
        assert "DIRECTOR'S NOTE" in prompt

    def test_compile_with_preservation_context(self, config, panel_spec):
        """compile() with preservation_context calls LLM in preservation mode."""
        compiler = PromptCompiler(config)
        ctx = {
            "prior_prompt": "Old scene prompt.",
            "change_summary": {"shot_type": {"from": "wide", "to": "dutch_angle"}},
        }
        called_with = {}

        def tracking_mock(model, system_prompt, user_prompt):
            called_with["system"] = system_prompt
            called_with["user"] = user_prompt
            return "Revised scene prompt."

        req = compiler.compile(
            panel_spec,
            call_llm=tracking_mock,
            preservation_context=ctx,
        )

        assert "revising" in called_with["system"].lower()
        assert "PREVIOUS SCENE PROMPT" in called_with["user"]
        assert "Old scene prompt." in called_with["user"]
        assert "dutch_angle" in called_with["user"]
        assert req.prompt != "Old scene prompt."  # new prompt, not the old one


# -- regenerate_panel integration tests --------------------------------------

class TestRegeneratePanel:
    """Integration tests for Orchestrator.regenerate_panel() with mocked backend."""

    @pytest.fixture
    def orchestrator(self, config, tmp_path):
        """Orchestrator with mock backend and temp output dir."""
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend
        # Override output dir to temp
        orch.config.__dataclass_params__ = orch.config.__dataclass_params__  # frozen check
        return orch

    def test_replay_no_prior_record_falls_back(self, config, panel_spec, tmp_path, monkeypatch):
        """Replay with no prior provenance falls back to cold start."""
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend

        # Monkeypatch provenance to return no records
        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = None
        orch.provenance.get_latest_attempt_number.return_value = 0
        orch.provenance.get_next_attempt_number.return_value = 1

        # Monkeypatch _write_output and _post_process to avoid file I/O
        orch._write_output = MagicMock(return_value=tmp_path / "output.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=1)

        result = orch.regenerate_panel(panel_spec, overrides={}, call_llm=mock_call_llm)

        assert result.status == "success"
        assert result.panel_id == panel_spec["panel_id"]
        # Should have made a backend call
        assert mock_backend.generate.called

    def test_reroll_with_seed_override(self, config, panel_spec, tmp_path):
        """Reroll applies seed override to the GenerationRequest."""
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend

        # Set up provenance with a prior record
        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {
                "prompt": "Stored prompt text.",
                "model": "gpt-image-2",
                "size": "1024x1024",
                "quality": "medium",
                "thinking": "medium",
                "seed": 100,
            },
            "scene_prompt": {"output": "Stored prompt text."},
        }
        orch.provenance.get_latest_attempt_number.return_value = 1

        orch._write_output = MagicMock(return_value=tmp_path / "output.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)

        result = orch.regenerate_panel(panel_spec, overrides={"seed": 42})

        assert result.status == "success"
        # Check the backend received a request with seed=42
        gen_request = mock_backend.generate.call_args[0][0]
        assert gen_request.seed == 42

    def test_reroll_with_quality_override(self, config, panel_spec, tmp_path):
        """Reroll applies quality override."""
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend

        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {
                "prompt": "Stored prompt.",
                "model": "gpt-image-2",
                "size": "1024x1024",
                "quality": "medium",
                "thinking": "medium",
                "seed": 100,
            },
            "scene_prompt": {"output": "Stored prompt."},
        }
        orch.provenance.get_latest_attempt_number.return_value = 1

        orch._write_output = MagicMock(return_value=tmp_path / "output.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)

        orch.regenerate_panel(panel_spec, overrides={"quality": "high"})

        gen_request = mock_backend.generate.call_args[0][0]
        assert gen_request.quality == "high"

    def test_revise_with_feedback(self, config, panel_spec, tmp_path):
        """Revise with feedback uses preservation mode."""
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend

        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {
                "prompt": "Old compiled prompt.",
                "model": "gpt-image-2",
                "size": "1024x1024",
                "quality": "medium",
                "thinking": "medium",
                "seed": 100,
            },
            "scene_prompt": {"output": "Old scene prompt text."},
        }
        orch.provenance.get_latest_attempt_number.return_value = 1

        orch._write_output = MagicMock(return_value=tmp_path / "output.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)

        def mock_llm(model, system_prompt, user_prompt):
            assert "revising" in system_prompt.lower()
            assert "PREVIOUS SCENE PROMPT" in user_prompt
            assert "Old scene prompt text." in user_prompt
            assert "DIRECTOR'S NOTE" in user_prompt
            return "Revised prompt with warmer lighting."

        result = orch.regenerate_panel(
            panel_spec,
            overrides={"feedback": "warmer lighting"},
            call_llm=mock_llm,
        )

        assert result.status == "success"

    def test_revise_with_fresh_prompt(self, config, panel_spec, tmp_path):
        """Revise with --fresh-prompt runs cold start (no preservation context)."""
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend

        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {
                "prompt": "Old prompt.",
                "model": "gpt-image-2",
                "size": "1024x1024",
                "quality": "medium",
                "thinking": "medium",
                "seed": 100,
            },
            "scene_prompt": {"output": "Old scene prompt."},
        }
        orch.provenance.get_latest_attempt_number.return_value = 1

        orch._write_output = MagicMock(return_value=tmp_path / "output.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)

        def mock_llm(model, system_prompt, user_prompt):
            # Cold start: normal system prompt, no preservation context
            assert "revising" not in system_prompt.lower()
            assert "PREVIOUS SCENE PROMPT" not in user_prompt
            return "Fresh cold start prompt."

        result = orch.regenerate_panel(
            panel_spec,
            overrides={"fresh_prompt": True},
            call_llm=mock_llm,
        )

        assert result.status == "success"

    def test_revise_with_scene_prompt_direct(self, config, panel_spec, tmp_path):
        """Revise with --scene-prompt uses direct text, no LLM call."""
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend

        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {
                "prompt": "Old prompt.",
                "model": "gpt-image-2",
                "size": "1024x1024",
                "quality": "medium",
                "thinking": "medium",
                "seed": 100,
            },
            "scene_prompt": {"output": "Old scene prompt."},
        }
        orch.provenance.get_latest_attempt_number.return_value = 1

        orch._write_output = MagicMock(return_value=tmp_path / "output.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)

        # No call_llm provided — if LLM is called, it'll try real API and fail
        # With direct mode, the mock intercepts and returns the text
        result = orch.regenerate_panel(
            panel_spec,
            overrides={"scene_prompt": "Direct custom scene text."},
        )

        assert result.status == "success"
        gen_request = mock_backend.generate.call_args[0][0]
        # The direct scene prompt should be in the compiled prompt
        assert "Direct custom scene text." in gen_request.prompt

    def test_regenerate_with_shot_type(self, config, panel_spec, tmp_path):
        """Regenerate patches PanelSpec and runs full pipeline."""
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend

        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {
                "prompt": "Old prompt.",
                "model": "gpt-image-2",
                "size": "1024x1024",
                "quality": "medium",
                "thinking": "medium",
                "seed": 100,
            },
            "scene_prompt": {"output": "Old scene prompt."},
        }
        orch.provenance.get_latest_attempt_number.return_value = 1

        orch._write_output = MagicMock(return_value=tmp_path / "output.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)

        result = orch.regenerate_panel(
            panel_spec,
            overrides={"shot_type": "dutch_angle"},
            call_llm=mock_call_llm,
        )

        assert result.status == "success"
        # The compiled prompt should contain the patched shot type context
        gen_request = mock_backend.generate.call_args[0][0]
        # Shot type is in layer 2, should be in the prompt
        assert "dutch_angle" in gen_request.prompt

    def test_compose_all_overrides(self, config, panel_spec, tmp_path):
        """All override categories compose into a single regeneration."""
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend

        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {
                "prompt": "Old prompt.",
                "model": "gpt-image-2",
                "size": "1024x1024",
                "quality": "medium",
                "thinking": "medium",
                "seed": 100,
            },
            "scene_prompt": {"output": "Old scene prompt."},
        }
        orch.provenance.get_latest_attempt_number.return_value = 1

        orch._write_output = MagicMock(return_value=tmp_path / "output.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)

        overrides = {
            "shot_type": "dutch_angle",
            "feedback": "darker mood",
            "seed": 999,
            "thinking": "high",
        }

        def mock_llm(model, system_prompt, user_prompt):
            assert "revising" in system_prompt.lower()
            return "Composed regeneration prompt."

        result = orch.regenerate_panel(
            panel_spec,
            overrides=overrides,
            call_llm=mock_llm,
        )

        assert result.status == "success"
        gen_request = mock_backend.generate.call_args[0][0]
        assert gen_request.seed == 999
        assert gen_request.thinking == "high"
        assert "dutch_angle" in gen_request.prompt


# -- Auto-regeneration tests -------------------------------------------------

class TestAutoRegeneration:
    """Tests for Orchestrator.auto_regenerate_panel()."""

    def test_auto_regen_attempt2_is_reroll(self, config, panel_spec, tmp_path):
        """First auto-regen (attempt 2) should be reroll (no overrides)."""
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend

        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {
                "prompt": "Stored prompt.",
                "model": "gpt-image-2",
                "size": "1024x1024",
                "quality": "medium",
                "thinking": "medium",
                "seed": 100,
            },
            "scene_prompt": {"output": "Stored scene prompt."},
        }
        orch.provenance.get_latest_attempt_number.return_value = 1  # attempt 1 done

        orch._write_output = MagicMock(return_value=tmp_path / "output.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)

        result = orch.auto_regenerate_panel(panel_spec, max_attempts=3)

        assert result.status == "success"
        # Should have used the stored prompt (replay/reroll, no LLM call)
        gen_request = mock_backend.generate.call_args[0][0]
        assert gen_request.prompt == "Stored prompt."

    def test_auto_regen_respects_max_attempts(self, config, panel_spec):
        """Auto-regen does not exceed max_attempts."""
        mock_backend = make_mock_backend(status="failure", output_bytes=None)
        orch = Orchestrator(config)
        orch.backend = mock_backend

        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {
                "prompt": "Stored.",
                "model": "gpt-image-2",
                "size": "1024x1024",
                "quality": "medium",
                "thinking": "medium",
                "seed": 100,
            },
            "scene_prompt": {"output": "Stored."},
        }
        orch.provenance.get_latest_attempt_number.return_value = 3  # already at 3

        orch._write_output = MagicMock()
        orch._post_process = MagicMock(return_value=(None, None))
        orch._next_attempt_number = MagicMock(return_value=4)

        result = orch.auto_regenerate_panel(panel_spec, max_attempts=3)

        assert result.status == "failure"


# -- Provenance recording tests ----------------------------------------------

class TestRegenerationProvenance:
    """Tests for regeneration metadata in provenance records."""

    def test_replay_records_category(self, config, panel_spec, tmp_path):
        """Replay records regeneration_category in provenance."""
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend

        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {
                "prompt": "Stored.",
                "model": "gpt-image-2",
                "size": "1024x1024",
                "quality": "medium",
                "thinking": "medium",
                "seed": 100,
            },
            "scene_prompt": {"output": "Stored."},
        }
        orch.provenance.get_latest_attempt_number.return_value = 1

        orch._write_output = MagicMock(return_value=tmp_path / "output.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)

        orch.regenerate_panel(panel_spec, overrides={})

        # Check provenance.append was called with regeneration metadata
        append_call = orch.provenance.append.call_args[0][0]
        assert append_call["regeneration_category"] == "replay"
        assert append_call["overrides"] == {}
        assert append_call["scene_prompt"]["mode"] == "reused"
        assert append_call["scene_prompt"]["regenerated"] is False

    def test_reroll_records_category_and_overrides(self, config, panel_spec, tmp_path):
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend

        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {
                "prompt": "Stored.",
                "model": "gpt-image-2",
                "size": "1024x1024",
                "quality": "medium",
                "thinking": "medium",
                "seed": 100,
            },
            "scene_prompt": {"output": "Stored."},
        }
        orch.provenance.get_latest_attempt_number.return_value = 1

        orch._write_output = MagicMock(return_value=tmp_path / "output.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)

        orch.regenerate_panel(panel_spec, overrides={"seed": 42, "quality": "high"})

        append_call = orch.provenance.append.call_args[0][0]
        assert append_call["regeneration_category"] == "reroll"
        assert append_call["overrides"]["seed"] == 42
        assert append_call["overrides"]["quality"] == "high"

    def test_revise_records_preservation_mode(self, config, panel_spec, tmp_path):
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend

        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {
                "prompt": "Old.",
                "model": "gpt-image-2",
                "size": "1024x1024",
                "quality": "medium",
                "thinking": "medium",
                "seed": 100,
            },
            "scene_prompt": {"output": "Old scene prompt."},
        }
        orch.provenance.get_latest_attempt_number.return_value = 1

        orch._write_output = MagicMock(return_value=tmp_path / "output.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)

        orch.regenerate_panel(
            panel_spec,
            overrides={"feedback": "warmer"},
            call_llm=mock_call_llm,
        )

        append_call = orch.provenance.append.call_args[0][0]
        assert append_call["regeneration_category"] == "revise"
        assert append_call["scene_prompt"]["mode"] == "preservation_with_feedback"
        assert append_call["scene_prompt"]["regenerated"] is True
        assert "preservation_context" in append_call["scene_prompt"]
        assert append_call["scene_prompt"]["preservation_context"]["prior_prompt"] == "Old scene prompt."


# -- Effective PanelSpec preservation (per-attempt state chaining) ------------

def _seed_record(store, panel_id, attempt, spec, scene_output="Old scene prompt.",
                 prompt="Old prompt."):
    """Append a minimal but valid Generation Record to a real store."""
    record = {
        "record_id": f"{panel_id}_attempt_{attempt:03d}",
        "panel_id": panel_id,
        "attempt_number": attempt,
        "timestamp_utc": "2026-09-02T00:00:00Z",
        "compiler": {"version": "1.0.0", "prompt_hash": "sha256:seed..."},
        "generation_request": {
            "model": "gpt-image-2",
            "prompt": prompt,
            "size": "1024x1024",
            "quality": "medium",
            "thinking": "medium",
            "seed": 100,
            "n": 1,
        },
        "outcome": {
            "status": "success",
            "output_file": f"output/{panel_id}_attempt_{attempt:03d}.png",
            "api_response_id": None,
        },
        "post_processing": {"crop": {"applied": False}},
        "scene_prompt": {
            "model": "gpt-4o-mini",
            "context_profile": "default_v1",
            "output": scene_output,
        },
    }
    if spec is not None:
        record["effective_panelspec"] = spec
    store.append(record)
    return record


def _make_orch_with_real_store(config, tmp_path):
    """Orchestrator with a real ProvenanceStore in tmp_path."""
    orch = Orchestrator(config)
    orch.backend = make_mock_backend()
    orch.provenance = ProvenanceStore(tmp_path)
    orch._write_output = MagicMock(return_value=tmp_path / "out.png")
    orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
    # Use the store's real numbering so records interleave correctly
    # with seeded records (read_all sorts by attempt_number).
    orch._next_attempt_number = lambda pid: orch.provenance.get_next_attempt_number(pid)
    return orch


class TestEffectivePanelspecRecording:
    """Each attempt records the spec it was compiled against."""

    def test_regenerate_records_patched_spec(self, config, panel_spec, tmp_path):
        orch = Orchestrator(config)
        orch.backend = make_mock_backend()
        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {"prompt": "Old.", "model": "gpt-image-2",
                                   "size": "1024x1024", "quality": "medium",
                                   "thinking": "medium", "seed": 100},
            "scene_prompt": {"output": "Old scene prompt."},
        }
        orch._write_output = MagicMock(return_value=tmp_path / "out.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)

        orch.regenerate_panel(
            panel_spec,
            overrides={"shot_type": "dutch_angle"},
            call_llm=mock_call_llm,
        )

        append_call = orch.provenance.append.call_args[0][0]
        assert append_call["effective_panelspec"]["shot_type"] == "dutch_angle"
        # Unpatched fields pass through unchanged
        assert append_call["effective_panelspec"]["mood"] == panel_spec["mood"]
        assert append_call["effective_panelspec"]["description"] == panel_spec["description"]

    def test_revise_records_branch_spec(self, config, panel_spec, tmp_path):
        orch = Orchestrator(config)
        orch.backend = make_mock_backend()
        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {"prompt": "Old.", "model": "gpt-image-2",
                                   "size": "1024x1024", "quality": "medium",
                                   "thinking": "medium", "seed": 100},
            "scene_prompt": {"output": "Old scene prompt."},
        }
        orch._write_output = MagicMock(return_value=tmp_path / "out.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)

        orch.regenerate_panel(
            panel_spec,
            overrides={"feedback": "warmer"},
            call_llm=mock_call_llm,
        )

        append_call = orch.provenance.append.call_args[0][0]
        # Revise (no PanelSpec overrides): effective spec == branch spec == disk spec
        assert append_call["effective_panelspec"] == panel_spec

    def test_initial_generation_records_disk_spec(self, config, panel_spec, tmp_path):
        orch = Orchestrator(config)
        orch.backend = make_mock_backend()
        orch.provenance = MagicMock()
        orch._write_output = MagicMock(return_value=tmp_path / "out.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=1)

        result = orch.generate_panel(panel_spec, call_llm=mock_call_llm)
        assert result.status == "success"

        append_call = orch.provenance.append.call_args[0][0]
        assert append_call["effective_panelspec"] == panel_spec


class TestEffectivePanelspecChaining:
    """Overrides chain across regeneration calls via the effective spec."""

    def test_shot_type_chains_to_next_revise(self, config, panel_spec, tmp_path):
        orch = _make_orch_with_real_store(config, tmp_path)
        panel_id = panel_spec["panel_id"]
        _seed_record(orch.provenance, panel_id, 1, panel_spec)

        # Attempt 2: regenerate with a shot-type override
        orch.regenerate_panel(
            panel_spec,
            overrides={"shot_type": "dutch_angle"},
            call_llm=mock_call_llm,
        )
        records = orch.provenance.read_all(panel_id)
        assert records[-1]["effective_panelspec"]["shot_type"] == "dutch_angle"

        # Attempt 3: revise with feedback only — must inherit dutch_angle
        orch.regenerate_panel(
            panel_spec,
            overrides={"feedback": "darker mood"},
            call_llm=mock_call_llm,
        )
        records = orch.provenance.read_all(panel_id)
        assert records[-1]["effective_panelspec"]["shot_type"] == "dutch_angle"

        # And the compiler actually used the chained value
        gen_request = orch.backend.generate.call_args[0][0]
        assert "dutch_angle" in gen_request.prompt

    def test_new_override_replaces_chained_value(self, config, panel_spec, tmp_path):
        orch = _make_orch_with_real_store(config, tmp_path)
        panel_id = panel_spec["panel_id"]
        _seed_record(orch.provenance, panel_id, 1, panel_spec)

        # Chain a shot_type, then explicitly override it with a different one
        orch.regenerate_panel(
            panel_spec,
            overrides={"shot_type": "dutch_angle"},
            call_llm=mock_call_llm,
        )
        orch.regenerate_panel(
            panel_spec,
            overrides={"shot_type": "low_angle"},
            call_llm=mock_call_llm,
        )
        records = orch.provenance.read_all(panel_id)
        assert records[-1]["effective_panelspec"]["shot_type"] == "low_angle"

    def test_revert_to_disk_value_via_explicit_override(self, config, panel_spec, tmp_path):
        """Restating the disk value reverts a chained override."""
        orch = _make_orch_with_real_store(config, tmp_path)
        panel_id = panel_spec["panel_id"]
        _seed_record(orch.provenance, panel_id, 1, panel_spec)
        disk_shot = panel_spec["shot_type"]

        orch.regenerate_panel(
            panel_spec,
            overrides={"shot_type": "dutch_angle"},
            call_llm=mock_call_llm,
        )
        orch.regenerate_panel(
            panel_spec,
            overrides={"shot_type": disk_shot},
            call_llm=mock_call_llm,
        )
        records = orch.provenance.read_all(panel_id)
        assert records[-1]["effective_panelspec"]["shot_type"] == disk_shot

    def test_from_attempt_branches_from_specific_spec(self, config, panel_spec, tmp_path):
        """--from-attempt N chains from N's effective spec, not the latest."""
        orch = _make_orch_with_real_store(config, tmp_path)
        panel_id = panel_spec["panel_id"]

        spec_a = dict(panel_spec)
        spec_a["shot_type"] = "wide"
        spec_b = dict(panel_spec)
        spec_b["shot_type"] = "dutch_angle"
        _seed_record(orch.provenance, panel_id, 1, spec_a)
        _seed_record(orch.provenance, panel_id, 2, spec_b)

        # Branch from attempt 1, not the latest (attempt 2)
        orch.regenerate_panel(
            panel_spec,
            overrides={"feedback": "warmer"},
            call_llm=mock_call_llm,
            from_attempt=1,
        )
        records = orch.provenance.read_all(panel_id)
        assert records[-1]["effective_panelspec"]["shot_type"] == "wide"

    def test_replay_selects_references_from_effective_spec(self, config, panel_spec, tmp_path):
        """Replay (no flags) re-selects reference images from the effective spec."""
        orch = _make_orch_with_real_store(config, tmp_path)
        panel_id = panel_spec["panel_id"]

        # Effective spec where the character's refs have been swapped
        # (as costume re-resolution would produce)
        swapped = json.loads(json.dumps(panel_spec))  # deep copy
        for char in swapped.get("characters", []):
            char["references"] = [{
                "ref_id": "ref_variant",
                "file": f"{char['character_id']}/ref_variant.png",
                "purpose": "front_neutral",
                "priority": 1,
                "costume": "variant",
                "notes": "Variant reference.",
            }]
        _seed_record(orch.provenance, panel_id, 1, swapped)

        orch.regenerate_panel(panel_spec, overrides={})  # replay

        gen_request = orch.backend.generate.call_args[0][0]
        ref_files = [r["file"] for r in gen_request.reference_images]
        assert any("ref_variant" in f for f in ref_files)

    def test_old_records_without_field_fall_back_to_disk(self, config, panel_spec, tmp_path):
        """Pre-feature records (no effective_panelspec) use the disk spec."""
        orch = _make_orch_with_real_store(config, tmp_path)
        panel_id = panel_spec["panel_id"]
        # spec=None → seed a record WITHOUT the effective_panelspec field
        _seed_record(orch.provenance, panel_id, 1, None)

        orch.regenerate_panel(
            panel_spec,
            overrides={"feedback": "warmer"},
            call_llm=mock_call_llm,
        )
        records = orch.provenance.read_all(panel_id)
        assert records[-1]["effective_panelspec"] == panel_spec


class TestCostumeDiffFrom:
    """_compute_diff reports the branch spec's actual costume variant."""

    def test_costume_diff_from_default(self, panel_spec):
        diff = Orchestrator._compute_diff(panel_spec, {"costume": "morning_routine"})
        assert diff["costume"]["from"] == "default"
        assert diff["costume"]["to"] == "morning_routine"
        # Enriched entries also carry the old costume's garments
        assert diff["costume"]["from_description"]

    def test_costume_diff_from_chained_variant(self, panel_spec):
        patched = json.loads(json.dumps(panel_spec))
        for char in patched.get("characters", []):
            char["costume_variant"] = "morning_routine"
        diff = Orchestrator._compute_diff(patched, {"costume": "roadwork"})
        assert diff["costume"]["from"] == "morning_routine"
        assert diff["costume"]["to"] == "roadwork"


# -- Costume-aware diff enrichment (scene prompt preservation fix) -----------

class TestCostumeDiffEnrichment:
    """Costume diff entries carry garment descriptions, not just variant labels."""

    def test_extract_costume_description(self, panel_spec):
        char = panel_spec["characters"][0]
        desc = Orchestrator._extract_costume_description(char)
        assert desc is not None
        assert "Currently wearing" not in desc
        # Identity base text is not included
        base = char["prompt_tokens"]["identity"].split("Currently wearing:")[0]
        assert base.split(".")[0] not in desc

    def test_extract_returns_none_for_agnostic_identity(self, panel_spec):
        char = json.loads(json.dumps(panel_spec["characters"][0]))
        char["prompt_tokens"]["identity"] = "Alyssa, a blonde woman."
        assert Orchestrator._extract_costume_description(char) is None

    def test_diff_costume_without_patched_spec(self, panel_spec):
        """Two-arg call (backward compat): labels only, from_description kept."""
        diff = Orchestrator._compute_diff(panel_spec, {"costume": "morning_routine"})
        assert diff["costume"]["from"] == "default"
        assert diff["costume"]["to"] == "morning_routine"
        assert "from_description" in diff["costume"]
        assert "to_description" not in diff["costume"]

    def test_diff_costume_with_patched_spec(self, config, panel_spec):
        """Patched spec supplies to_description from its composed identity."""
        orch = Orchestrator(config)
        patched = orch._apply_panelspec_patches(
            panel_spec, {"costume": "morning_routine"}
        )
        diff = Orchestrator._compute_diff(
            panel_spec, {"costume": "morning_routine"}, patched_spec=patched
        )
        entry = diff["costume"]
        assert entry["to_description"]
        assert entry["from_description"] != entry["to_description"]

    def test_regeneration_passes_enriched_diff_to_preservation(
        self, config, panel_spec, tmp_path
    ):
        """End-to-end: the preservation user prompt contains the new costume
        description and the rewrite instruction."""
        orch = Orchestrator(config)
        orch.backend = make_mock_backend()
        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = {
            "generation_request": {"prompt": "Old.", "model": "gpt-image-2",
                                   "size": "1024x1024", "quality": "medium",
                                   "thinking": "medium", "seed": 100},
            "scene_prompt": {"output": "Old scene prompt with jacket."},
        }
        orch._write_output = MagicMock(return_value=tmp_path / "out.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)

        captured = {}

        def capture_llm(model, system_prompt, user_prompt):
            captured["user_prompt"] = user_prompt
            return "Patched scene prompt."

        result = orch.regenerate_panel(
            panel_spec,
            overrides={"costume": "morning_routine"},
            call_llm=capture_llm,
        )
        assert result.status == "success"

        up = captured["user_prompt"]
        assert "New costume:" in up
        assert "Old costume:" in up
        assert "morning_routine" in up
        assert "Replace ALL clothing" in up

        # Provenance records the enriched change summary
        append_call = orch.provenance.append.call_args[0][0]
        ctx = append_call["scene_prompt"]["preservation_context"]
        assert "to_description" in ctx["change_summary"]["costume"]


# -- Surgical edit mode (item 20) -------------------------------------------

MOCK_SURGICAL_CONTEXT = {
    "source_file": "output/c01_pg1_l02_pn01_attempt_001.png",
    "source_attempt": 1,
    "source_description": "A woman with a braid standing at a window.",
}


class TestSurgicalCompile:
    """Compiler-level tests for surgical mode (--surgical)."""

    def test_surgical_directive_prepended(self, config, panel_spec):
        """Layer [0]: prompt starts with the fixed SURGICAL EDIT directive."""
        compiler = PromptCompiler(config)
        gr = compiler.compile(
            panel_spec, call_llm=mock_call_llm,
            surgical_context=MOCK_SURGICAL_CONTEXT,
        )
        assert gr.prompt.startswith("SURGICAL EDIT:")
        assert "Do not re-compose" in gr.prompt

    def test_surgical_layer8_describes_edit_source(self, config, panel_spec):
        """Layer [8] in surgical mode describes the edit-source image."""
        compiler = PromptCompiler(config)
        gr = compiler.compile(
            panel_spec, call_llm=mock_call_llm,
            surgical_context=MOCK_SURGICAL_CONTEXT,
        )
        assert "EDIT SOURCE" in gr.prompt
        assert "A woman with a braid standing at a window." in gr.prompt

    def test_surgical_single_sole_reference(self, config, panel_spec):
        """Surgical mode sends exactly one reference image: the edit source."""
        compiler = PromptCompiler(config)
        gr = compiler.compile(
            panel_spec, call_llm=mock_call_llm,
            surgical_context=MOCK_SURGICAL_CONTEXT,
        )
        assert len(gr.reference_images) == 1
        assert gr.reference_images[0] == {
            "ref_id": "surgical_source",
            "file": "output/c01_pg1_l02_pn01_attempt_001.png",
            "role": "surgical",
        }

    def test_surgical_bypasses_normal_selection(self, config, panel_spec):
        """Character/environment reference selection is bypassed entirely."""
        compiler = PromptCompiler(config)
        gr = compiler.compile(
            panel_spec, call_llm=mock_call_llm,
            surgical_context=MOCK_SURGICAL_CONTEXT,
        )
        assert gr._reference_selections == []
        roles = {r["role"] for r in gr.reference_images}
        assert "character" not in roles
        assert "environment" not in roles

    def test_non_surgical_prompt_unchanged(self, config, panel_spec):
        """Without surgical_context, prompt and references are exactly as before."""
        compiler = PromptCompiler(config)
        plain = compiler.compile(panel_spec, call_llm=mock_call_llm)
        assert "SURGICAL EDIT" not in plain.prompt
        assert "EDIT SOURCE" not in plain.prompt
        # Normal character reference descriptions still present
        assert "Reference image" in plain.prompt
        assert any(r["role"] == "character" for r in plain.reference_images)


class TestSurgicalRegeneratePanel:
    """Orchestrator-level tests for --surgical on regenerate_panel()."""

    SURGICAL_RECORD = {
        "attempt_number": 1,
        "outcome": {
            "output_file": "output/c01_pg1_l02_pn01_attempt_001.png",
        },
        "scene_prompt": {"output": "Prior scene prompt describing the panel."},
        "effective_panelspec": None,  # patched per-test
    }

    def _make_orch(self, config, tmp_path, record):
        """Orchestrator with mocked backend/provenance and a real source file."""
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend
        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = record
        orch.provenance.get_latest_attempt_number.return_value = 1
        orch._write_output = MagicMock(return_value=tmp_path / "output.png")
        orch._post_process = MagicMock(return_value=((1024, 1024), (1024, 1024)))
        orch._next_attempt_number = MagicMock(return_value=2)
        # Point project_root at tmp_path and create the edit-source PNG there
        orch.project_root = tmp_path
        (tmp_path / "output").mkdir(exist_ok=True)
        (tmp_path / "output" / "c01_pg1_l02_pn01_attempt_001.png").write_bytes(b"png")
        return orch, mock_backend

    def test_surgical_revise_success(self, config, panel_spec, tmp_path):
        """--surgical --feedback: revise category with edit source as sole ref."""
        record = dict(self.SURGICAL_RECORD)
        record["effective_panelspec"] = panel_spec
        orch, mock_backend = self._make_orch(config, tmp_path, record)

        result = orch.regenerate_panel(
            panel_spec,
            overrides={"surgical": True, "feedback": "remove the braid artifact"},
            call_llm=mock_call_llm,
        )

        assert result.status == "success"
        gr = mock_backend.generate.call_args[0][0]
        assert gr.prompt.startswith("SURGICAL EDIT:")
        assert len(gr.reference_images) == 1
        assert gr.reference_images[0]["file"] == "output/c01_pg1_l02_pn01_attempt_001.png"
        assert gr.reference_images[0]["role"] == "surgical"

    def test_surgical_provenance_fields(self, config, panel_spec, tmp_path):
        """Provenance record carries the surgical sub-record."""
        record = dict(self.SURGICAL_RECORD)
        record["effective_panelspec"] = panel_spec
        orch, _ = self._make_orch(config, tmp_path, record)

        orch.regenerate_panel(
            panel_spec,
            overrides={"surgical": True, "feedback": "remove the braid artifact"},
            call_llm=mock_call_llm,
        )

        written = orch.provenance.append.call_args[0][0]
        assert written["surgical"] == {
            "source_attempt": 1,
            "source_file": "output/c01_pg1_l02_pn01_attempt_001.png",
            "reference_mode": "previous_output_only",
        }
        # Normal reference_selection sub-record is absent (selection bypassed)
        assert "reference_selection" not in written

    def test_surgical_from_attempt_source(self, config, panel_spec, tmp_path):
        """--from-attempt N picks that attempt's output as the edit source."""
        record = dict(self.SURGICAL_RECORD)
        record["effective_panelspec"] = panel_spec
        orch, mock_backend = self._make_orch(config, tmp_path, record)
        orch.provenance.get_record_by_attempt.return_value = record

        result = orch.regenerate_panel(
            panel_spec,
            overrides={"surgical": True, "feedback": "remove the braid artifact"},
            from_attempt=1,
            call_llm=mock_call_llm,
        )

        assert result.status == "success"
        gr = mock_backend.generate.call_args[0][0]
        assert gr.reference_images[0]["file"] == "output/c01_pg1_l02_pn01_attempt_001.png"

    def test_surgical_bare_fails(self, config, panel_spec, tmp_path):
        """--surgical alone has nothing to edit — hard fail."""
        record = dict(self.SURGICAL_RECORD)
        record["effective_panelspec"] = panel_spec
        orch, mock_backend = self._make_orch(config, tmp_path, record)

        result = orch.regenerate_panel(panel_spec, overrides={"surgical": True})

        assert result.status == "failure"
        assert "requires an edit instruction" in result.error
        assert not mock_backend.generate.called

    def test_surgical_reroll_flags_fail(self, config, panel_spec, tmp_path):
        """--surgical with backend-only flags (reroll) has no change to apply."""
        record = dict(self.SURGICAL_RECORD)
        record["effective_panelspec"] = panel_spec
        orch, mock_backend = self._make_orch(config, tmp_path, record)

        result = orch.regenerate_panel(panel_spec, overrides={"surgical": True, "seed": 42})

        assert result.status == "failure"
        assert "requires an edit instruction" in result.error

    def test_surgical_fresh_prompt_fails(self, config, panel_spec, tmp_path):
        """--surgical --fresh-prompt contradicts surgical semantics."""
        record = dict(self.SURGICAL_RECORD)
        record["effective_panelspec"] = panel_spec
        orch, mock_backend = self._make_orch(config, tmp_path, record)

        result = orch.regenerate_panel(
            panel_spec,
            overrides={"surgical": True, "fresh_prompt": True},
        )

        assert result.status == "failure"
        assert "--fresh-prompt" in result.error

    def test_surgical_costume_fails(self, config, panel_spec, tmp_path):
        """--surgical --costume deferred to v2 — hard fail with guidance."""
        record = dict(self.SURGICAL_RECORD)
        record["effective_panelspec"] = panel_spec
        orch, mock_backend = self._make_orch(config, tmp_path, record)

        result = orch.regenerate_panel(
            panel_spec,
            overrides={"surgical": True, "costume": "morning_routine"},
        )

        assert result.status == "failure"
        assert "--costume" in result.error
        assert "full regeneration" in result.error

    def test_surgical_missing_source_file_fails(self, config, panel_spec, tmp_path):
        """Edit source PNG not on disk — graceful failure."""
        record = dict(self.SURGICAL_RECORD)
        record["effective_panelspec"] = panel_spec
        orch, mock_backend = self._make_orch(config, tmp_path, record)
        # Delete the source file after orchestrator setup
        (tmp_path / "output" / "c01_pg1_l02_pn01_attempt_001.png").unlink()

        result = orch.regenerate_panel(
            panel_spec,
            overrides={"surgical": True, "feedback": "remove the braid artifact"},
            call_llm=mock_call_llm,
        )

        assert result.status == "failure"
        assert "not found on disk" in result.error

    def test_surgical_archived_source_resolves(self, config, panel_spec, tmp_path):
        """Edit source moved to output/archive/ by later attempts — resolves."""
        record = dict(self.SURGICAL_RECORD)
        record["effective_panelspec"] = panel_spec
        orch, mock_backend = self._make_orch(config, tmp_path, record)
        # Simulate archiving: the file only exists in output/archive/ now
        (tmp_path / "output" / "c01_pg1_l02_pn01_attempt_001.png").unlink()
        (tmp_path / "output" / "archive").mkdir(exist_ok=True)
        (tmp_path / "output" / "archive" / "c01_pg1_l02_pn01_attempt_001.png").write_bytes(b"png")

        result = orch.regenerate_panel(
            panel_spec,
            overrides={"surgical": True, "feedback": "remove the braid artifact"},
            call_llm=mock_call_llm,
        )

        assert result.status == "success"
        gr = mock_backend.generate.call_args[0][0]
        # Resolved archive path is what the backend receives
        assert gr.reference_images[0]["file"] == "output/archive/c01_pg1_l02_pn01_attempt_001.png"
        # Provenance records the resolved path actually used
        written = orch.provenance.append.call_args[0][0]
        assert written["surgical"]["source_file"] == "output/archive/c01_pg1_l02_pn01_attempt_001.png"

    def test_surgical_record_without_output_file_fails(self, config, panel_spec, tmp_path):
        """Legacy record without outcome.output_file — graceful failure."""
        record = dict(self.SURGICAL_RECORD)
        record["effective_panelspec"] = panel_spec
        record["outcome"] = {}
        orch, mock_backend = self._make_orch(config, tmp_path, record)

        result = orch.regenerate_panel(
            panel_spec,
            overrides={"surgical": True, "feedback": "remove the braid artifact"},
            call_llm=mock_call_llm,
        )

        assert result.status == "failure"
        assert "no stored output file" in result.error

    def test_surgical_no_prior_record_fails(self, config, panel_spec, tmp_path):
        """--surgical with no provenance at all — graceful failure."""
        mock_backend = make_mock_backend()
        orch = Orchestrator(config)
        orch.backend = mock_backend
        orch.provenance = MagicMock()
        orch.provenance.get_latest_record.return_value = None

        result = orch.regenerate_panel(
            panel_spec,
            overrides={"surgical": True, "feedback": "remove the braid artifact"},
            call_llm=mock_call_llm,
        )

        assert result.status == "failure"
        assert "prior attempt" in result.error
