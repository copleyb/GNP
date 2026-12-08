"""
Tests for fail-fast asset validation at config load (DESIGN.md §19, item 27).

Fixtures are derived from a real, valid project asset (iron-city's hood.yaml) so
the "valid" baseline stays honest as the schema evolves. Each test mutates one
thing and asserts the validator names the file and the location.
"""

import copy
import os
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pipeline.asset_validation import (
    AssetValidationError,
    collect_asset_issues,
    validate_project_assets,
)
from pipeline.config import load_config

SYSTEM_ROOT = Path(__file__).parent.parent
PROJECT_ROOT = SYSTEM_ROOT / "projects" / "iron-city"
SCHEMAS_DIR = SYSTEM_ROOT / "schemas"


def _valid_character() -> dict:
    with (PROJECT_ROOT / "characters" / "hood" / "hood.yaml").open() as f:
        return copy.deepcopy(yaml.safe_load(f))


def _valid_environment() -> dict:
    with (PROJECT_ROOT / "environments" / "city_exterior" / "city_exterior.yaml").open() as f:
        return copy.deepcopy(yaml.safe_load(f))


def _project(tmp_path: Path, character: dict | None = None,
             environment: dict | None = None) -> tuple[Path, Path, Path]:
    """Build a minimal project tree with one character and one environment."""
    root = tmp_path / "projects" / "p"
    char_dir = root / "characters"
    env_dir = root / "environments"
    layouts = root / "layouts"
    for d in (char_dir, env_dir, layouts):
        d.mkdir(parents=True)

    if character is not None:
        entity_id = character["character_id"]
        d = char_dir / entity_id
        d.mkdir()
        (d / f"{entity_id}.yaml").write_text(yaml.safe_dump(character))

    if environment is not None:
        entity_id = environment["environment_id"]
        d = env_dir / entity_id
        d.mkdir()
        (d / f"{entity_id}.yaml").write_text(yaml.safe_dump(environment))

    return char_dir, env_dir, layouts


def _issues(char_dir, env_dir, layouts) -> list:
    return collect_asset_issues(char_dir, env_dir, layouts, SCHEMAS_DIR)


def _messages(issues) -> str:
    return "\n".join(str(i) for i in issues)


class TestValidAssets:

    def test_valid_roster_passes(self, tmp_path):
        char_dir, env_dir, layouts = _project(
            tmp_path, _valid_character(), _valid_environment())
        assert _issues(char_dir, env_dir, layouts) == []

    def test_empty_roster_passes(self, tmp_path):
        char_dir, env_dir, layouts = _project(tmp_path)
        assert _issues(char_dir, env_dir, layouts) == []

    def test_missing_directories_pass(self, tmp_path):
        # A fresh clone has no empty directories at all (git tracks no empties).
        missing = tmp_path / "nowhere"
        assert collect_asset_issues(missing, missing, missing / "layouts", SCHEMAS_DIR) == []

    def test_real_projects_validate(self):
        for project in ("iron-city",):
            cfg = load_config(SYSTEM_ROOT / "projects" / project)
            assert cfg.project_id == project


class TestSchemaChecks:

    def test_null_variants_is_reported_with_location(self, tmp_path):
        """The steamboat specimen: `variants:` null used to crash mid-parse."""
        char = _valid_character()
        char["costumes"]["variants"] = None
        char_dir, env_dir, layouts = _project(tmp_path, char)
        issues = _issues(char_dir, env_dir, layouts)
        assert len(issues) == 1
        assert "costumes.variants" in str(issues[0])
        assert "None is not of type 'array'" in str(issues[0])

    def test_character_purpose_enum_is_enforced(self, tmp_path):
        """Character refs may not use environment purposes (steamboat's real bug)."""
        char = _valid_character()
        char["references"][0]["purpose"] = "establishing_shot"
        char_dir, env_dir, layouts = _project(tmp_path, char)
        issues = _issues(char_dir, env_dir, layouts)
        assert len(issues) == 1
        assert "references.0.purpose" in str(issues[0])
        assert "establishing_shot" in str(issues[0])

    def test_missing_required_field_is_reported(self, tmp_path):
        char = _valid_character()
        del char["prompt_tokens"]
        char_dir, env_dir, layouts = _project(tmp_path, char)
        issues = _issues(char_dir, env_dir, layouts)
        assert any("prompt_tokens" in str(i) for i in issues)

    def test_unknown_field_is_reported(self, tmp_path):
        char = _valid_character()
        char["favourite_colour"] = "red"
        char_dir, env_dir, layouts = _project(tmp_path, char)
        issues = _issues(char_dir, env_dir, layouts)
        assert any("favourite_colour" in str(i) for i in issues)

    def test_environment_schema_is_enforced(self, tmp_path):
        env = _valid_environment()
        env["references"][0]["purpose"] = "front_neutral"   # character-only value
        char_dir, env_dir, layouts = _project(tmp_path, _valid_character(), env)
        issues = _issues(char_dir, env_dir, layouts)
        assert any("references.0.purpose" in str(i) for i in issues)

    def test_invalid_yaml_is_reported_not_raised(self, tmp_path):
        char_dir, env_dir, layouts = _project(tmp_path, _valid_character())
        (char_dir / "broken").mkdir()
        (char_dir / "broken" / "broken.yaml").write_text("character_id: [unclosed\n")
        issues = _issues(char_dir, env_dir, layouts)
        assert any("not valid YAML" in str(i) for i in issues)


class TestSemanticChecks:

    def test_folder_case_mismatch_is_reported(self, tmp_path):
        """The steamboat specimen: characters/Willie/ vs character_id willie."""
        char = _valid_character()
        char_dir, env_dir, layouts = _project(tmp_path, char)
        src = char_dir / char["character_id"]
        dst = char_dir / char["character_id"].capitalize()   # Hood
        src.rename(dst)
        issues = _issues(char_dir, env_dir, layouts)
        text = _messages(issues)
        # Folder/id mismatch + folder not lowercase. Refs are checked against
        # the id and the file is still hood.yaml, so neither cascades.
        assert len(issues) == 2
        assert "does not match character_id" in text
        assert "case-sensitive" in text
        assert "must be lowercase" in text

    def test_misnamed_entity_file_is_reported(self, tmp_path):
        """The parser loads <id>/<id>.yaml — a renamed file makes it invisible."""
        char = _valid_character()
        char_dir, env_dir, layouts = _project(tmp_path, char)
        d = char_dir / char["character_id"]
        (d / "hood.yaml").rename(d / "hood_main.yaml")
        issues = _issues(char_dir, env_dir, layouts)
        assert len(issues) == 1
        assert "filename must be 'hood.yaml'" in str(issues[0])

    def test_uppercase_id_is_caught_by_the_schema(self, tmp_path):
        """The character schema already constrains ids to ^[a-z0-9_]+$."""
        char = _valid_character()
        char["character_id"] = "Hood"
        char_dir, env_dir, layouts = _project(tmp_path, char)
        issues = _issues(char_dir, env_dir, layouts)
        assert any("does not match" in str(i) and "a-z0-9_" in str(i) for i in issues)

    def test_wrong_ref_prefix_is_reported(self, tmp_path):
        """The steamboat specimen: city_exterior/steamboat_environment.png."""
        env = _valid_environment()
        env["references"][0]["file"] = "wrong_env/plate.png"
        char_dir, env_dir, layouts = _project(tmp_path, _valid_character(), env)
        issues = _issues(char_dir, env_dir, layouts)
        assert len(issues) == 1
        assert "must start with 'city_exterior/'" in str(issues[0])   # the env's own id

    def test_undefined_costume_is_reported(self, tmp_path):
        char = _valid_character()
        char["references"][0]["costume"] = "space_suit"
        char_dir, env_dir, layouts = _project(tmp_path, char)
        issues = _issues(char_dir, env_dir, layouts)
        assert any("costume 'space_suit' is not defined" in str(i) for i in issues)

    def test_variant_costume_is_accepted(self, tmp_path):
        char = _valid_character()
        char["references"][0]["costume"] = "roadwork"        # defined variant
        char_dir, env_dir, layouts = _project(tmp_path, char)
        assert _issues(char_dir, env_dir, layouts) == []

    def test_duplicate_ref_id_is_reported(self, tmp_path):
        char = _valid_character()
        dup = copy.deepcopy(char["references"][0])
        char["references"].append(dup)
        char_dir, env_dir, layouts = _project(tmp_path, char)
        issues = _issues(char_dir, env_dir, layouts)
        assert any("duplicate ref_id" in str(i) for i in issues)


class TestAggregation:

    def test_all_issues_reported_in_one_pass(self, tmp_path):
        bad_char = _valid_character()
        bad_char["costumes"]["variants"] = None
        bad_env = _valid_environment()
        bad_env["references"][0]["file"] = "wrong_dir/plate.png"
        char_dir, env_dir, layouts = _project(tmp_path, bad_char, bad_env)
        issues = _issues(char_dir, env_dir, layouts)
        assert len(issues) == 2
        text = _messages(issues)
        assert "costumes.variants" in text and "must start with" in text

    def test_raise_path_lists_every_issue(self, tmp_path):
        bad_char = _valid_character()
        bad_char["costumes"]["variants"] = None
        char_dir, env_dir, layouts = _project(tmp_path, bad_char)
        with pytest.raises(AssetValidationError) as exc:
            validate_project_assets(char_dir, env_dir, layouts, SCHEMAS_DIR)
        assert len(exc.value.issues) == 1
        assert "Asset validation failed" in str(exc.value)


class TestLoadConfigIntegration:

    def test_load_config_raises_on_bad_assets(self, tmp_path):
        """Every CLI command goes through load_config, so this is the real gate."""
        import shutil
        root = tmp_path / "projects" / "p"
        shutil.copytree(PROJECT_ROOT, root)
        # break one character file in the copied project
        target = root / "characters" / "hood" / "hood.yaml"
        data = yaml.safe_load(target.read_text())
        data["costumes"]["variants"] = None
        target.write_text(yaml.safe_dump(data))
        with pytest.raises(AssetValidationError):
            load_config(root)
