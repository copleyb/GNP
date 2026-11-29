"""
Tests for the multi-project architecture (DESIGN.md §18).

Resolution helpers accept an explicit system root, so every test runs
against a tmp directory — no dependence on the developer's local_config.yaml.
"""

import os
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pipeline.config import (
    list_projects,
    load_local_config,
    resolve_current_project,
    resolve_project,
    set_current_project,
)


@pytest.fixture()
def system(tmp_path):
    """A fake system root with two projects (mixed case) and no local config."""
    for name in ["iron-city", "Second-Book"]:
        d = tmp_path / "projects" / name
        d.mkdir(parents=True)
        (d / "project.yaml").write_text("project_id: x\n")
    return tmp_path


class TestListAndResolve:

    def test_list_projects_returns_folders_with_project_yaml(self, system):
        assert list_projects(system) == ["Second-Book", "iron-city"]

    def test_folder_without_project_yaml_is_not_a_project(self, system):
        (system / "projects" / "not-a-project").mkdir()
        assert "not-a-project" not in list_projects(system)

    def test_resolve_is_case_insensitive(self, system):
        assert resolve_project("IRON-CITY", system).name == "iron-city"
        assert resolve_project("second-book", system).name == "Second-Book"

    def test_resolve_unknown_lists_available(self, system):
        with pytest.raises(FileNotFoundError) as exc:
            resolve_project("nope", system)
        assert "iron-city" in str(exc.value)
        assert "Second-Book" in str(exc.value)


class TestCurrentProject:

    def test_unset_current_project_guides_the_user(self, system):
        with pytest.raises(FileNotFoundError) as exc:
            resolve_current_project(system)
        assert "set-current-project" in str(exc.value)

    def test_set_stores_canonical_casing(self, system):
        canonical = set_current_project("second-book", system)
        assert canonical == "Second-Book"
        assert load_local_config(system).current_project == "Second-Book"
        assert resolve_current_project(system).name == "Second-Book"

    def test_set_preserves_unrelated_local_keys(self, system):
        (system / "local_config.yaml").write_text(
            yaml.safe_dump({"assets_root": "../GNP Reference"})
        )
        set_current_project("iron-city", system)
        local = load_local_config(system)
        assert local.assets_root == "../GNP Reference"   # not clobbered
        assert local.current_project == "iron-city"

    def test_stale_current_project_fails_clearly(self, system):
        set_current_project("iron-city", system)
        (system / "projects" / "iron-city" / "project.yaml").unlink()
        with pytest.raises(FileNotFoundError):
            resolve_current_project(system)
