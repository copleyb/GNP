"""
Tests for `new-project` scaffolding (DESIGN.md §18).

Runs against a tmp system root so nothing touches the real projects/ tree.
Schemas resolve from the real repo (they are system-level), so the generated
project.yaml/style.yaml are validated for real by load_config.
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pipeline.config import (
    create_project,
    list_projects,
    load_config,
    load_local_config,
)


@pytest.fixture()
def system(tmp_path):
    """A fake system root with one source project providing templates/."""
    src = tmp_path / "projects" / "source-book"
    (src / "templates").mkdir(parents=True)
    (src / "project.yaml").write_text("project_id: source-book\n")   # marks it a project
    for name in ("panels.yaml", "strips.yaml", "layouts.yaml"):
        (src / "templates" / name).write_text("# menu\n")
    return tmp_path


class TestCreateProject:

    def test_scaffolds_dirs_and_configs(self, system):
        info = create_project("new-book", system=system, make_reference_dir=False)
        root = info["project_root"]
        for sub in ("characters", "environments", "layouts", "chapters",
                    "scenes", "scene_inputs", "templates", "output"):
            assert (root / sub).is_dir(), sub
        assert (root / "project.yaml").exists()
        assert (root / "style.yaml").exists()
        assert info["templates_from"] == "source-book"
        assert sorted(info["templates_copied"]) == ["layouts.yaml", "panels.yaml", "strips.yaml"]

    def test_generated_config_validates(self, system):
        info = create_project("new-book", system=system, make_reference_dir=False)
        cfg = load_config(info["project_root"])          # real schema validation
        assert cfg.project_id == "new-book"
        assert cfg.pipeline_mode == "scene"
        assert cfg.title == "new-book"                   # title defaults to name

    def test_title_flag_used(self, system):
        info = create_project("new-book", system=system, title="The Second Book",
                              make_reference_dir=False)
        assert load_config(info["project_root"]).title == "The Second Book"

    def test_switches_current_project(self, system):
        info = create_project("new-book", system=system, make_reference_dir=False)
        assert info["current"] == "new-book"
        assert load_local_config(system).current_project == "new-book"

    def test_no_switch_leaves_current_alone(self, system):
        create_project("first-book", system=system, make_reference_dir=False)
        info = create_project("second-book", system=system,
                              make_reference_dir=False, switch=False)
        assert info["current"] is None
        assert load_local_config(system).current_project == "first-book"

    def test_reference_mirror_created(self, system):
        refs = system / "refs"
        (system / "local_config.yaml").write_text(
            f"assets_root: '{refs}'\ncurrent_project: source-book\n"
        )
        info = create_project("new-book", system=system)
        assert info["reference_dir"] == (refs / "new-book").resolve()
        assert (refs / "new-book" / "characters").is_dir()
        assert (refs / "new-book" / "environments").is_dir()

    def test_reference_mirror_skipped_by_flag(self, system):
        (system / "local_config.yaml").write_text("assets_root: 'refs'\n")
        info = create_project("new-book", system=system, make_reference_dir=False)
        assert info["reference_dir"] is None

    def test_duplicate_name_rejected_case_insensitively(self, system):
        create_project("new-book", system=system, make_reference_dir=False)
        with pytest.raises(ValueError, match="already exists"):
            create_project("NEW-BOOK", system=system, make_reference_dir=False)

    @pytest.mark.parametrize("bad", ["", "../escape", "a/b", "-leading", "with:colon"])
    def test_invalid_names_rejected(self, system, bad):
        with pytest.raises(ValueError, match="Invalid project name"):
            create_project(bad, system=system, make_reference_dir=False)

    def test_templates_from_overrides_current(self, system):
        other = system / "projects" / "other-book"
        (other / "templates").mkdir(parents=True)
        (other / "project.yaml").write_text("project_id: other-book\n")
        for name in ("panels.yaml", "strips.yaml", "layouts.yaml"):
            (other / "templates" / name).write_text("# other\n")
        info = create_project("new-book", system=system, templates_from="OTHER-book",
                              make_reference_dir=False)
        assert info["templates_from"] == "other-book"
        assert "other" in (info["project_root"] / "templates" / "panels.yaml").read_text()

    def test_missing_template_source_reports_clearly(self, system):
        (system / "projects" / "source-book" / "templates" / "layouts.yaml").unlink()
        with pytest.raises(FileNotFoundError, match="layouts.yaml"):
            create_project("new-book", system=system, make_reference_dir=False)

    def test_new_project_appears_in_list(self, system):
        create_project("new-book", system=system, make_reference_dir=False)
        assert "new-book" in list_projects(system)
