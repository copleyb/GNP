"""
config.py — Project configuration loader and validator.

Loads project.yaml, validates it against project.schema.json, resolves all
directory paths relative to the project root, and loads style.yaml.

This is the foundation module — every other module imports from here to access
project configuration. No other module reads project.yaml directly.

Per DESIGN.md §13.5: returns structured data, no print() statements, no CLI logic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import re
import shutil

import yaml
from jsonschema import validate as validate_schema

from pipeline.asset_validation import validate_project_assets


# -- System / project roots -------------------------------------------------
#
# Multi-project architecture (DESIGN.md §18): the repository is the SYSTEM
# root — source, tests, schemas, docs. Each independent project lives in its
# own folder under projects/. A gitignored local_config.yaml at the system
# root records machine-local state (current_project, assets_root).

_SYSTEM_ROOT = Path(__file__).resolve().parents[2]
_PROJECTS_DIRNAME = "projects"
_LOCAL_CONFIG_FILENAME = "local_config.yaml"

# -- Schema paths -----------------------------------------------------------

_SCHEMAS_DIR = "schemas"
_PROJECT_SCHEMA = "project.schema.json"
_STYLE_SCHEMA = "style.schema.json"


# -- Data classes ------------------------------------------------------------

@dataclass(frozen=True)
class ImageGenerationConfig:
    """Image generation backend configuration from project.yaml."""
    backend: str
    model: str
    quality: str
    reference_budget: int
    thinking: str | None = None    # off | low | medium | high. Default: medium.
    seed: int | None = None       # int32 for loose reproducibility, or None for random.


@dataclass(frozen=True)
class ScenePromptConfig:
    """Scene Prompt Generator configuration from project.yaml."""
    model: str
    context_profile: str


@dataclass(frozen=True)
class SceneConfig:
    """Scene-mode geometry defaults from project.yaml (DESIGN.md §16.3).

    Page size, bleed, and gutter are project-level — templates carry no
    geometry, the parser flows everything with these values.
    """
    page_width_px: int
    page_height_px: int
    bleed_px: int
    gutter_px: int


@dataclass(frozen=True)
class ValidationConfig:
    """Validation pipeline configuration from project.yaml."""
    threshold: float
    weights: dict[str, float]
    max_regeneration_attempts: int


@dataclass(frozen=True)
class ProjectConfig:
    """
    Fully resolved project configuration.

    All paths are absolute Path objects resolved relative to the project root.
    This is the single object other modules import and use.
    """
    project_id: str
    title: str
    version: str
    compiler_version: str

    # Resolved absolute paths
    project_root: Path
    style_path: Path
    characters_dir: Path
    environments_dir: Path
    layouts_dir: Path
    chapters_dir: Path
    output_dir: Path
    output_archive_dir: Path
    schemas_dir: Path

    # Loaded and validated style data
    style: dict[str, Any]

    # Scene-mode paths (Scope Redesign, DESIGN.md §16)
    scenes_dir: Path
    templates_dir: Path
    scene_inputs_dir: Path

    # Optional config blocks (may be None if not specified)
    image_generation: ImageGenerationConfig | None = None
    scene_prompt: ScenePromptConfig | None = None
    validation: ValidationConfig | None = None
    scene: SceneConfig | None = None

    # Pipeline mode flag (DESIGN.md §16.9): "scene" (new path, ACTIVE since
    # the Phase 3 cutover) or "chapter" (old path, frozen). Selects
    # producer+parser wiring at the CLI level; the shared PanelSpec-driven
    # downstream never branches on it. Explicit CLI flags always win.
    pipeline_mode: str = "scene"

    notes: str | None = None


# -- Loader ------------------------------------------------------------------

def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file and return its contents as a dict."""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_schema(schemas_dir: Path, filename: str) -> dict[str, Any]:
    """Load a JSON schema file from the schemas directory."""
    path = schemas_dir / filename
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _validate_weights_sum(weights: dict[str, float]) -> None:
    """Ensure validation weights sum to 1.0 (within floating point tolerance)."""
    total = sum(weights.values())
    if abs(total - 1.0) > 0.001:
        raise ValueError(
            f"Validation weights must sum to 1.0, got {total:.3f}. "
            f"Weights: {weights}"
        )


def load_config(project_root: str | Path) -> ProjectConfig:
    """
    Load and validate the full project configuration.

    Args:
        project_root: Path to the project directory containing project.yaml.

    Returns:
        ProjectConfig with all paths resolved and all config blocks parsed.

    Raises:
        FileNotFoundError: If project.yaml or style.yaml is missing.
        jsonschema.ValidationError: If project.yaml or style.yaml fails schema validation.
        ValueError: If validation weights don't sum to 1.0 or paths don't resolve.
    """
    root = Path(project_root).resolve()

    # Locate schemas directory — SYSTEM-level, not project-level: the schemas
    # define the format contract and are shared by every project.
    schemas_dir = _SYSTEM_ROOT / _SCHEMAS_DIR
    if not schemas_dir.is_dir():
        raise FileNotFoundError(
            f"Schemas directory not found at {schemas_dir}"
        )

    # Load and validate project.yaml
    project_path = root / "project.yaml"
    if not project_path.exists():
        raise FileNotFoundError(f"project.yaml not found at {project_path}")

    project_data = _load_yaml(project_path)
    project_schema = _load_schema(schemas_dir, _PROJECT_SCHEMA)
    validate_schema(instance=project_data, schema=project_schema)

    # Load and validate style.yaml
    style_path = root / project_data["style"]
    if not style_path.exists():
        raise FileNotFoundError(f"Style file not found at {style_path}")

    style_data = _load_yaml(style_path)
    style_schema = _load_schema(schemas_dir, _STYLE_SCHEMA)
    validate_schema(instance=style_data, schema=style_schema)

    # Resolve directory paths
    characters_dir = root / project_data["characters_dir"]
    environments_dir = root / project_data["environments_dir"]
    layouts_dir = root / project_data["layouts_dir"]
    chapters_dir = root / project_data["chapters_dir"]
    output_dir = root / project_data["output_dir"]
    output_archive_dir = output_dir / "archive"
    scenes_dir = root / project_data.get("scenes_dir", "scenes")
    templates_dir = root / project_data.get("templates_dir", "templates")
    scene_inputs_dir = root / project_data.get("scene_inputs_dir", "scene_inputs")

    # Parse optional config blocks
    image_gen_config = None
    if "image_generation" in project_data:
        ig = project_data["image_generation"]
        image_gen_config = ImageGenerationConfig(
            backend=ig["backend"],
            model=ig["model"],
            quality=ig["quality"],
            reference_budget=ig["reference_budget"],
            thinking=ig.get("thinking", "medium"),
            seed=ig.get("seed"),
        )

    scene_prompt_config = None
    if "scene_prompt" in project_data:
        sp = project_data["scene_prompt"]
        scene_prompt_config = ScenePromptConfig(
            model=sp["model"],
            context_profile=sp["context_profile"],
        )

    scene_config = None
    if "scene" in project_data:
        sc = project_data["scene"]
        scene_config = SceneConfig(
            page_width_px=sc["page_width_px"],
            page_height_px=sc["page_height_px"],
            bleed_px=sc["bleed_px"],
            gutter_px=sc["gutter_px"],
        )

    validation_config = None
    if "validation" in project_data:
        val = project_data["validation"]
        _validate_weights_sum(val["weights"])
        validation_config = ValidationConfig(
            threshold=val["threshold"],
            weights=val["weights"],
            max_regeneration_attempts=val["max_regeneration_attempts"],
        )

    # Fail-fast asset validation (DESIGN.md §19, item 27): the roster is
    # validated at load so malformed character/environment/layout YAMLs name
    # themselves at startup instead of surfacing as a bare TypeError mid-parse.
    validate_project_assets(
        characters_dir=characters_dir,
        environments_dir=environments_dir,
        layouts_dir=layouts_dir,
        schemas_dir=schemas_dir,
    )

    return ProjectConfig(
        project_id=project_data["project_id"],
        title=project_data["title"],
        version=project_data["version"],
        compiler_version=project_data["compiler_version"],
        project_root=root,
        style_path=style_path,
        characters_dir=characters_dir,
        environments_dir=environments_dir,
        layouts_dir=layouts_dir,
        chapters_dir=chapters_dir,
        output_dir=output_dir,
        output_archive_dir=output_archive_dir,
        schemas_dir=schemas_dir,
        style=style_data,
        scenes_dir=scenes_dir,
        templates_dir=templates_dir,
        scene_inputs_dir=scene_inputs_dir,
        image_generation=image_gen_config,
        scene_prompt=scene_prompt_config,
        validation=validation_config,
        scene=scene_config,
        pipeline_mode=project_data.get("pipeline_mode", "scene"),
        notes=project_data.get("notes"),
    )


# -- Multi-project resolution (DESIGN.md §18) --------------------------------
#
# The current project is machine-local state, recorded in a gitignored
# local_config.yaml at the SYSTEM root (never committed). Project folders
# live under <system_root>/projects/<project_id>/ and are matched
# case-insensitively by name, storing canonical folder casing.

@dataclass(frozen=True)
class LocalConfig:
    """Machine-local settings from local_config.yaml (gitignored)."""
    current_project: str | None = None
    assets_root: str | None = None      # external reference library root
    raw: dict[str, Any] = field(default_factory=dict)


def system_root() -> Path:
    """The repository root (source, tests, schemas, projects/)."""
    return _SYSTEM_ROOT


def projects_dir(system: Path | None = None) -> Path:
    """The projects/ directory at the system root."""
    return (system or _SYSTEM_ROOT) / _PROJECTS_DIRNAME


def local_config_path(system: Path | None = None) -> Path:
    """Path to the gitignored local_config.yaml."""
    return (system or _SYSTEM_ROOT) / _LOCAL_CONFIG_FILENAME


def load_local_config(system: Path | None = None) -> LocalConfig:
    """Load machine-local config. Missing file is not an error (fresh clone)."""
    path = local_config_path(system)
    data: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    current = data.get("current_project")
    assets = data.get("assets_root")
    return LocalConfig(
        current_project=str(current) if current else None,
        assets_root=str(assets) if assets else None,
        raw=data,
    )


def save_local_config(local: LocalConfig, system: Path | None = None) -> Path:
    """Write local_config.yaml (preserving unrelated keys in `raw`)."""
    path = local_config_path(system)
    data = dict(local.raw)
    if local.current_project is not None:
        data["current_project"] = local.current_project
    if local.assets_root is not None:
        data["assets_root"] = local.assets_root
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return path


def list_projects(system: Path | None = None) -> list[str]:
    """Canonical names of all project folders (folders containing project.yaml)."""
    root = projects_dir(system)
    if not root.is_dir():
        return []
    return sorted(
        p.name for p in root.iterdir()
        if p.is_dir() and (p / "project.yaml").exists()
    )


def resolve_project(name: str, system: Path | None = None) -> Path:
    """Resolve a project name to its folder path, case-insensitively.

    Raises FileNotFoundError with the available projects listed when the
    name does not match (or when no projects exist at all).
    """
    available = list_projects(system)
    wanted = name.strip().lower()
    for canonical in available:
        if canonical.lower() == wanted:
            return projects_dir(system) / canonical
    raise FileNotFoundError(
        f"No project named '{name}' under {projects_dir(system)}. "
        f"Available: {', '.join(available) if available else '(none)'}"
    )


def resolve_current_project(system: Path | None = None) -> Path:
    """Resolve the current project from local_config.yaml.

    Raises FileNotFoundError with actionable guidance when no project is set
    or the recorded project folder no longer exists.
    """
    local = load_local_config(system)
    if not local.current_project:
        raise FileNotFoundError(
            "No current project set. Run: python -m pipeline.cli "
            "set-current-project <name>"
        )
    return resolve_project(local.current_project, system)


def set_current_project(name: str, system: Path | None = None) -> str:
    """Set the current project (case-insensitive) and persist canonical casing.

    Returns the canonical project folder name. Raises FileNotFoundError if
    the project does not exist.
    """
    path = resolve_project(name, system)
    local = load_local_config(system)
    updated = LocalConfig(
        current_project=path.name,
        assets_root=local.assets_root,
        raw=local.raw,
    )
    save_local_config(updated, system)
    return path.name


# -- Project scaffolding (DESIGN.md §18) -------------------------------------

_PROJECT_SUBDIRS = (
    "characters", "environments", "layouts", "chapters",
    "scenes", "scene_inputs", "templates", "output",
)

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]*$")


def _slugify(name: str) -> str:
    """Lowercase identifier form used for style_id and similar fields."""
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


_PROJECT_YAML_TEMPLATE = '''# project.yaml — {title}
# project_id is immutable once set. Do not change it after production has begun.

project_id: {project_id}
title: "{title}"
version: "0.1.0"
compiler_version: "1.0.0"

style: style.yaml
characters_dir: characters/
environments_dir: environments/
layouts_dir: layouts/
chapters_dir: chapters/
scenes_dir: scenes/
scene_inputs_dir: scene_inputs/
templates_dir: templates/
output_dir: output/

# "scene" = scene-plan path (active); "chapter" = legacy chapter-plan path.
pipeline_mode: scene

# Scene-mode geometry defaults (DESIGN.md §16.3). Templates carry no geometry —
# the Scene Parser flows everything with these. A4 @ 300dpi, 30px bleed.
scene:
  page_width_px: 2480
  page_height_px: 3508
  bleed_px: 30
  gutter_px: 20

notes: ""

image_generation:
  backend: "openai"
  model: "gpt-image-2"
  quality: "high"
  reference_budget: 8
  thinking: "medium"
  seed: null

scene_prompt:
  model: "gpt-4o-mini"
  context_profile: "default_v1"

validation:
  threshold: 0.80
  weights:
    character_consistency: 0.6
    style_adherence: 0.4
  max_regeneration_attempts: 3
'''

_STYLE_YAML_TEMPLATE = '''# style.yaml — {title}
# Global visual style. The compiler injects these tokens into EVERY generation,
# so this file is the project's art DNA. Edit freely; it is not derived state.

style_id: {style_id}
version: "0.1.0"

visual_style:
  # TODO: replace every placeholder below with this project's actual art direction.
  label: "graphic novel"
  description: >
    TODO: describe the visual identity in one or two sentences — the influences,
    the mood, what makes this book look like itself.
  prompt_tokens: >
    TODO: comma-separated style tokens injected verbatim into every prompt
    (medium, line quality, rendering approach, palette behavior).
  color_palette: >
    TODO: how color works in this book — restrained vs. vivid, warm vs. cool,
    what color is allowed to do.
  line_weight: "TODO: line quality and weight"
  shading_approach: "TODO: shading approach"

forbidden_elements:
  - "no photorealistic rendering"
  - "no text, letters, numbers, or symbols of any kind"
  - "no speech bubbles"
  - "no captions"
  - "no watermarks"

lighting_defaults: "TODO: default lighting strategy for scenes"
'''

_REQUIRED_TEMPLATES = ("panels.yaml", "strips.yaml", "layouts.yaml")


def create_project(
    name: str,
    system: Path | None = None,
    title: str | None = None,
    templates_from: str | None = None,
    make_reference_dir: bool = True,
    switch: bool = True,
) -> dict[str, Any]:
    """Scaffold a new independent project under projects/<name>/.

    Creates the directory skeleton, a schema-valid project.yaml and style.yaml
    skeleton, copies the template registry from an existing project, mirrors
    the external reference folder (when assets_root is configured), and
    optionally switches the current project to the new one.

    Raises ValueError for an invalid name or an existing project, and
    FileNotFoundError when no template source project is available.
    """
    name = name.strip()
    if not _NAME_RE.match(name):
        raise ValueError(
            f"Invalid project name '{name}': use letters, digits, spaces, "
            "dashes or underscores, starting with a letter or digit."
        )

    system_root = system or _SYSTEM_ROOT
    existing = {p.lower() for p in list_projects(system_root)}
    if name.lower() in existing:
        raise ValueError(f"A project named '{name}' already exists.")

    # -- Resolve the template source (templates are per-project content) ----
    if templates_from:
        source = resolve_project(templates_from, system_root)
    else:
        local = load_local_config(system_root)
        if local.current_project:
            source = resolve_project(local.current_project, system_root)
        else:
            available = list_projects(system_root)
            if not available:
                raise FileNotFoundError(
                    "No existing project to copy templates from. "
                    "Pass --templates-from <project> or copy templates/ manually."
                )
            source = resolve_project(available[0], system_root)

    source_templates = source / "templates"
    missing = [t for t in _REQUIRED_TEMPLATES if not (source_templates / t).exists()]
    if missing:
        raise FileNotFoundError(
            f"Template source '{source.name}' is missing {', '.join(missing)} "
            f"in {source_templates}."
        )

    # -- Scaffold ------------------------------------------------------------
    project_root = projects_dir(system_root) / name
    project_root.mkdir(parents=True)
    for sub in _PROJECT_SUBDIRS:
        (project_root / sub).mkdir()

    display_title = (title or name).strip()
    (project_root / "project.yaml").write_text(
        _PROJECT_YAML_TEMPLATE.format(project_id=name, title=display_title),
        encoding="utf-8",
    )
    (project_root / "style.yaml").write_text(
        _STYLE_YAML_TEMPLATE.format(title=display_title, style_id=_slugify(name)),
        encoding="utf-8",
    )

    copied = []
    for template in _REQUIRED_TEMPLATES:
        src = source_templates / template
        dst = project_root / "templates" / template
        shutil.copyfile(src, dst)
        copied.append(template)

    # -- External reference mirror: <assets_root>/<name>/ --------------------
    reference_dir = None
    if make_reference_dir:
        local = load_local_config(system_root)
        if local.assets_root:
            root = Path(local.assets_root)
            if not root.is_absolute():
                root = (system_root / root)
            reference_dir = (root / name).resolve()
            (reference_dir / "characters").mkdir(parents=True, exist_ok=True)
            (reference_dir / "environments").mkdir(parents=True, exist_ok=True)

    # -- Validate what we just wrote (fail fast, not at first parse) ---------
    load_config(project_root)

    canonical = name
    if switch:
        canonical = set_current_project(name, system_root)

    return {
        "project_id": name,
        "project_root": project_root,
        "title": display_title,
        "templates_from": source.name,
        "templates_copied": copied,
        "reference_dir": reference_dir,
        "current": canonical if switch else None,
    }
