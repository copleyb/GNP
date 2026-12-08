"""
asset_validation.py — Fail-fast validation of project asset YAMLs.

DESIGN.md §19 (TODO item 27). Every CLI command loads config; project.yaml and
style.yaml have always been schema-validated there, but character, environment
and layout YAMLs were read blind. Malformed assets therefore failed late and
obscurely — a null `variants:` key surfaced as a bare
`TypeError: 'NoneType' object is not iterable` deep inside PanelSpec emission,
naming no file.

This module validates the whole roster at load time and aggregates every
problem into a single AssetValidationError, so one run reports everything that
is wrong instead of one problem at a time.

Two classes of check:

  Schema checks   — each entity YAML against its JSON schema
                    (character.schema.json, environment.schema.json,
                    layout.schema.json).

  Semantic checks — the conventions a schema cannot express:
                    * entity folder name == entity id, exactly, lowercase
                      (the parser resolves characters/<id>/<id>.yaml; a case
                      mismatch works on Windows and fails on Linux)
                    * entity YAML filename == <id>.yaml (same reason)
                    * every reference file path starts with "<entity_id>/"
                      (the parser resolves refs as <characters_dir>/<file>)
                    * every reference `costume` names a defined costume
                    * reference ids are unique within an entity

Deliberately NOT checked here: whether the referenced PNG exists. Reference
images are gitignored and synced from external storage, so a fresh clone
legitimately has none until `scripts/sync_assets.py sync` runs. Existence is
`sync_assets.py check`'s job.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft7Validator

# -- Issue model -------------------------------------------------------------

@dataclass(frozen=True)
class AssetIssue:
    """One problem found in one asset file."""
    path: Path
    location: str      # JSON path within the file, e.g. "costumes.variants"
    message: str

    def __str__(self) -> str:
        where = f"{self.path}"
        if self.location and self.location != "$":
            where += f" [{self.location}]"
        return f"{where}: {self.message}"


class AssetValidationError(Exception):
    """Raised when one or more project asset files fail validation."""

    def __init__(self, issues: list[AssetIssue]):
        self.issues = list(issues)
        super().__init__(self._format())

    def _format(self) -> str:
        n = len(self.issues)
        header = (
            f"Asset validation failed — {n} problem"
            f"{'' if n == 1 else 's'} found:"
        )
        lines = [header]
        lines.extend(f"  - {issue}" for issue in self.issues)
        return "\n".join(lines)


# -- Schema loading ----------------------------------------------------------

_ENTITY_SCHEMAS = {
    "character": "character.schema.json",
    "environment": "environment.schema.json",
    "layout": "layout.schema.json",
}


def _schema(schemas_dir: Path, kind: str) -> dict[str, Any]:
    with (schemas_dir / _ENTITY_SCHEMAS[kind]).open("r", encoding="utf-8") as f:
        return json.load(f)


def _json_path(error) -> str:
    """Render a jsonschema error path as a dotted location."""
    parts = [str(p) for p in error.absolute_path]
    return ".".join(parts) if parts else "$"


def _schema_issues(
    path: Path, data: Any, schema: dict[str, Any]
) -> list[AssetIssue]:
    """Collect every schema violation in one file."""
    issues: list[AssetIssue] = []
    validator = Draft7Validator(schema)
    for error in sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path)):
        issues.append(AssetIssue(path, _json_path(error), error.message))
    return issues


def _load_yaml(path: Path) -> tuple[Any, list[AssetIssue]]:
    """Load a YAML file; return (data, issues). Invalid YAML is an issue, not a raise."""
    try:
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f), []
    except yaml.YAMLError as e:
        return None, [AssetIssue(path, "$", f"not valid YAML: {str(e).splitlines()[0]}")]


# -- Semantic checks ---------------------------------------------------------

def _identity_issues(
    path: Path, entity_dir: Path, data: dict[str, Any], id_field: str
) -> list[AssetIssue]:
    """Folder name and filename must both match the entity id exactly."""
    issues: list[AssetIssue] = []
    entity_id = data.get(id_field)
    if not isinstance(entity_id, str):
        return issues  # schema check already reported this

    folder = entity_dir.name
    if folder != entity_id:
        detail = " (Linux is case-sensitive; Windows hides this)" if folder.lower() == entity_id.lower() else ""
        issues.append(AssetIssue(
            path, id_field,
            f"folder '{folder}' does not match {id_field} '{entity_id}'{detail}",
        ))
    if folder != folder.lower():
        issues.append(AssetIssue(
            path, id_field,
            f"entity folder '{folder}' must be lowercase",
        ))
    if path.stem != entity_id:
        issues.append(AssetIssue(
            path, "$",
            f"filename must be '{entity_id}.yaml' (parser loads <id>/<id>.yaml)",
        ))
    return issues


def _reference_issues(
    path: Path, data: dict[str, Any], entity_id: str, costumes: set[str] | None
) -> list[AssetIssue]:
    """Reference path convention, costume validity, and ref_id uniqueness."""
    issues: list[AssetIssue] = []
    refs = data.get("references") or []
    if not isinstance(refs, list):
        return issues  # schema check already reported this

    seen_ids: set[str] = set()
    for index, ref in enumerate(refs):
        if not isinstance(ref, dict):
            continue
        loc = f"references.{index}"

        ref_id = ref.get("ref_id")
        if isinstance(ref_id, str):
            if ref_id in seen_ids:
                issues.append(AssetIssue(path, f"{loc}.ref_id", f"duplicate ref_id '{ref_id}'"))
            seen_ids.add(ref_id)

        file_value = ref.get("file")
        if isinstance(file_value, str):
            prefix = f"{entity_id}/"
            if not file_value.startswith(prefix):
                issues.append(AssetIssue(
                    path, f"{loc}.file",
                    f"'{file_value}' must start with '{prefix}' "
                    f"(resolved relative to the entity directory)",
                ))

        if costumes is not None:
            costume = ref.get("costume")
            if isinstance(costume, str) and costume not in costumes:
                available = ", ".join(sorted(costumes)) or "(none defined)"
                issues.append(AssetIssue(
                    path, f"{loc}.costume",
                    f"costume '{costume}' is not defined in this character (have: {available})",
                ))
    return issues


def _defined_costumes(data: dict[str, Any]) -> set[str]:
    """All costume names a reference may point at: default + variant ids."""
    costumes = data.get("costumes") or {}
    names: set[str] = set()
    if isinstance(costumes, dict):
        if isinstance(costumes.get("default"), dict):
            names.add("default")
        for variant in costumes.get("variants") or []:
            if isinstance(variant, dict) and isinstance(variant.get("variant_id"), str):
                names.add(variant["variant_id"])
    return names


# -- Public entry points -----------------------------------------------------

def collect_asset_issues(
    characters_dir: Path,
    environments_dir: Path,
    layouts_dir: Path | None,
    schemas_dir: Path,
) -> list[AssetIssue]:
    """Validate the whole roster; return every issue found (never raises)."""
    issues: list[AssetIssue] = []

    # -- Characters ---------------------------------------------------------
    char_schema = _schema(schemas_dir, "character")
    if characters_dir.is_dir():
        for entity_dir in sorted(p for p in characters_dir.iterdir() if p.is_dir()):
            for path in sorted(entity_dir.glob("*.yaml")):
                data, load_issues = _load_yaml(path)
                if load_issues:
                    issues.extend(load_issues)
                    continue
                if not isinstance(data, dict):
                    issues.append(AssetIssue(path, "$", "asset file must be a mapping"))
                    continue
                schema_issues = _schema_issues(path, data, char_schema)
                issues.extend(schema_issues)
                if not schema_issues:  # semantic checks assume a well-formed file
                    issues.extend(_identity_issues(path, entity_dir, data, "character_id"))
                    # Ref paths are checked against the entity id (the documented
                    # convention), not the folder name — a folder/id mismatch is
                    # already reported above and must not cascade into one error
                    # per reference.
                    issues.extend(_reference_issues(
                        path, data, data["character_id"], _defined_costumes(data)
                    ))

    # -- Environments -------------------------------------------------------
    env_schema = _schema(schemas_dir, "environment")
    if environments_dir.is_dir():
        for entity_dir in sorted(p for p in environments_dir.iterdir() if p.is_dir()):
            for path in sorted(entity_dir.glob("*.yaml")):
                data, load_issues = _load_yaml(path)
                if load_issues:
                    issues.extend(load_issues)
                    continue
                if not isinstance(data, dict):
                    issues.append(AssetIssue(path, "$", "asset file must be a mapping"))
                    continue
                schema_issues = _schema_issues(path, data, env_schema)
                issues.extend(schema_issues)
                if not schema_issues:
                    issues.extend(_identity_issues(path, entity_dir, data, "environment_id"))
                    issues.extend(_reference_issues(
                        path, data, data["environment_id"], None
                    ))

    # -- Layouts (legacy chapter path; flat files, schema only) -------------
    if layouts_dir is not None and layouts_dir.is_dir():
        layout_schema = _schema(schemas_dir, "layout")
        for path in sorted(layouts_dir.glob("*.yaml")):
            data, load_issues = _load_yaml(path)
            if load_issues:
                issues.extend(load_issues)
                continue
            if not isinstance(data, dict):
                issues.append(AssetIssue(path, "$", "layout file must be a mapping"))
                continue
            issues.extend(_schema_issues(path, data, layout_schema))

    return issues


def validate_project_assets(
    characters_dir: Path,
    environments_dir: Path,
    layouts_dir: Path | None,
    schemas_dir: Path,
) -> None:
    """Validate the roster; raise AssetValidationError listing every issue."""
    issues = collect_asset_issues(characters_dir, environments_dir, layouts_dir, schemas_dir)
    if issues:
        raise AssetValidationError(issues)
