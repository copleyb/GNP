"""
cli.py — Command-line interface for the Graphic Novel Pipeline.

Provides subcommands for the full production workflow:
  produce   — Generate a Chapter Plan from a synopsis (GPT-4o)
  produce-scene — Produce a scene file from an input file (two-stage GPT-4o)
  parse-scene — Parse a scene file into PanelSpecs (scene parser)
  parse     — Parse a Chapter Plan into PanelSpecs (4-stage validation)
  generate  — Generate panel images (single panel, page, or full chapter)
  regenerate— Regenerate a panel (replay/reroll/revise/regenerate)
  list      — List panels, provenance records, or project status
  status    — Show generation status for a chapter
  validate  — Validate generated panels against project standards (GPT-4o vision)

Usage:
  python -m pipeline.cli <command> [options]

Per DESIGN.md §13.5: This is the ONLY module with print() statements and
CLI logic. All other modules return structured data.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import yaml
from typing import Any

# -- Pipeline imports (lazy where they trigger API calls) -------------------

from pipeline.config import (
    ProjectConfig,
    create_project,
    list_projects,
    load_config,
    load_local_config,
    resolve_current_project,
    set_current_project,
)
from pipeline.parser import ChapterPlanParser, ParseResult, ParserError
from pipeline.orchestrator import Orchestrator, PanelResult, PageResult
from pipeline.provenance import ProvenanceStore


# -- Formatting helpers ------------------------------------------------------

def _fmt_status(status: str) -> str:
    """Colourise status strings for terminal output."""
    if status == "success":
        return f"\033[32m{status}\033[0m"  # green
    elif status == "failure":
        return f"\033[31m{status}\033[0m"  # red
    return status


def _fmt_panel_id(panel_id: str) -> str:
    """Pretty-print a panel ID."""
    return f"\033[36m{panel_id}\033[0m"  # cyan


def _print_panel_result(result: PanelResult, indent: int = 0) -> None:
    """Print a single PanelResult."""
    pad = " " * indent
    status_str = _fmt_status(result.status)
    pid = _fmt_panel_id(result.panel_id)

    if result.status == "success":
        dims = ""
        if result.input_dimensions and result.output_dimensions:
            iw, ih = result.input_dimensions
            ow, oh = result.output_dimensions
            dims = f" [{iw}x{ih} → {ow}x{oh}]"
        pp = " (post-processed)" if result.post_processed else ""
        print(f"{pad}{pid}: {status_str}{pp}{dims}")
        if result.output_path:
            print(f"{pad}  → {result.output_path}")
    else:
        print(f"{pad}{pid}: {status_str}")
        if result.error:
            print(f"{pad}  error: {result.error}")


def _print_page_result(result: PageResult) -> None:
    """Print a PageResult and its constituent PanelResults."""
    print(f"\nPage {result.page_id} ({result.succeeded_count}/{len(result.panels)} succeeded):")
    for pr in result.panels:
        _print_panel_result(pr, indent=2)
    if result.failed_count > 0:
        print(f"\n  \033[33m{result.failed_count} panel(s) failed\033[0m")


def _current_config():
    """Load the config for the CURRENT project (DESIGN.md §18).

    The current project is machine-local state in the gitignored
    local_config.yaml at the system root; switch with `set-current-project`.
    """
    return load_config(resolve_current_project())


# -- Command: set-current-project --------------------------------------------

def cmd_set_current_project(args: argparse.Namespace) -> int:
    """Show or set the current project (machine-local, gitignored state)."""
    if args.name:
        try:
            canonical = set_current_project(args.name)
        except FileNotFoundError as e:
            print(f"\033[31mError: {e}\033[0m")
            return 1
        print(f"\033[32mCurrent project: {canonical}\033[0m")
        return 0

    local = load_local_config()
    available = list_projects()
    if local.current_project:
        print(f"Current project: {local.current_project}")
    else:
        print("Current project: (none set)")
    print(f"Available: {', '.join(available) if available else '(none)'}")
    if local.assets_root:
        print(f"Assets root: {local.assets_root}")
    return 0


# -- Command: new-project ----------------------------------------------------

def cmd_new_project(args: argparse.Namespace) -> int:
    """Scaffold a new independent project under projects/<name>/."""
    try:
        info = create_project(
            args.name,
            title=args.title,
            templates_from=args.templates_from,
            make_reference_dir=not args.no_reference_dir,
            switch=not args.no_switch,
        )
    except (ValueError, FileNotFoundError) as e:
        print(f"\033[31mError: {e}\033[0m")
        return 1

    print(f"\033[32mCreated project '{info['project_id']}'\033[0m")
    print(f"  Root:      {info['project_root']}")
    print(f"  Title:     {info['title']}")
    print(f"  Templates: {', '.join(info['templates_copied'])} (from '{info['templates_from']}')")
    if info["reference_dir"]:
        print(f"  Refs:      {info['reference_dir']} (characters/, environments/)")
    elif args.no_reference_dir:
        print("  Refs:      (skipped — --no-reference-dir)")
    else:
        print("  Refs:      (skipped — no assets_root set in local_config.yaml)")
    if info["current"]:
        print(f"\nCurrent project is now '{info['current']}'.")
    print()
    print("Next steps:")
    print("  1. Write the art direction in style.yaml (placeholders are marked TODO).")
    print("  2. Add characters/ and environments/ YAMLs plus reference PNGs.")
    print("  3. python scripts/sync_assets.py generate && check")
    print("  4. python -m pipeline.cli produce <scene_input>")
    return 0


# -- Command: produce --------------------------------------------------------

def cmd_produce(args: argparse.Namespace) -> int:
    """Produce a scene (default) or a legacy chapter plan (Phase 3 cutover)."""
    if getattr(args, "chapter", None) and getattr(args, "input", None):
        print("Error: <input> and --chapter are mutually exclusive.")
        return 1
    if getattr(args, "chapter", None):
        return _produce_chapter(args)
    if getattr(args, "input", None):
        return cmd_produce_scene(args)
    print("Error: provide a scene input file or scene ID "
          "(or --chapter <n> for the legacy chapter path).")
    return 1


def _produce_chapter(args: argparse.Namespace) -> int:
    """Generate a Chapter Plan from a synopsis using GPT-4o (legacy path)."""
    from producer import ChapterPlanProducer

    config = _current_config()

    # Read synopsis from --synopsis or --synopsis-file
    if args.synopsis_file:
        with Path(args.synopsis_file).open("r") as f:
            synopsis = f.read().strip()
    elif args.synopsis:
        synopsis = args.synopsis
    else:
        print("Error: provide --synopsis or --synopsis-file")
        return 1

    if not synopsis:
        print("Error: synopsis is empty")
        return 1

    print(f"Producing Chapter {args.chapter}...")
    print(f"  Model: {args.model or 'gpt-4o'}")
    print(f"  Synopsis: {synopsis[:100]}{'...' if len(synopsis) > 100 else ''}")
    print()

    producer = ChapterPlanProducer(
        config,
        model=args.model or "gpt-4o",
    )

    try:
        result = producer.produce(synopsis, args.chapter)
    except Exception as e:
        print(f"\033[31mFailed: {e}\033[0m")
        return 1

    print(f"\033[32mSuccess!\033[0m")
    print(f"  Chapter plan: {result['file_path']}")
    print(f"  Model: {result['model']}")
    print(f"  Attempts: {result['attempts']}")
    return 0


# -- Command: parse ----------------------------------------------------------

def cmd_parse(args: argparse.Namespace) -> int:
    """Parse a scene (default) or a legacy chapter plan into PanelSpecs."""
    if getattr(args, "chapter", None) and getattr(args, "scene", None):
        print("Error: <scene> and --chapter are mutually exclusive.")
        return 1
    if getattr(args, "chapter", None):
        return _parse_chapter(args)
    if getattr(args, "scene", None):
        return cmd_parse_scene(args)
    print("Error: provide a scene ID or scene file "
          "(or --chapter <n> for the legacy chapter path).")
    return 1


def _parse_chapter(args: argparse.Namespace) -> int:
    """Parse a Chapter Plan into PanelSpecs (legacy path)."""
    config = _current_config()
    parser = ChapterPlanParser(config)

    print(f"Parsing Chapter {args.chapter}...")
    try:
        result = parser.parse_chapter(args.chapter)
    except ParserError as e:
        print(f"\033[31mParse error: {e}\033[0m")
        return 1
    except FileNotFoundError as e:
        print(f"\033[31mFile not found: {e}\033[0m")
        return 1

    print(f"\033[32mParsed {result.total_panels} panels\033[0m")
    print(f"  Chapter file: {result.chapter_file}")
    print()

    # Group by page
    pages: dict[str, list] = {}
    for p in result.panels:
        pid = p.panel_spec["page_id"]
        pages.setdefault(pid, []).append(p)

    for page_id in sorted(pages):
        panels = pages[page_id]
        print(f"  Page {page_id} ({len(panels)} panels):")
        for p in panels:
            spec = p.panel_spec
            print(f"    {_fmt_panel_id(spec['panel_id'])}  "
                  f"[{spec['shot_type']}/{spec['mood']}]  "
                  f"{spec['description'][:60]}...")
            print(f"      → {p.output_path}")

    if result.warnings:
        print(f"\n  \033[33mWarnings ({len(result.warnings)}):\033[0m")
        for w in result.warnings:
            print(f"    - {w}")

    return 0


def _progress_printer(msg: str) -> None:
    """Print a progress update with a timestamp."""
    elapsed = time.time() - _progress_printer._t0
    print(f"  [{elapsed:5.1f}s] {msg}")


# -- Command: produce-scene (Scope Redesign, DESIGN.md SS16.11) ----------------

def cmd_produce_scene(args: argparse.Namespace) -> int:
    """Produce a scene from an input file via the two-stage Scene Producer."""
    config = _current_config()
    if config.scene is None:
        print("\033[31mError: project.yaml has no 'scene' block (required for scene mode).\033[0m")
        return 1

    from scene_producer import SceneProducer, SceneProducerError, SceneInputError

    # --model has no default on the bare `produce` parser (chapter path
    # treats it as an override), so fall back here instead of passing None
    # to the API (regression: OpenAI 400 "you must provide a model parameter").
    producer = SceneProducer(
        config, model=args.model or "gpt-4o", progress_callback=_progress_printer
    )

    target = args.input
    print(f"Producing scene from: {target}")
    _progress_printer._t0 = time.time()
    try:
        result = producer.produce_scene(target)
    except (SceneInputError, SceneProducerError) as e:
        print(f"\033[31mScene production failed: {e}\033[0m")
        return 1

    parse_result = result["parse_result"]
    att = result["attempts"]
    total = result["total_llm_calls"]
    print(f"\033[32mProduced scene {parse_result.scene_id}: "
          f"{parse_result.total_panels} panels\033[0m")
    print(f"  Scene file: {result['file_path']}")
    print(f"  PanelSpecs: {parse_result.total_panels} written to {config.output_dir}")
    print(f"  LLM calls: {total} "
          f"(chunker: {att['chunker']}, elements: {sum(att['elements'])})")
    return 0


# -- Command: parse-scene (Scope Redesign, DESIGN.md SS16.2) --------------------

def cmd_parse_scene(args: argparse.Namespace) -> int:
    """Parse a scene file into PanelSpecs (Phase 1 parser, full gauntlet)."""
    config = _current_config()
    if config.scene is None:
        print("\033[31mError: project.yaml has no 'scene' block (required for scene mode).\033[0m")
        return 1

    from pipeline.scene_parser import ScenePlanParser, SceneParserError

    parser = ScenePlanParser(config)

    print(f"Parsing scene {args.scene}...")
    try:
        target = Path(args.scene)
        if target.exists() or target.is_absolute():
            result = parser.parse(target)
        else:
            result = parser.parse_scene(args.scene)
    except SceneParserError as e:
        print(f"\033[31mScene parse error: {e}\033[0m")
        return 1
    except FileNotFoundError as e:
        print(f"\033[31mFile not found: {e}\033[0m")
        return 1

    print(f"\033[32mParsed {result.total_panels} panels\033[0m")
    print(f"  Scene file: {result.scene_file}")
    print(f"  Scene height: {result.scene_height_px}px")

    for p in result.panels:
        spec = p.panel_spec
        print(f"  {spec['panel_id']}  "
              f"[{spec['shot_type']}/{spec['mood']}]  "
              f"{spec['description'][:60]}...")
        print(f"    -> {p.output_path}")

    return 0


def _parse_scene_target(config: ProjectConfig, scene_arg: str):
    """Parse a scene by file path or scene ID (globbed in scenes/).

    Shared by the scene-scoped list/status/validate commands (Phase 3).
    Raises SceneParserError / FileNotFoundError on failure.
    """
    from pipeline.scene_parser import ScenePlanParser
    parser = ScenePlanParser(config)
    target = Path(scene_arg)
    if target.exists() or target.is_absolute():
        return parser.parse(target)
    return parser.parse_scene(scene_arg)


# -- Command: generate -------------------------------------------------------

def _load_adjacent_scene(
    config: Any, scene_id: str, role: str
) -> dict[str, str]:
    """
    Load an adjacent scene's narrative for cross-scene authorship context.

    Flags are per-invocation, so a bad id must fail fast here rather than
    silently authoring without the context the user asked for (DESIGN.md §20).
    """
    scenes_dir = config.scenes_dir
    candidates = sorted(scenes_dir.glob(f"*{scene_id}.yaml"))
    if not candidates:
        available = sorted(p.stem for p in scenes_dir.glob("*.yaml"))
        raise FileNotFoundError(
            f"--{role}_scene '{scene_id}' not found in {scenes_dir}. "
            f"Available: {', '.join(available) if available else '(none)'}"
        )
    path = candidates[0]
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    narrative = (data.get("narrative") or "").strip()
    if not narrative:
        raise ValueError(
            f"--{role}_scene '{scene_id}' ({path.name}) has no narrative to use as "
            "continuity reference."
        )
    return {"scene_id": str(data.get("scene_id") or path.stem), "narrative": narrative}


def cmd_generate(args: argparse.Namespace) -> int:
    """Generate panel images."""
    # -- Scope dispatch: chapter (legacy) or scene (Scope Redesign) ---------
    # Scope checks run before config resolution so a missing scope gives a
    # useful error even when no current project is set.
    if getattr(args, "scene", None):
        if args.chapter:
            print("Error: --chapter and --scene are mutually exclusive.")
            return 1
        if args.page:
            print("Error: --page applies to chapters only. Scenes are unpaginated")
            print("       (page slicing is a post-production concern).")
            return 1
        return _generate_scene_command(_current_config(), args)

    if not args.chapter:
        print("Error: provide --scene <id> (or --chapter <n> for the legacy path).")
        return 1

    config = _current_config()

    # Parse the chapter to get PanelSpecs
    parser = ChapterPlanParser(config)
    try:
        parse_result = parser.parse_chapter(args.chapter)
    except (ParserError, FileNotFoundError) as e:
        print(f"\033[31mParse error: {e}\033[0m")
        return 1

    # Filter to requested scope
    if args.panel:
        # Single panel
        matching = [p for p in parse_result.panels if p.panel_spec["panel_id"] == args.panel]
        if not matching:
            print(f"Error: panel '{args.panel}' not found in chapter {args.chapter}")
            return 1
        return _generate_single(config, matching[0].panel_spec, parse_result)
    elif args.page:
        # Single page — accept either a full page_id (e.g. "2_1") or a plain
        # page number (e.g. "1") which is matched against the page portion
        # of each panel's page_id (the segment after the last underscore).
        page_arg = args.page
        matching = [
            p for p in parse_result.panels
            if p.panel_spec["page_id"] == page_arg
            or p.panel_spec["page_id"].rsplit("_", 1)[-1] == page_arg
        ]
        if not matching:
            print(f"Error: page '{page_arg}' not found in chapter {args.chapter}")
            return 1
        return _generate_page(config, [p.panel_spec for p in matching])
    else:
        # Full chapter
        pages: dict[str, list] = {}
        for p in parse_result.panels:
            pages.setdefault(p.panel_spec["page_id"], []).append(p.panel_spec)
        return _generate_chapter(config, pages)


# -- Scene-scoped generation (Scope Redesign, pre-cutover) --------------------

def _element_of(panel_id: str) -> str:
    """Element key from a positional scene panel ID: s702_l01_st01_pn01 -> s702_l01."""
    parts = panel_id.split("_")
    return f"{parts[0]}_{parts[1]}"


def _scene_surrounding(panels_in_order: list, panel_id: str) -> list[str]:
    """
    Element-grouped surrounding descriptions for a scene panel.

    Same-element neighbors as Previous/Next; at element starts the previous
    element's final panel is included as Previous (cross-element handoff,
    mirroring the producer's WHERE-WE-LEFT-OFF). No cross-element Next.
    """
    specs = [p.panel_spec for p in panels_in_order]
    idx = next(i for i, s in enumerate(specs) if s["panel_id"] == panel_id)
    elem = _element_of(panel_id)

    prev = next(
        (s for s in reversed(specs[:idx]) if _element_of(s["panel_id"]) == elem), None
    )
    nxt = next(
        (s for s in specs[idx + 1:] if _element_of(s["panel_id"]) == elem), None
    )
    if prev is None and idx > 0:
        prev = specs[idx - 1]  # last panel of the previous element, in reading order

    out: list[str] = []
    if prev is not None:
        out.append(f"Previous panel: {prev['description']}")
    if nxt is not None:
        out.append(f"Next panel: {nxt['description']}")
    return out


def _generate_scene_command(config: ProjectConfig, args: argparse.Namespace) -> int:
    """Generate panels from a scene plan (re-parse, then shared downstream)."""
    if config.scene is None:
        print("\033[31mError: project.yaml has no 'scene' block (required for scene mode).\033[0m")
        return 1

    from pipeline.scene_parser import ScenePlanParser, SceneParserError

    parser = ScenePlanParser(config)
    try:
        result = parser.parse_scene(args.scene)
    except (SceneParserError, FileNotFoundError) as e:
        print(f"\033[31mScene parse error: {e}\033[0m")
        return 1

    panels = sorted(result.panels, key=lambda p: p.panel_spec["panel_id"])

    if args.panel:
        matching = [p for p in panels if p.panel_spec["panel_id"] == args.panel]
        if not matching:
            print(f"Error: panel '{args.panel}' not found in scene {args.scene}")
            return 1
        panels = matching

    orch = Orchestrator(config)
    total = len(panels)
    scope = f"scene {result.scene_id}"
    print(f"Generating {scope} ({total} panel{'s' if total != 1 else ''})...")
    print()

    # Per-scene batch authorship (DESIGN.md §20): ONE call writes every panel's
    # scene prompt, so the author can hold invariants steady and vary phrasing
    # deliberately. Locked failure model: all-or-nothing per scene, 2 attempts.
    # A single-panel request keeps the single-panel path.
    batch = None
    if total > 1:
        from pipeline.batch_author import BatchAuthorError, BatchScenePromptAuthor

        # Optional cross-scene context. Standalone by default; each flag is
        # independent. Prohibition lives in the system prompt, material in the
        # user prompt (DESIGN.md §20).
        cross_scene: dict[str, Any] = {}
        for role in ("previous", "next"):
            supplied = getattr(args, f"{role}_scene", None)
            if not supplied:
                continue
            try:
                cross_scene[role] = _load_adjacent_scene(config, supplied, role)
            except (FileNotFoundError, ValueError) as e:
                print(f"Error: {e}")
                return 1

        author = BatchScenePromptAuthor(config.scene_prompt.model)
        print(f"Authoring {total} scene prompts in one batch...")
        if cross_scene:
            supplied = ", ".join(
                f"{role}={info['scene_id']}" for role, info in cross_scene.items()
            )
            print(f"  Cross-scene context: {supplied}")
        try:
            batch = author.author(
                [p.panel_spec for p in panels], cross_scene=cross_scene or None
            )
        except BatchAuthorError as e:
            print(f"\033[31mBatch authorship failed: {e}\033[0m")
            print(
                "Scene generation aborted (all-or-nothing per scene). "
                "Re-run, or generate panels individually with --panel."
            )
            return 1
        print(f"  Batch {batch.batch_id}: {len(batch.prompts)} prompts "
              f"(attempt {batch.attempts})")
        print()

    succeeded = 0
    failures: list[str] = []
    for panel in panels:
        spec = panel.panel_spec
        surrounding = _scene_surrounding(panels, spec["panel_id"])
        print(f"Generating {_fmt_panel_id(spec['panel_id'])}...")
        print(f"  Shot: {spec['shot_type']}, Mood: {spec['mood']}")
        print(f"  Size: {spec['panel_geometry']['width_px']}x{spec['panel_geometry']['height_px']}px")
        print(f"  Context: {len(surrounding)} neighbor panel(s)")
        print()

        _progress_printer._t0 = time.time()
        gen_result = orch.generate_panel(
            spec,
            surrounding_descriptions=surrounding,
            progress_callback=_progress_printer,
            preauthored_scene_prompt=(
                batch.prompts.get(spec["panel_id"]) if batch else None
            ),
            batch_meta=(batch.meta_for(spec["panel_id"]) if batch else None),
        )
        _print_panel_result(gen_result)
        if gen_result.status == "success":
            succeeded += 1
        else:
            failures.append(spec["panel_id"])
        print()

    elapsed = time.time() - _progress_printer._t0
    print(f"{'='*50}")
    print(f"{scope.capitalize()} complete: {succeeded}/{total} panels succeeded")
    if failures:
        print(f"  Failed: {', '.join(failures)}")
    print(f"  Elapsed: {elapsed:.1f}s")
    return 0 if not failures else 1


def _generate_single(
    config: ProjectConfig,
    panel_spec: dict[str, Any],
    parse_result: ParseResult,
) -> int:
    """Generate a single panel."""
    orch = Orchestrator(config)

    # Build surrounding descriptions from same-page neighbors
    page_id = panel_spec["page_id"]
    page_panels = [p for p in parse_result.panels if p.panel_spec["page_id"] == page_id]
    idx = next(i for i, p in enumerate(page_panels) if p.panel_spec["panel_id"] == panel_spec["panel_id"])

    surrounding: list[str] = []
    if idx > 0:
        surrounding.append(f"Previous panel: {page_panels[idx-1].panel_spec['description']}")
    if idx < len(page_panels) - 1:
        surrounding.append(f"Next panel: {page_panels[idx+1].panel_spec['description']}")

    print(f"Generating {_fmt_panel_id(panel_spec['panel_id'])}...")
    print(f"  Shot: {panel_spec['shot_type']}, Mood: {panel_spec['mood']}")
    print(f"  Size: {panel_spec['panel_geometry']['width_px']}x{panel_spec['panel_geometry']['height_px']}px")
    print()

    _progress_printer._t0 = time.time()
    result = orch.generate_panel(panel_spec, surrounding_descriptions=surrounding, progress_callback=_progress_printer)
    elapsed = time.time() - _progress_printer._t0

    _print_panel_result(result)
    print(f"\n  Elapsed: {elapsed:.1f}s")
    return 0 if result.status == "success" else 1


def _generate_page(
    config: ProjectConfig,
    panels: list[dict[str, Any]],
) -> int:
    """Generate all panels on a single page."""
    orch = Orchestrator(config)
    page_id = panels[0]["page_id"]

    print(f"Generating page {page_id} ({len(panels)} panels)...")

    _progress_printer._t0 = time.time()
    result = orch.generate_page(panels, progress_callback=_progress_printer)
    elapsed = time.time() - _progress_printer._t0

    _print_page_result(result)
    print(f"\n  Elapsed: {elapsed:.1f}s")
    print(f"  Succeeded: {result.succeeded_count}/{len(result.panels)}")

    return 0 if result.failed_count == 0 else 1


def _generate_chapter(
    config: ProjectConfig,
    pages: dict[str, list[dict[str, Any]]],
) -> int:
    """Generate all pages in a chapter."""
    orch = Orchestrator(config)

    total_panels = sum(len(p) for p in pages.values())
    print(f"Generating chapter ({len(pages)} pages, {total_panels} panels)...")
    print()

    total_succeeded = 0
    total_failed = 0
    _progress_printer._t0 = time.time()

    for page_id in sorted(pages):
        panels = pages[page_id]
        print(f"--- Page {page_id} ({len(panels)} panels) ---")
        result = orch.generate_page(panels)
        _print_page_result(result)
        total_succeeded += result.succeeded_count
        total_failed += result.failed_count
        print()

    elapsed = time.time() - _progress_printer._t0

    print(f"{'='*50}")
    print(f"Chapter complete: {total_succeeded}/{total_panels} panels succeeded")
    print(f"  Failed: {total_failed}")
    print(f"  Elapsed: {elapsed:.1f}s")

    return 0 if total_failed == 0 else 1


# -- Command: regenerate -----------------------------------------------------

def cmd_regenerate(args: argparse.Namespace) -> int:
    """Regenerate a panel using the four-category system.

    Category is inferred from provided flags:
    - No flags → replay (exact replay from provenance)
    - --seed/--quality/--thinking → reroll (backend overrides)
    - --feedback/--fresh-prompt/--scene-prompt → revise (new scene prompt)
    - --costume/--shot-type/--mood/--description → regenerate (PanelSpec patches)
    """
    # Validate three-way mutex on scene-prompt flags
    scene_prompt_flags = [
        ("--feedback", getattr(args, "feedback", None)),
        ("--fresh-prompt", getattr(args, "fresh_prompt", False)),
        ("--scene-prompt", getattr(args, "scene_prompt", None)),
    ]
    active = [name for name, val in scene_prompt_flags if val]
    if len(active) > 1:
        print(f"Error: {', '.join(active)} are mutually exclusive. Pick at most one.")
        return 1

    # Validate --surgical combinations (DESIGN.md §13)
    surgical = getattr(args, "surgical", False)
    if surgical:
        conflicts = []
        if getattr(args, "fresh_prompt", False):
            conflicts.append("--fresh-prompt")
        if getattr(args, "costume", None) is not None:
            conflicts.append("--costume")
        if conflicts:
            print(f"Error: --surgical cannot be combined with {', '.join(conflicts)}.")
            return 1
        has_edit_instruction = any(
            getattr(args, k, None) is not None
            for k in ("feedback", "scene_prompt", "shot_type", "mood", "description")
        )
        if not has_edit_instruction:
            print("Error: --surgical requires an edit instruction: --feedback, "
                  "--scene-prompt, or a PanelSpec override (--shot-type/--mood/--description).")
            return 1

    config = _current_config()

    # -- Source the PanelSpec + context window: chapter or scene -----------
    if getattr(args, "scene", None):
        if args.chapter:
            print("Error: --chapter and --scene are mutually exclusive.")
            return 1
        if config.scene is None:
            print("\033[31mError: project.yaml has no 'scene' block (required for scene mode).\033[0m")
            return 1
        from pipeline.scene_parser import ScenePlanParser, SceneParserError
        try:
            parse_result = ScenePlanParser(config).parse_scene(args.scene)
        except (SceneParserError, FileNotFoundError) as e:
            print(f"\033[31mScene parse error: {e}\033[0m")
            return 1
        panels = sorted(parse_result.panels, key=lambda p: p.panel_spec["panel_id"])
        matching = [p for p in panels if p.panel_spec["panel_id"] == args.panel]
        if not matching:
            print(f"Error: panel '{args.panel}' not found in scene {args.scene}")
            return 1
        panel_spec = matching[0].panel_spec
        surrounding = _scene_surrounding(panels, args.panel)
    elif not args.chapter:
        print("Error: provide --scene <id> (or --chapter <n> for the legacy path).")
        return 1
    else:
        parser = ChapterPlanParser(config)
        try:
            parse_result = parser.parse_chapter(args.chapter)
        except (ParserError, FileNotFoundError) as e:
            print(f"\033[31mParse error: {e}\033[0m")
            return 1

        matching = [p for p in parse_result.panels if p.panel_spec["panel_id"] == args.panel]
        if not matching:
            print(f"Error: panel '{args.panel}' not found in chapter {args.chapter}")
            return 1

        panel_spec = matching[0].panel_spec

        # Build surrounding descriptions (page-grouped, chapter mode)
        page_id = panel_spec["page_id"]
        page_panels = [p for p in parse_result.panels if p.panel_spec["page_id"] == page_id]
        idx = next(i for i, p in enumerate(page_panels) if p.panel_spec["panel_id"] == args.panel)
        surrounding: list[str] = []
        if idx > 0:
            surrounding.append(f"Previous panel: {page_panels[idx-1].panel_spec['description']}")
        if idx < len(page_panels) - 1:
            surrounding.append(f"Next panel: {page_panels[idx+1].panel_spec['description']}")

    # Build overrides dict from CLI args
    overrides: dict[str, Any] = {}
    if getattr(args, "seed", None) is not None:
        overrides["seed"] = args.seed
    if getattr(args, "quality", None) is not None:
        overrides["quality"] = args.quality
    if getattr(args, "thinking", None) is not None:
        overrides["thinking"] = args.thinking
    if getattr(args, "feedback", None) is not None:
        overrides["feedback"] = args.feedback
    if getattr(args, "fresh_prompt", False):
        overrides["fresh_prompt"] = True
    if getattr(args, "scene_prompt", None) is not None:
        overrides["scene_prompt"] = args.scene_prompt
    if getattr(args, "costume", None) is not None:
        overrides["costume"] = args.costume
    if getattr(args, "shot_type", None) is not None:
        overrides["shot_type"] = args.shot_type
    if getattr(args, "mood", None) is not None:
        overrides["mood"] = args.mood
    if getattr(args, "description", None) is not None:
        overrides["description"] = args.description
    if surgical:
        overrides["surgical"] = True

    from_attempt = getattr(args, "from_attempt", None)

    orch = Orchestrator(config)

    # Infer category for display
    category = Orchestrator._infer_category(overrides)

    print(f"Regenerating {_fmt_panel_id(args.panel)}...")
    print(f"  Category: {category}")
    if from_attempt is not None:
        print(f"  Branching from attempt {from_attempt}")
    if surgical:
        print("  Mode: surgical edit (previous output as sole reference)")
    if overrides:
        for k, v in overrides.items():
            if v is not True:
                print(f"  {k}: {v}")
            else:
                print(f"  {k}: (flag)")
    print()

    _progress_printer._t0 = time.time()
    result = orch.regenerate_panel(
        panel_spec,
        overrides=overrides,
        surrounding_descriptions=surrounding,
        progress_callback=_progress_printer,
        from_attempt=from_attempt,
    )
    elapsed = time.time() - _progress_printer._t0

    _print_panel_result(result)
    print(f"\n  Elapsed: {elapsed:.1f}s")
    return 0 if result.status == "success" else 1


# -- Command: list -----------------------------------------------------------

def cmd_list(args: argparse.Namespace) -> int:
    """List panels or provenance records."""
    config = _current_config()

    if args.what == "panels":
        return _list_panels(config, args)
    elif args.what == "provenance":
        return _list_provenance(config, args)
    else:
        print(f"Unknown list target: {args.what}")
        return 1


def _list_panels_scene(config: ProjectConfig, args: argparse.Namespace) -> int:
    """List all panels in a scene, grouped by element (Phase 3)."""
    from pipeline.scene_parser import SceneParserError
    if config.scene is None:
        print("\033[31mError: project.yaml has no 'scene' block (required for scene mode).\033[0m")
        return 1
    try:
        result = _parse_scene_target(config, args.scene)
    except (SceneParserError, FileNotFoundError) as e:
        print(f"\033[31mScene parse error: {e}\033[0m")
        return 1

    prov = ProvenanceStore(config.output_dir)

    print(f"Scene {result.scene_id}: {result.total_panels} panels\n")

    elements: dict[str, list] = {}
    for p in result.panels:
        pid = p.panel_spec["panel_id"]
        elements.setdefault(_element_of(pid), []).append(p)

    for elem_key in sorted(elements):
        panels = elements[elem_key]
        print(f"Element {elem_key} ({len(panels)} panels):")
        for p in panels:
            spec = p.panel_spec
            pid = spec["panel_id"]

            has_records = prov.has_records(pid)
            if has_records:
                latest = prov.get_latest_record(pid)
                attempt = latest.get("attempt_number", "?")
                status = latest.get("outcome", {}).get("status", "?")
                status_str = _fmt_status(status)
                print(f"  {_fmt_panel_id(pid)}  [{spec['shot_type']}/{spec['mood']}]  "
                      f"{status_str} (attempt {attempt})")
            else:
                print(f"  {_fmt_panel_id(pid)}  [{spec['shot_type']}/{spec['mood']}]  "
                      f"\033[90mnot generated\033[0m")
        print()

    return 0


def _list_panels(config: ProjectConfig, args: argparse.Namespace) -> int:
    """List all panels in a scene (default) or a chapter (legacy)."""
    if getattr(args, "scene", None):
        return _list_panels_scene(config, args)
    if not getattr(args, "chapter", None):
        print("Error: provide --scene <id> (or --chapter <n> for the legacy path).")
        return 1

    parser = ChapterPlanParser(config)
    try:
        result = parser.parse_chapter(args.chapter)
    except (ParserError, FileNotFoundError) as e:
        print(f"\033[31mParse error: {e}\033[0m")
        return 1

    prov = ProvenanceStore(config.output_dir)

    print(f"Chapter {args.chapter}: {result.total_panels} panels\n")

    pages: dict[str, list] = {}
    for p in result.panels:
        pages.setdefault(p.panel_spec["page_id"], []).append(p)

    for page_id in sorted(pages):
        panels = pages[page_id]
        print(f"Page {page_id} ({len(panels)} panels):")
        for p in panels:
            spec = p.panel_spec
            pid = spec["panel_id"]

            # Check provenance
            has_records = prov.has_records(pid)
            if has_records:
                latest = prov.get_latest_record(pid)
                attempt = latest.get("attempt_number", "?")
                status = latest.get("outcome", {}).get("status", "?")
                status_str = _fmt_status(status)
                print(f"  {_fmt_panel_id(pid)}  [{spec['shot_type']}/{spec['mood']}]  "
                      f"{status_str} (attempt {attempt})")
            else:
                print(f"  {_fmt_panel_id(pid)}  [{spec['shot_type']}/{spec['mood']}]  "
                      f"\033[90mnot generated\033[0m")
        print()

    return 0


def _list_provenance(config: ProjectConfig, args: argparse.Namespace) -> int:
    """List provenance records for a panel."""
    prov = ProvenanceStore(config.output_dir)

    if args.panel:
        records = prov.read_all(args.panel)
        if not records:
            print(f"No provenance records for {args.panel}")
            return 0
        print(f"Provenance for {_fmt_panel_id(args.panel)} ({len(records)} records):\n")
        for r in records:
            status = r.get("outcome", {}).get("status", "?")
            attempt = r.get("attempt_number", "?")
            timestamp = r.get("timestamp_utc", "?")
            print(f"  Attempt {attempt}: {_fmt_status(status)}  ({timestamp})")
            if status == "failure" and r.get("outcome", {}).get("error"):
                print(f"    error: {r['outcome']['error']}")
            pp = r.get("post_processing", {})
            if pp.get("crop", {}).get("applied"):
                dims = pp["crop"]
                print(f"    crop: {dims['input_dimensions']} → {dims['output_dimensions']} "
                      f"({dims['strategy']})")
            scene = r.get("scene_prompt", {})
            if scene.get("output"):
                print(f"    scene: {scene['output'][:80]}...")
            print()
    else:
        panels = prov.list_all_panels()
        if not panels:
            print("No provenance records found.")
            return 0
        print(f"Panels with provenance ({len(panels)}):\n")
        for pid in sorted(panels):
            latest = prov.get_latest_record(pid)
            status = latest.get("outcome", {}).get("status", "?")
            attempt = latest.get("attempt_number", "?")
            print(f"  {_fmt_panel_id(pid)}  {_fmt_status(status)}  (attempt {attempt})")

    return 0


# -- Command: status ---------------------------------------------------------

def cmd_status(args: argparse.Namespace) -> int:
    """Show generation status for a scene (default) or chapter (legacy)."""
    config = _current_config()
    prov = ProvenanceStore(config.output_dir)

    if getattr(args, "scene", None):
        from pipeline.scene_parser import SceneParserError
        if config.scene is None:
            print("\033[31mError: project.yaml has no 'scene' block (required for scene mode).\033[0m")
            return 1
        try:
            result = _parse_scene_target(config, args.scene)
        except (SceneParserError, FileNotFoundError) as e:
            print(f"\033[31mScene parse error: {e}\033[0m")
            return 1
        header = f"Scene {result.scene_id}"
    elif getattr(args, "chapter", None):
        parser = ChapterPlanParser(config)
        try:
            result = parser.parse_chapter(args.chapter)
        except (ParserError, FileNotFoundError) as e:
            print(f"\033[31mParse error: {e}\033[0m")
            return 1
        header = f"Chapter {args.chapter}"
    else:
        print("Error: provide --scene <id> (or --chapter <n> for the legacy path).")
        return 1

    total = result.total_panels
    generated = 0
    succeeded = 0
    failed = 0
    not_generated = 0

    for p in result.panels:
        pid = p.panel_spec["panel_id"]
        if not prov.has_records(pid):
            not_generated += 1
            continue
        generated += 1
        latest = prov.get_latest_record(pid)
        status = latest.get("outcome", {}).get("status", "?")
        if status == "success":
            succeeded += 1
        else:
            failed += 1

    print(f"{header} Status")
    print(f"{'='*40}")
    print(f"  Total panels:    {total}")
    print(f"  \033[32mSucceeded:       {succeeded}\033[0m")
    print(f"  \033[31mFailed:          {failed}\033[0m")
    print(f"  \033[90mNot generated:   {not_generated}\033[0m")
    print(f"  Generated total: {generated}")
    print()

    if failed > 0:
        print("Failed panels:")
        for p in result.panels:
            pid = p.panel_spec["panel_id"]
            if prov.has_records(pid):
                latest = prov.get_latest_record(pid)
                if latest.get("outcome", {}).get("status") == "failure":
                    print(f"  {_fmt_panel_id(pid)}: {latest['outcome'].get('error', 'unknown')}")

    if not_generated > 0:
        print("\nNot yet generated:")
        for p in result.panels:
            pid = p.panel_spec["panel_id"]
            if not prov.has_records(pid):
                print(f"  {_fmt_panel_id(pid)}")

    return 0



# -- validate command -------------------------------------------------------

def cmd_validate(args: argparse.Namespace) -> int:
    """Validate generated panel(s) (scene default; --chapter = legacy path)."""
    config = _current_config()

    # -- Scope dispatch: scene (default) or chapter (legacy) -----------
    if getattr(args, "scene", None):
        if args.page:
            print("Error: --page applies to chapters only. Scenes are unpaginated")
            print("       (page slicing is a post-production concern).")
            return 1
        from pipeline.scene_parser import SceneParserError
        if config.scene is None:
            print("\033[31mError: project.yaml has no 'scene' block (required for scene mode).\033[0m")
            return 1
        try:
            result = _parse_scene_target(config, args.scene)
        except (SceneParserError, FileNotFoundError) as e:
            print(f"\033[31mScene parse error: {e}\033[0m")
            return 1
        if args.panel:
            panels = [p for p in result.panels if p.panel_spec["panel_id"] == args.panel]
            if not panels:
                print(f"\033[31mPanel '{args.panel}' not found in scene {args.scene}\033[0m")
                return 1
        else:
            panels = result.panels
        return _validate_panels(config, panels)

    if not args.chapter:
        print("Error: provide --scene <id> (or --chapter <n> for the legacy path).")
        return 1

    # -- Legacy chapter path ---------------------------------------------
    parser_obj = ChapterPlanParser(config)
    try:
        result = parser_obj.parse_chapter(args.chapter)
    except (ParserError, FileNotFoundError) as e:
        print(f"\033[31mParse error: {e}\033[0m")
        return 1

    # Filter to requested scope
    if args.panel:
        panels = [p for p in result.panels if p.panel_spec["panel_id"] == args.panel]
        if not panels:
            print(f"\033[31mPanel '{args.panel}' not found in chapter {args.chapter}\033[0m")
            return 1
    elif args.page:
        page_arg = args.page
        panels = [
            p for p in result.panels
            if p.panel_spec["page_id"] == page_arg
            or p.panel_spec["page_id"].rsplit("_", 1)[-1] == page_arg
        ]
        if not panels:
            print(f"\033[31mPage '{page_arg}' not found in chapter {args.chapter}\033[0m")
            return 1
    else:
        panels = result.panels

    return _validate_panels(config, panels)


def _validate_panels(config: ProjectConfig, panels: list) -> int:
    """Run the two-stage validation loop over the selected panels (Phase 3:
    shared by scene and chapter paths)."""
    from pipeline.validation import create_validation_pipeline

    # Create validation pipeline from config
    try:
        vp = create_validation_pipeline(config)
    except Exception as e:
        print(f"\033[31mValidation config error: {e}\033[0m")
        return 1

    output_dir = config.output_dir
    validated = 0
    skipped = 0
    failed = 0

    for p in panels:
        spec = p.panel_spec
        pid = spec["panel_id"]

        # Find the output file (latest attempt)
        candidates = sorted(output_dir.glob(f"{pid}_attempt_*.png"), reverse=True)
        if not candidates:
            print(f"  \033[90m{_fmt_panel_id(pid)}: no output file, skipped\033[0m")
            skipped += 1
            continue

        image_path = candidates[0]
        geometry = spec["panel_geometry"]

        # Gather character reference images from PanelSpec
        char_refs = []
        for char in spec.get("characters", []):
            char_id = char.get("character_id", "")
            display_name = char.get("display_name", char_id)
            for ref in char.get("references", []):
                ref_path = ref.get("file", "")
                # Resolve relative to project root
                full_path = config.project_root / ref_path
                if full_path.exists():
                    char_refs.append({
                        "path": str(full_path),
                        "label": f"{display_name} ({ref.get('purpose', 'reference')})",
                    })

        print(f"  Validating {_fmt_panel_id(pid)}...")

        try:
            vr = vp.validate_panel(
                image_path=image_path,
                panel_geometry=geometry,
                character_refs=char_refs if char_refs else None,
            )
        except Exception as e:
            print(f"  \033[31m{_fmt_panel_id(pid)}: ERROR — {e}\033[0m")
            failed += 1
            continue

        validated += 1

        # Print result
        if vr.layout_compliance == 0.0:
            print(f"    \033[31mStage 1 FAILED (layout_compliance=0.0)\033[0m")
            continue

        char_s = "—"
        if vr.character_consistency:
            char_s = f"{vr.character_consistency.score:.2f} ({vr.character_consistency.confidence})"

        style_s = "—"
        if vr.style_adherence:
            style_s = f"{vr.style_adherence.score:.2f} ({vr.style_adherence.confidence})"

        comp_s = "—"
        if vr.composite_score is not None:
            comp_s = f"{vr.composite_score:.3f}"

        accepted = vr.accepted_for_production
        verdict = "\033[32mACCEPTED\033[0m" if accepted else "\033[33mESCALATED\033[0m"

        print(f"    layout_compliance: 1.0")
        print(f"    character_consistency: {char_s}")
        print(f"    style_adherence:       {style_s}")
        print(f"    composite_score:       {comp_s}")
        print(f"    threshold:             {vr.threshold}")
        print(f"    verdict:               {verdict}")

        # Show observations if escalated
        if not accepted and vr.character_consistency:
            for obs in vr.character_consistency.observations:
                print(f"      char: {obs}")
        if not accepted and vr.style_adherence:
            for obs in vr.style_adherence.observations:
                print(f"      style: {obs}")

    # Summary
    print(f"\n{'='*50}")
    print(f"Validation Summary: {validated} validated, {skipped} skipped, {failed} errors")
    if validated > 0:
        print(f"  (2 GPT-4o vision calls per validated panel = {validated * 2} total calls)")
    print(f"{'='*50}")

    return 0 if failed == 0 else 1

# -- Argument parser ---------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="pipeline.cli",
        description="Graphic Novel Pipeline — generate comic panels from scene plans "
                    "(chapter plans = legacy path, Phase 3 cutover per DESIGN.md §16.9).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples (scene path is the default; --chapter selects the legacy path):
  # Produce a scene from an input file (two-stage producer)
  python -m pipeline.cli produce scene_inputs/c01_s702.input.yaml

  # Parse a scene into PanelSpecs
  python -m pipeline.cli parse s702

  # Generate all panels for a scene
  python -m pipeline.cli generate --scene s702

  # Generate a single panel
  python -m pipeline.cli generate --scene s702 --panel s702_l01_st01_pn01

  # Regenerate a panel with feedback
  python -m pipeline.cli regenerate --scene s702 --panel s702_l01_st01_pn03 \\
      --feedback "Make the lighting warmer"

  # Regenerate backend-only (reuse last scene prompt, faster)
  python -m pipeline.cli regenerate --scene s702 --panel s702_l01_st01_pn01

  # List panels and their generation status
  python -m pipeline.cli list panels --scene s702

  # Show provenance for a panel
  python -m pipeline.cli list provenance --panel s702_l01_st01_pn03

  # Show scene status summary
  python -m pipeline.cli status --scene s702

  # Validate generated panels (GPT-4o vision scoring)
  python -m pipeline.cli validate --scene s702
  python -m pipeline.cli validate --scene s702 --panel s702_l01_st01_pn03

  # Legacy chapter path (frozen, explicit opt-in)
  python -m pipeline.cli produce --chapter 1 --synopsis "Alyssa wakes up..."
  python -m pipeline.cli parse --chapter 1
  python -m pipeline.cli generate --chapter 1
  python -m pipeline.cli status --chapter 1
        """,
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging (pipeline internals)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # -- set-current-project --
    p_setproj = subparsers.add_parser(
        "set-current-project",
        help="Show or set the current project (machine-local)",
        description=(
            "Sets the current project by folder name under projects/ "
            "(case-insensitive). Persisted to the gitignored local_config.yaml "
            "at the system root. With no argument, shows the current project "
            "and lists available ones."
        ),
    )
    p_setproj.add_argument(
        "name", nargs="?",
        help="Project folder name under projects/ (e.g. iron-city)",
    )
    p_setproj.set_defaults(func=cmd_set_current_project)

    # -- new-project --
    p_newproj = subparsers.add_parser(
        "new-project",
        help="Scaffold a new independent project under projects/",
        description=(
            "Creates projects/<name>/ with the directory skeleton, a schema-valid "
            "project.yaml and style.yaml skeleton (placeholders marked TODO), and a "
            "copy of the template registry. Mirrors the external reference folder "
            "when assets_root is configured, and switches the current project."
        ),
    )
    p_newproj.add_argument("name", help="Project folder name (e.g. second-book)")
    p_newproj.add_argument("--title", help="Human title (default: the folder name)")
    p_newproj.add_argument(
        "--templates-from",
        help="Project to copy templates/ from (default: the current project)",
    )
    p_newproj.add_argument(
        "--no-reference-dir", action="store_true",
        help="Do not create the mirrored folder under assets_root",
    )
    p_newproj.add_argument(
        "--no-switch", action="store_true",
        help="Do not make the new project current",
    )
    p_newproj.set_defaults(func=cmd_new_project)

    # -- produce --
    p_produce = subparsers.add_parser(
        "produce",
        help="Produce a scene from an input file (default) or a legacy chapter plan",
        description=(
            "Scene path (default): produce a complete scene via the two-stage "
            "Scene Producer. Legacy path: pass --chapter <n> with --synopsis to "
            "use the frozen Chapter Plan Producer (DESIGN.md §16.9)."
        ),
    )
    p_produce.add_argument(
        "input", nargs="?",
        help="Scene input file path or scene ID (globbed in scene_inputs/)",
    )
    p_produce.add_argument("--chapter", type=int, help="Chapter number (legacy path)")
    p_produce.add_argument("--synopsis", help="Chapter synopsis text (legacy path)")
    p_produce.add_argument("--synopsis-file", help="Path to a synopsis file (legacy path)")
    p_produce.add_argument("--model", help="Override the LLM model (default: gpt-4o)")
    p_produce.set_defaults(func=cmd_produce)

    # -- parse --
    p_parse = subparsers.add_parser(
        "parse",
        help="Parse a scene (default) or a legacy chapter plan into PanelSpecs",
        description=(
            "Scene path (default): full scene parse gauntlet. Legacy path: "
            "pass --chapter <n> (DESIGN.md §16.9)."
        ),
    )
    p_parse.add_argument(
        "scene", nargs="?",
        help="Scene file path or scene ID (globbed in scenes/)",
    )
    p_parse.add_argument("--chapter", type=int, help="Chapter number (legacy path)")
    p_parse.set_defaults(func=cmd_parse)

    # -- produce-scene --
    p_produce_scene = subparsers.add_parser(
        "produce-scene",
        help="Produce a scene file from an input file (two-stage GPT-4o; DESIGN.md §16.11)",
        description=(
            "Produce a complete scene via the two-stage Scene Producer: "
            "stage 1 chunks the synopsis + writes the narrative; stage 2 fills "
            "each element's panels sequentially with continuity handoffs. "
            "Output is gated through the Scene Parser (atomic commit to scenes/)."
        ),
    )
    p_produce_scene.add_argument(
        "input",
        help="Scene input file path or scene_id (globbed in scene_inputs/)",
    )
    p_produce_scene.add_argument(
        "--model",
        default="gpt-4o",
        help="LLM model for producer calls (default: gpt-4o)",
    )
    p_produce_scene.set_defaults(func=cmd_produce_scene)

    # -- parse-scene --
    p_parse_scene = subparsers.add_parser(
        "parse-scene",
        help="Parse a scene file into PanelSpecs (scene parser, DESIGN.md §16)",
        description=(
            "Run the full scene parse gauntlet (schema, coverage, geometry) "
            "and emit PanelSpecs. Accepts a scene file path or scene_id "
            "(globbed in scenes/)."
        ),
    )
    p_parse_scene.add_argument(
        "scene",
        help="Scene file path or scene_id (globbed in scenes/)",
    )
    p_parse_scene.set_defaults(func=cmd_parse_scene)

    # -- generate --
    p_gen = subparsers.add_parser(
        "generate",
        help="Generate panel images",
    )
    p_gen.add_argument("--chapter", type=int, help="Chapter number (legacy path)")
    p_gen.add_argument("--scene", type=str, help="Scene ID (scene path, e.g. s702)")
    p_gen.add_argument("--page", type=str, help="Generate only this page (e.g. 1 or 2_1)")
    p_gen.add_argument("--panel", help="Generate only this panel ID")
    p_gen.add_argument(
        "--previous_scene",
        metavar="SCENE_ID",
        help=(
            "Optional: give the batch author the previous scene's narrative as "
            "continuity reference (state may be inherited, events may not be "
            "depicted). Default is standalone authorship."
        ),
    )
    p_gen.add_argument(
        "--next_scene",
        metavar="SCENE_ID",
        help=(
            "Optional: give the batch author the following scene's narrative as "
            "continuity reference (nothing may be inherited forward; use only to "
            "avoid contradiction). Default is standalone authorship."
        ),
    )
    p_gen.set_defaults(func=cmd_generate)

    # -- regenerate --
    p_regen = subparsers.add_parser(
        "regenerate",
        help="Regenerate a panel (category inferred from flags)",
        description=(
            "Regenerate a panel using the four-category system.\n"
            "  No flags: replay (exact same request from provenance)\n"
            "  --seed/--quality/--thinking: reroll (backend overrides)\n"
            "  --feedback/--fresh-prompt/--scene-prompt: revise (new scene prompt)\n"
            "  --costume/--shot-type/--mood/--description: regenerate (PanelSpec patches)\n"
            "All non-conflicting flags compose freely."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_regen.add_argument("--chapter", type=int, help="Chapter number (legacy path)")
    p_regen.add_argument("--scene", type=str, help="Scene ID (scene path, e.g. s702)")
    p_regen.add_argument("--panel", required=True, help="Panel ID to regenerate")

    # Backend override flags (reroll)
    p_regen.add_argument("--seed", type=int, help="Override the seed (reroll)")
    p_regen.add_argument("--quality", choices=["low", "medium", "high", "auto"],
                         help="Override quality (reroll)")
    p_regen.add_argument("--thinking", choices=["off", "low", "medium", "high"],
                         help="Override thinking level (reroll)")

    # Scene prompt flags (revise) — three-way mutex
    p_regen.add_argument("--feedback", metavar="TEXT",
                         help="Director's note for preservation mode (revise)")
    p_regen.add_argument("--fresh-prompt", action="store_true",
                         help="Cold-start scene prompt (revise)")
    p_regen.add_argument("--scene-prompt", metavar="TEXT",
                         help="Direct scene prompt text, no LLM call (revise)")

    # PanelSpec field overrides (regenerate)
    p_regen.add_argument("--costume", metavar="VARIANT",
                         help="Override costume variant (regenerate)")
    p_regen.add_argument("--shot-type", metavar="TYPE",
                         help="Override shot type (regenerate)")
    p_regen.add_argument("--mood", metavar="MOOD",
                         help="Override mood (regenerate)")
    p_regen.add_argument("--description", metavar="TEXT",
                         help="Override panel description (regenerate)")

    # Branching control
    p_regen.add_argument("--surgical", action="store_true",
                         help="Supply the previous attempt's output PNG as the sole reference image, so gpt-image-2 edits the existing artwork instead of re-composing. Requires an edit instruction (--feedback, --scene-prompt, or a PanelSpec override). Cannot combine with --fresh-prompt or --costume.")
    p_regen.add_argument("--from-attempt", type=int, metavar="N",
                         help="Branch from a specific attempt number instead of the latest")

    p_regen.set_defaults(func=cmd_regenerate)

    # -- list --
    p_list = subparsers.add_parser(
        "list",
        help="List panels or provenance records",
    )
    p_list.add_argument("what", choices=["panels", "provenance"], help="What to list")
    p_list.add_argument("--scene", help="Scene ID or scene file (for listing panels, default path)")
    p_list.add_argument("--chapter", type=int, help="Chapter number (legacy path, for listing panels)")
    p_list.add_argument("--panel", help="Panel ID (for listing provenance)")
    p_list.set_defaults(func=cmd_list)

    # -- status --
    p_status = subparsers.add_parser(
        "status",
        help="Show generation status for a scene (default) or chapter (legacy)",
    )
    p_status.add_argument("--scene", help="Scene ID or scene file (default path)")
    p_status.add_argument("--chapter", type=int, help="Chapter number (legacy path)")
    p_status.set_defaults(func=cmd_status)

    # -- validate --
    p_val = subparsers.add_parser(
        "validate",
        help="Validate generated panels against project standards (GPT-4o vision)",
    )
    p_val.add_argument("--scene", help="Scene ID or scene file (default path)")
    p_val.add_argument("--chapter", type=int, help="Chapter number (legacy path)")
    p_val.add_argument("--page", type=str, help="Validate only this page (e.g. 1 or 2_1) — chapters only")
    p_val.add_argument("--panel", help="Validate only this panel ID")
    p_val.set_defaults(func=cmd_validate)

    return parser


# -- Entry point -------------------------------------------------------------

def main() -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    # Configure logging
    level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Suppress noisy library logs
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\n\033[33mInterrupted\033[0m")
        return 130
    except Exception as e:
        if args.verbose:
            import traceback
            traceback.print_exc()
        print(f"\033[31mError: {e}\033[0m")
        return 1


if __name__ == "__main__":
    sys.exit(main())
