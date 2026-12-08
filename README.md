# Iron City — Graphic Novel Pipeline

A modular pipeline for generating graphic novel panels from chapter plans using AI.

## Architecture

The pipeline has six stages, each a separate module:

1. **Producer** (`src/producer.py`) — Generates Chapter Plans from narrative synopses using GPT-4o structured output.
2. **Parser** (`src/pipeline/parser.py`) — Validates Chapter Plans (4-stage) and emits self-contained PanelSpecs.
3. **Compiler** (`src/pipeline/compiler.py`) — Assembles 8-layer prompts from PanelSpecs (Style → Shot/Mood → Environment → Character → Scene Prompt → Exclusions → Negative Space → Reference Descriptions).
4. **Backend** (`src/pipeline/backend.py`) — Stateless adapter wrapping gpt-image-2 for image generation.
5. **Orchestrator** (`src/pipeline/orchestrator.py`) — Coordinates the full pipeline: compile → generate → post-process → write → provenance.
6. **Provenance** (`src/pipeline/provenance.py`) — Append-only JSONL store tracking every generation attempt.

## Quick Start

### Prerequisites

- Python 3.12+
- OpenAI API key (gpt-4o, gpt-4o-mini, and gpt-image-2 access)

### Setup

```bash
# Clone the project
cd iron-city

# Install dependencies
pip install -r requirements.txt

# Set your API key
export OPENAI_API_KEY="sk-your-key-here"

# (Optional) Or use a .env file
cp .env.example .env
# Edit .env with your key
```

### Projects and the current project

The repository holds the application (`src/`, `tests/`, `schemas/`); each work of
fiction is an independent project under `projects/` (see DESIGN.md §18). Machine-local
state — which project you're working on, and where your reference-image library lives —
is stored in `local_config.yaml` at the repo root (gitignored).

```bash
# Set the current project (case-insensitive, e.g. projects/iron-city)
PYTHONPATH=src python -m pipeline.cli set-current-project iron-city

# Show the current project and what's available
PYTHONPATH=src python -m pipeline.cli set-current-project
```

`local_config.yaml`:

```yaml
current_project: iron-city
assets_root: "../GNP Reference"   # mirrors projects/ — one subfolder per project
```

### Starting a new project

```bash
# Scaffold projects/<name>/ with skeleton configs and a copy of the template registry
PYTHONPATH=src python -m pipeline.cli new-project second-book --title "Second Book"
```

Creates the directory skeleton, a schema-valid `project.yaml` and `style.yaml`
(placeholders marked `TODO`), copies `templates/` from the current project, mirrors
`<assets_root>/second-book/` for reference images, and switches the current project.
Use `--templates-from <project>` to copy templates from a specific project,
`--no-reference-dir` to skip the mirror, and `--no-switch` to stay on the current one.

### Usage

All commands run via `PYTHONPATH=src python -m pipeline.cli` from the repo root and
operate on the CURRENT project. The scene path is the default (Phase 3 cutover,
DESIGN.md §16.9); the legacy chapter-plan path is available via explicit `--chapter` flags.

```bash
# 1. Produce a scene from an input file (two-stage producer)
PYTHONPATH=src python -m pipeline.cli produce scene_inputs/c01_s702.input.yaml

# 2. Parse the scene into PanelSpecs
PYTHONPATH=src python -m pipeline.cli parse s702

# 3. Generate panel images
# Full scene:
PYTHONPATH=src python -m pipeline.cli generate --scene s702

# Single panel:
PYTHONPATH=src python -m pipeline.cli generate --scene s702 --panel s702_l01_st01_pn01

# 4. Regenerate a panel with feedback
# With director's note (full pipeline re-run):
PYTHONPATH=src python -m pipeline.cli regenerate --scene s702 --panel s702_l01_st01_pn03 \
    --feedback "Make the lighting warmer"

# Backend-only (reuse last scene prompt, faster):
PYTHONPATH=src python -m pipeline.cli regenerate --scene s702 --panel s702_l01_st01_pn01

# 5. Check status
# List all panels in a scene with generation status:
PYTHONPATH=src python -m pipeline.cli list panels --scene s702

# Show provenance for a specific panel:
PYTHONPATH=src python -m pipeline.cli list provenance --panel s702_l01_st01_pn03

# Scene status summary:
PYTHONPATH=src python -m pipeline.cli status --scene s702

# 6. Validate generated panels (GPT-4o vision scoring)
PYTHONPATH=src python -m pipeline.cli validate --scene s702

# Legacy chapter path (frozen, explicit opt-in):
PYTHONPATH=src python -m pipeline.cli produce --chapter 1 --synopsis "Alyssa wakes up..."
PYTHONPATH=src python -m pipeline.cli parse --chapter 1
PYTHONPATH=src python -m pipeline.cli generate --chapter 1
PYTHONPATH=src python -m pipeline.cli status --chapter 1
```

### Asset validation

Every command validates the whole roster at startup — character, environment and layout
YAMLs against their schemas, plus the naming conventions (entity folder == id, lowercase;
reference paths prefixed with `<entity_id>/`; costumes and ref ids consistent). Problems are
reported together, naming file and field, before anything else runs. See DESIGN.md §19.

### Asset sync

```bash
# Verify the current project's images against its manifest (pre-flight check)
python scripts/sync_assets.py check

# Fetch missing images from <assets_root>/<project>/
python scripts/sync_assets.py sync

# Rebuild the manifest after adding/removing reference images
python scripts/sync_assets.py generate
```

### Verbose mode

Add `--verbose` to any command for debug-level logging:

```bash
PYTHONPATH=src python -m pipeline.cli generate --chapter 1 --page 1 --verbose
```

## Project Structure

```
<repo root>/                    # The application (system root, DESIGN.md §18)
├── src/                        # Pipeline modules
│   ├── pipeline/               # config, parser, compiler, backend, orchestrator, provenance, validation, cli
│   ├── producer.py             # Chapter Plan Producer (legacy path, frozen)
│   ├── scene_producer.py       # Scene Producer (two-stage)
│   └── roster_context.py       # Shared roster/identity-rule prompt builder
├── tests/                      # Test suite + fixtures
├── scripts/                    # sync_assets.py and maintenance scripts
├── schemas/                    # JSON Schema (Draft-07) — format contract, shared
├── DESIGN.md                   # Canonical design record
├── README.md
├── requirements.txt
├── .env.example
├── local_config.yaml           # Machine-local state (gitignored): current_project, assets_root
└── projects/
    └── iron-city/              # One independent project (see DESIGN.md §18)
        ├── project.yaml        # Project config (model, quality, seed, geometry)
        ├── style.yaml          # Visual style guide
        ├── characters/         # Character YAML + reference images (PNGs gitignored)
        ├── environments/       # Environment YAML + reference images (PNGs gitignored)
        ├── layouts/            # Layout templates
        ├── templates/          # Scene-mode template registry (panels/strips/layouts)
        ├── chapters/           # Chapter Plans (legacy path)
        ├── scenes/             # Scene Plan files
        ├── scene_inputs/       # Scene input files (producer input)
        ├── assets_manifest.yaml
        └── output/             # Generated output (gitignored)
            ├── *.panelspec.json
            ├── *_attempt_*.png
            └── *.provenance.jsonl
```


## Running Tests

```bash
PYTHONPATH=src python -m pytest tests/ -v
```

## Design Document

See `DESIGN.md` for the full architecture specification.
