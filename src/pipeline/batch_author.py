"""
batch_author.py — one LLM call authors every panel's scene prompt for a scene.

DESIGN.md §20 (TODO item 31, step 4). Replaces N cold-start Scene Prompt
Generator calls with a single per-scene call.

Why: the per-panel generator is a lossy rewriter that only ever sees one panel
plus its neighbours, so it cannot deliberately hold a detail constant across
siblings or vary wording between them. A batch author sees the whole scene and
can do both.

What it does NOT do: guarantee anything. Invariant state is guaranteed by the
deterministic layers (3b environment_state, 3c environment_condition, 4 character
identity/costume/condition), not by prose. The batch improves coherence and
variation on top of those guarantees.

Failure model (locked): all-or-nothing per scene, 2 attempts total.
Single-panel regeneration NEVER re-runs a batch — it revises that one panel's
prompt with siblings as context through the single-panel path.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any


class BatchAuthorError(Exception):
    """The batch author failed to return one usable prompt per panel."""


@dataclass(frozen=True)
class BatchAuthorResult:
    """Result of one batch authorship call."""

    prompts: dict[str, str]      # panel_id -> scene prompt
    batch_id: str
    attempts: int
    model: str

    def meta_for(self, panel_id: str) -> dict[str, Any]:
        """Provenance metadata for one panel of this batch."""
        order = list(self.prompts)
        return {
            "batch_id": self.batch_id,
            "batch_index": order.index(panel_id),
            "batch_size": len(order),
            "batch_scope": "scene",
            "batch_attempts": self.attempts,
        }


class BatchScenePromptAuthor:
    """Authors every panel's scene prompt for ONE scene in a single call."""

    MAX_ATTEMPTS = 2   # locked: 2 attempts total (one call, one auto-retry)

    def __init__(self, model: str):
        self.model = model

    # -- prompts ------------------------------------------------------------

    def _build_system_prompt(self) -> str:
        return """You are a scene prompt writer for a graphic novel production pipeline.

You receive EVERY panel of one scene, in reading order, and write ONE scene prompt
per panel in a single pass.

RULES:
1. Return exactly one prompt per panel, in the order given. The number of prompts
   MUST EXACTLY EQUAL the number of panels.
2. Each prompt is 2-4 sentences, second person present tense ("We see...").
3. Hold the scene's invariants CONSTANT across every panel: the environment state
   (time of day, sky, weather, lighting), any environment condition, and each
   character's identity, costume and physical condition. Never contradict,
   soften, or silently repair them.
4. VARY what should vary: composition, camera framing, staging within the frame,
   and phrasing. Do not reuse the same sentence pattern panel after panel.
5. Every prompt must be ABSOLUTE and self-contained. The image model reading it
   has no memory of other panels: describe position in frame, pose, action and
   what is visible, never references like "he turns" or "as before".
6. Do not invent characters, animals or bystanders that the panel does not list.
7. Do not describe text, speech bubbles, lettering or captions.

Your output shape is validated. Return JSON: {"prompts": ["...", "..."]}"""

    def _build_user_prompt(self, panel_specs: list[dict[str, Any]]) -> str:
        blocks: list[str] = []

        first = panel_specs[0]
        style = first.get("style", {})
        visual = style.get("visual_style", {})
        if visual.get("prompt_tokens"):
            blocks.append(f"Visual style: {visual['prompt_tokens']}")
        if style.get("lighting_defaults"):
            blocks.append(f"Lighting default: {style['lighting_defaults']}")

        env_state = first.get("environment_state") or {}
        if isinstance(env_state, dict) and env_state:
            rendered = "; ".join(
                f"{str(k).replace('_', ' ')}: {v}"
                for k, v in env_state.items() if v not in (None, "")
            )
            if rendered:
                blocks.append(
                    f"ENVIRONMENT STATE (constant for every panel): {rendered}"
                )

        blocks.append(f"\nPanels ({len(panel_specs)}), in reading order:")
        for index, spec in enumerate(panel_specs):
            lines = [f"\n--- Panel {index + 1} of {len(panel_specs)} ---"]
            lines.append(
                f"Shot: {spec.get('shot_type', '')}; Mood: {spec.get('mood', '')}"
            )
            env = spec.get("environment") or {}
            if env:
                lines.append(
                    f"Environment: {env.get('prompt_tokens', {}).get('identity', '')}"
                )
            if spec.get("environment_condition"):
                lines.append(f"Environment condition: {spec['environment_condition']}")
            for char in spec.get("characters", []):
                identity = char.get("prompt_tokens", {}).get("identity", "")
                lines.append(f"Character {char.get('display_name', '')}: {identity}")
                if char.get("condition"):
                    lines.append(f"  Physical condition: {char['condition']}")
            lines.append(f"Panel description: {spec.get('description', '')}")
            blocks.append("\n".join(lines))

        blocks.append(
            f"\nWrite exactly {len(panel_specs)} scene prompts, one per panel, in order."
        )
        return "\n".join(blocks)

    # -- validation ---------------------------------------------------------

    @staticmethod
    def _extract_prompts(payload: Any, expected: int) -> list[str]:
        """Pull the ordered prompt list out of the model payload and validate it."""
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError as e:
                raise BatchAuthorError(f"batch response was not JSON: {e}") from e
        if isinstance(payload, dict):
            prompts = payload.get("prompts")
        elif isinstance(payload, list):
            prompts = payload
        else:
            prompts = None
        if not isinstance(prompts, list):
            raise BatchAuthorError("batch response had no 'prompts' array")
        if len(prompts) != expected:
            raise BatchAuthorError(
                f"batch returned {len(prompts)} prompts, expected {expected}"
            )
        cleaned = [str(p).strip() for p in prompts]
        blank = [i + 1 for i, p in enumerate(cleaned) if not p]
        if blank:
            raise BatchAuthorError(f"batch returned blank prompts at position {blank}")
        return cleaned

    # -- call ---------------------------------------------------------------

    def author(
        self,
        panel_specs: list[dict[str, Any]],
        call_llm: Any = None,
    ) -> BatchAuthorResult:
        """
        Author one scene prompt per panel.

        Args:
            panel_specs: PanelSpec dicts in reading order.
            call_llm: Optional callable (model, system_prompt, user_prompt) -> dict|str.
                      Defaults to the real OpenAI API.

        Raises:
            BatchAuthorError: after MAX_ATTEMPTS unsuccessful attempts.
        """
        if not panel_specs:
            raise BatchAuthorError("no panels to author")

        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(panel_specs)
        expected = len(panel_specs)
        batch_id = f"b_{uuid.uuid4().hex[:12]}"
        last_error: Exception | None = None

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                payload = (call_llm or self._call_openai)(
                    self.model, system_prompt, user_prompt
                )
                prompts = self._extract_prompts(payload, expected)
            except (BatchAuthorError, ValueError, KeyError) as e:
                last_error = e
                continue
            return BatchAuthorResult(
                prompts={
                    spec["panel_id"]: prompt
                    for spec, prompt in zip(panel_specs, prompts)
                },
                batch_id=batch_id,
                attempts=attempt,
                model=self.model,
            )

        raise BatchAuthorError(
            f"batch authorship failed after {self.MAX_ATTEMPTS} attempts: {last_error}"
        )

    def _call_openai(self, model: str, system_prompt: str, user_prompt: str) -> Any:
        """Real API call. Returns the parsed JSON payload."""
        from openai import OpenAI

        client = OpenAI()
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.7,
                response_format={"type": "json_object"},
            )
            return response.choices[0].message.content
        except Exception as e:  # pragma: no cover - network path
            raise BatchAuthorError(f"batch authorship call failed: {e}") from e
