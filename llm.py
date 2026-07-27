"""Pluggable LLM interface plus an offline heuristic backend.

Production: implement `LLMClient.complete()` against your provider and pass an
instance into the pipeline. Nothing else in the codebase needs to change.

Offline demo: `HeuristicLLM` provides deterministic, evidence-aware behavior with
no network calls so the whole pipeline runs from the standard library alone.
"""

from __future__ import annotations

from typing import Protocol


class LLMClient(Protocol):
    """Minimal interface the pipeline needs from a language model."""

    name: str

    def complete(self, system: str, user: str) -> str:
        """Return the model's text completion for the given prompts."""
        ...


class HeuristicLLM:
    """A dependency-free stand-in for a real LLM.

    It does NOT actually call `complete()` for scoring — the screening agent uses
    structured evidence directly (see screening_agent.py). This class exists so the
    pipeline has a `model` name to record for provenance and so callers can swap in
    a real client with the same shape.
    """

    name = "heuristic-mock-v1"

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - stub
        return (
            "[HeuristicLLM] No generative backend configured. "
            "The pipeline scores from structured evidence deterministically."
        )
