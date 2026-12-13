"""Minimal inference response contract for the direct-transfer selector."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class MultimodalSample:
    sample_id: str
    dataset: str
    question: str
    image_paths: Sequence[str] = field(default_factory=tuple)
    choices: Sequence[str] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.sample_id or not self.question.strip():
            raise ValueError("Sample ID and question must be nonempty")

    def validate_images(self):
        if not self.image_paths or any(not Path(p).is_file() for p in self.image_paths):
            raise FileNotFoundError("Sample requires existing image files")


@dataclass(frozen=True)
class EvaluationTarget:
    sample_id: str
    answers: Sequence[str]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.0
    top_p: float | None = None
    max_tokens: int = 256
    seed: int | None = None
    request_logprobs: bool = False
    output_schema: dict[str, Any] | None = None
    presence_penalty: float | None = None


@dataclass
class GenerationResponse:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    logprobs: list[float] = field(default_factory=list)
    latency_seconds: float = 0.0
    finish_reason: str | None = None
