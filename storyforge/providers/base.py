"""Language-model provider interface.

Providers only return data validated against a Pydantic model. They never return
code, and nothing they return is executed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, TypeVar

from pydantic import BaseModel

from storyforge.models.reports import ModelCallRecord

OutputModel = TypeVar("OutputModel", bound=BaseModel)


class ProviderError(RuntimeError):
    """Sanitized provider failure. Never contains credentials."""


class ProviderSetupError(ProviderError):
    """Missing or invalid configuration (for example no API key)."""


@dataclass(frozen=True)
class StructuredResult(Generic[OutputModel]):  # noqa: UP046 - OutputModel is shared with LLMProvider
    value: OutputModel
    call: ModelCallRecord


class LLMProvider(ABC):
    name: str = "base"
    production: bool = False

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def generate_structured(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        output_model: type[OutputModel],
        seed: int,
        temperature: float = 0.7,
        max_tokens: int = 8000,
    ) -> StructuredResult[OutputModel]:
        """Return a validated ``output_model`` instance.

        Implementations must validate with Pydantic, retry with the validation
        error fed back to the model (bounded), and raise ``ProviderError`` on
        final failure.
        """

    @abstractmethod
    def ping(self) -> ModelCallRecord:
        """Minimal connectivity check."""
