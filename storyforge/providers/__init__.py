"""Language-model providers.

``HopscotchProvider`` serves every production call. ``FixtureProvider`` is a
deterministic offline generator for tests and explicitly requested offline demos;
production runs never fall back to it silently. ``ClaudeCliProvider`` (``claude_cli``)
is a TEST-ONLY backend that drives the local Claude Code CLI; it is returned only when
``STORYFORGE_LLM_PROVIDER=claude_cli`` is set explicitly, is never a fallback, and runs
that use it are recorded as non-production.
"""

from __future__ import annotations

from storyforge.config import StoryForgeConfig, testing_mode
from storyforge.providers.base import (
    LLMProvider,
    ProviderError,
    ProviderSetupError,
    StructuredResult,
)

FIXTURE_PROVIDER_NAME = "fixture"
HOPSCOTCH_PROVIDER_NAME = "hopscotch"
CLAUDE_CLI_PROVIDER_NAME = "claude_cli"


def get_provider(config: StoryForgeConfig, *, allow_fixture: bool = False) -> LLMProvider:
    """Return the configured provider.

    The fixture provider is only returned when ``config.llm_provider == "fixture"`` and either
    ``allow_fixture`` is set or the test suite is running (``STORYFORGE_TESTING=1``).
    The test-only ``claude_cli`` provider is only returned when it is named explicitly; no
    provider ever falls back to another one.
    """
    name = (config.llm_provider or HOPSCOTCH_PROVIDER_NAME).strip().lower()
    if name == FIXTURE_PROVIDER_NAME:
        if not (allow_fixture or testing_mode()):
            raise ProviderSetupError(
                "The fixture language-model provider is for tests and offline demos only and cannot be used "
                "for production runs. Unset STORYFORGE_LLM_PROVIDER (or set it to 'hopscotch') to use Hopscotch."
            )
        from storyforge.providers.fixture import FixtureProvider

        return FixtureProvider()
    if name == HOPSCOTCH_PROVIDER_NAME:
        from storyforge.providers.hopscotch import HopscotchProvider

        return HopscotchProvider(config)
    if name == CLAUDE_CLI_PROVIDER_NAME:
        from storyforge.providers.claude_cli import ClaudeCliProvider

        return ClaudeCliProvider()
    raise ProviderSetupError(
        f"Unknown language-model provider {name!r}; supported providers: hopscotch, fixture, claude_cli (test-only)."
    )


__all__ = [
    "CLAUDE_CLI_PROVIDER_NAME",
    "FIXTURE_PROVIDER_NAME",
    "HOPSCOTCH_PROVIDER_NAME",
    "LLMProvider",
    "ProviderError",
    "ProviderSetupError",
    "StructuredResult",
    "get_provider",
]
