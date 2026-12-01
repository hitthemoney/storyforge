"""Credential loading order and secrecy. Uses fake keys only; never reads the real key file."""

from __future__ import annotations

from pathlib import Path

import pytest

from storyforge import credentials
from storyforge.credentials import (
    SETUP_INSTRUCTIONS,
    CredentialError,
    Secret,
    hopscotch_key_present,
    load_hopscotch_key,
    register_secret,
    sanitize,
)

FAKE_ENV_KEY = "hs-env-FAKEKEY-0123456789abcdef"
FAKE_FILE_KEY = "hs-file-FAKEKEY-9876543210fedcba"


@pytest.fixture()
def isolated_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run with an empty cwd and a fake project root so the real API_KEY.txt is never read."""
    work = tmp_path / "work"
    work.mkdir()
    fake_root = tmp_path / "root"
    fake_root.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(credentials, "project_root", lambda: fake_root)
    return work


def test_environment_variable_takes_precedence(isolated_dirs: Path) -> None:
    (isolated_dirs / "API_KEY.txt").write_text(FAKE_FILE_KEY + "\n", encoding="utf-8")
    secret = load_hopscotch_key(environ={"HOPSCOTCH_API_KEY": f"  {FAKE_ENV_KEY}  "})
    assert secret.reveal() == FAKE_ENV_KEY
    assert secret.source == "environment"


def test_file_first_nonempty_trimmed_line(isolated_dirs: Path) -> None:
    (isolated_dirs / "API_KEY.txt").write_text(f"\n   \n  {FAKE_FILE_KEY}  \nsecond-line\n", encoding="utf-8")
    secret = load_hopscotch_key(environ={})
    assert secret.reveal() == FAKE_FILE_KEY
    assert secret.source.startswith("file:")


def test_blank_environment_falls_back_to_file(isolated_dirs: Path) -> None:
    (isolated_dirs / "API_KEY.txt").write_text(FAKE_FILE_KEY, encoding="utf-8")
    secret = load_hopscotch_key(environ={"HOPSCOTCH_API_KEY": "   "})
    assert secret.reveal() == FAKE_FILE_KEY


def test_search_dirs_are_checked_first(isolated_dirs: Path, tmp_path: Path) -> None:
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "API_KEY.txt").write_text(FAKE_FILE_KEY, encoding="utf-8")
    (isolated_dirs / "API_KEY.txt").write_text("hs-other-FAKEKEY-000000000000", encoding="utf-8")
    assert load_hopscotch_key(environ={}, search_dirs=[extra]).reveal() == FAKE_FILE_KEY


def test_missing_key_raises_setup_error(isolated_dirs: Path) -> None:
    (isolated_dirs / "API_KEY.txt").write_text("\n\n   \n", encoding="utf-8")
    with pytest.raises(CredentialError) as raised:
        load_hopscotch_key(environ={})
    assert str(raised.value) == SETUP_INSTRUCTIONS
    assert "HOPSCOTCH_API_KEY" in SETUP_INSTRUCTIONS
    assert not hopscotch_key_present(environ={})


def test_secret_never_revealed_by_repr_or_str() -> None:
    secret = Secret(FAKE_ENV_KEY, source="environment")
    assert FAKE_ENV_KEY not in repr(secret)
    assert FAKE_ENV_KEY not in str(secret)
    assert FAKE_ENV_KEY not in f"{secret}"
    assert FAKE_ENV_KEY not in repr([secret])


def test_sanitize_removes_registered_and_generic_keys() -> None:
    register_secret(FAKE_ENV_KEY)
    message = f"failed with key {FAKE_ENV_KEY} and header Authorization: Bearer abcdefghijklmnop12345"
    cleaned = sanitize(message)
    assert FAKE_ENV_KEY not in cleaned
    assert "abcdefghijklmnop12345" not in cleaned
    assert "***" in cleaned


def test_private_secrets_folder_is_preferred(isolated_dirs: Path) -> None:
    secret_dir = isolated_dirs / "private" / "secrets"
    secret_dir.mkdir(parents=True)
    (secret_dir / "API_KEY.txt").write_text(FAKE_FILE_KEY + "\n", encoding="utf-8")
    (isolated_dirs / "API_KEY.txt").write_text("hs-other-FAKEKEY-000000000000", encoding="utf-8")
    secret = load_hopscotch_key(environ={}, search_dirs=[isolated_dirs])
    assert secret.reveal() == FAKE_FILE_KEY
