#!/usr/bin/env bash
# StoryForge prerequisite checker. Run by `make setup` before anything is installed.
#
#   scripts/check_prereqs.sh            check everything `make setup` and rendering need
#   scripts/check_prereqs.sh --web      check only Node.js and pnpm (used by `make web` / `make lint`)
#   scripts/check_prereqs.sh --find-python
#                                       print the first Python that satisfies requires-python and exit
#
# It never installs anything. When something is missing or too old it prints the exact command for
# your OS and exits 1. Safe to run any number of times.
#
# Version sources (single source of truth, so the docs cannot drift):
#   Python  -> requires-python in pyproject.toml
#   pnpm    -> packageManager in apps/web/package.json
#   Node.js, Blender -> MIN_NODE and MIN_BLENDER below
# tests/unit/test_prereqs_docs.py checks that README.md and docs/index.html quote these versions.
#
# Written for bash 3.2 (the macOS default): no associative arrays, no ${var,,}.

set -u

MIN_NODE="20"
RECOMMENDED_NODE="22"
MIN_BLENDER="4.2"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

MIN_PYTHON="$(sed -n 's/^requires-python *= *">= *\([0-9.]*\)".*/\1/p' "$ROOT/pyproject.toml" | head -n 1)"
[ -n "$MIN_PYTHON" ] || MIN_PYTHON="3.12"
PNPM_PINNED="$(sed -n 's/.*"packageManager": *"pnpm@\([0-9.]*\)".*/\1/p' "$ROOT/apps/web/package.json" | head -n 1)"
[ -n "$PNPM_PINNED" ] || PNPM_PINNED="10"
PNPM_MAJOR="${PNPM_PINNED%%.*}"

# ---------------------------------------------------------------------------------------------- helpers

# version_ge A B: true when dotted version A >= B (missing parts count as 0).
version_ge() {
  awk -v a="$1" -v b="$2" 'BEGIN {
    na = split(a, x, "."); nb = split(b, y, "."); n = (na > nb) ? na : nb
    for (i = 1; i <= n; i++) { p = x[i] + 0; q = y[i] + 0; if (p > q) exit 0; if (p < q) exit 1 }
    exit 0 }'
}

# First dotted version number found in the input, e.g. "Blender 4.2.1 LTS" -> 4.2.1
first_version() { grep -o '[0-9][0-9]*\.[0-9][0-9]*\(\.[0-9][0-9]*\)\{0,1\}' | head -n 1; }

detect_os() {
  case "$(uname -s 2>/dev/null)" in
    Darwin) echo macos ;;
    Linux)
      if grep -qi microsoft /proc/version 2>/dev/null; then echo wsl
      elif command -v apt-get >/dev/null 2>&1; then echo debian
      elif command -v dnf >/dev/null 2>&1; then echo fedora
      elif command -v pacman >/dev/null 2>&1; then echo arch
      else echo linux
      fi ;;
    MINGW* | MSYS* | CYGWIN*) echo windows ;;
    *) echo unknown ;;
  esac
}
# STORYFORGE_PREREQS_OS (macos|debian|fedora|arch|wsl|linux|windows) overrides detection; used by tests.
OS="${STORYFORGE_PREREQS_OS:-$(detect_os)}"
BREW_PREFIX="$(brew --prefix 2>/dev/null || echo /opt/homebrew)"
# WSL is a regular Linux userland; use its package manager for install hints.
PKG="$OS"
if [ "$OS" = wsl ]; then
  if command -v apt-get >/dev/null 2>&1; then PKG=debian
  elif command -v dnf >/dev/null 2>&1; then PKG=fedora
  else PKG=linux
  fi
fi

if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
  C_OK=$'\033[32m'; C_WARN=$'\033[33m'; C_FAIL=$'\033[31m'; C_DIM=$'\033[2m'; C_OFF=$'\033[0m'
else
  C_OK=""; C_WARN=""; C_FAIL=""; C_DIM=""; C_OFF=""
fi

FAILS=0
WARNS=0
ok()   { printf '  %sok%s     %-9s %s\n' "$C_OK" "$C_OFF" "$1" "$2"; }
warn() { WARNS=$((WARNS + 1)); printf '  %swarn%s   %-9s %s\n' "$C_WARN" "$C_OFF" "$1" "$2"; }
fail() { FAILS=$((FAILS + 1)); printf '  %sFAIL%s   %-9s %s\n' "$C_FAIL" "$C_OFF" "$1" "$2"; }
hint() { printf '         %s%-9s %s%s\n' "$C_DIM" "" "$1" "$C_OFF"; }

# ---------------------------------------------------------------------------------- install commands
# Printed only; never executed.

install_hint() {
  case "$1:$PKG" in
    git:macos | make:macos) hint "install: xcode-select --install" ;;
    git:debian | make:debian) hint "install: sudo apt update && sudo apt install -y git make" ;;
    git:fedora | make:fedora) hint "install: sudo dnf install -y git make" ;;
    git:arch | make:arch) hint "install: sudo pacman -S --needed git make" ;;

    python:macos) hint "install: brew install python@3.13" ;;
    python:debian)
      hint "install: sudo apt update && sudo apt install -y python3 python3-venv"
      hint "         (Ubuntu 22.04 / Debian 12 ship an older Python: sudo add-apt-repository ppa:deadsnakes/ppa"
      hint "          && sudo apt install -y python3.12 python3.12-venv)" ;;
    python:fedora) hint "install: sudo dnf install -y python3.13" ;;
    python:arch) hint "install: sudo pacman -S --needed python" ;;

    venv:debian) hint "install: sudo apt install -y python3-venv   (or python3.12-venv / python3.13-venv)" ;;

    node:macos) hint "install: brew install node   (or with nvm: nvm install $RECOMMENDED_NODE)" ;;
    node:*)
      hint "install: curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash"
      hint "         then open a new terminal and run: nvm install $RECOMMENDED_NODE" ;;

    pnpm:macos) hint "install: brew install pnpm   (or: npm install -g pnpm@$PNPM_MAJOR)" ;;
    pnpm:*) hint "install: npm install -g pnpm@$PNPM_MAJOR   (or: curl -fsSL https://get.pnpm.io/install.sh | sh -)" ;;

    ffmpeg:macos)
      hint "install: brew install ffmpeg-full   (Homebrew's plain ffmpeg has no libass, which captions need)"
      hint "         it is keg-only (not on PATH), so then add to .env:"
      hint "           FFMPEG_PATH=$BREW_PREFIX/opt/ffmpeg-full/bin/ffmpeg"
      hint "           FFPROBE_PATH=$BREW_PREFIX/opt/ffmpeg-full/bin/ffprobe" ;;
    ffmpeg:debian) hint "install: sudo apt install -y ffmpeg" ;;
    ffmpeg:fedora) hint "install: sudo dnf install -y ffmpeg   (needs RPM Fusion enabled)" ;;
    ffmpeg:arch) hint "install: sudo pacman -S --needed ffmpeg" ;;

    blender:macos) hint "install: brew install --cask blender   (or download from https://www.blender.org/download/)" ;;
    blender:*)
      hint "install: sudo snap install blender --classic   (or download $MIN_BLENDER+ from https://www.blender.org/download/)"
      hint "         distro packages are often older than $MIN_BLENDER; set BLENDER_PATH if Blender is not on PATH" ;;
    *) hint "see the Prerequisites section of README.md" ;;
  esac
}

# --------------------------------------------------------------------------------------------- checks

# A setting from the environment, else the first non-empty value in the project's .env
# (the same rule as storyforge.config.load_dotenv_file).
setting() {
  local value
  eval "value=\${$1:-}"
  if [ -z "$value" ] && [ -f "$ROOT/.env" ]; then
    value="$(sed -n "s/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}$1[[:space:]]*=[[:space:]]*//p" "$ROOT/.env" \
      | sed 's/[[:space:]]*$//; s/^["'\'']//; s/["'\'']$//' | grep -v '^$' | head -n 1)"
  fi
  echo "$value"
}

# An explicit PYTHON=... is the only candidate; otherwise try the newest names first.
python_candidates() {
  if [ -n "${PYTHON:-}" ]; then echo "$PYTHON"; else echo python3.14 python3.13 python3.12 python3 python; fi
}

# Prints the path of the first interpreter that is new enough and can create a venv.
find_python() {
  local candidate path version
  for candidate in $(python_candidates); do
    path="$(command -v "$candidate" 2>/dev/null)" || continue
    version="$("$path" -c 'import platform; print(platform.python_version())' 2>/dev/null)" || continue
    version_ge "$version" "$MIN_PYTHON" || continue
    "$path" -c 'import venv, ensurepip' >/dev/null 2>&1 || continue
    echo "$path"
    return 0
  done
  return 1
}

check_tool_present() {  # name, required(1/0), description
  if command -v "$1" >/dev/null 2>&1; then
    ok "$1" "$("$1" --version 2>/dev/null | head -n 1)"
  elif [ "$2" = 1 ]; then
    fail "$1" "not found ($3)"; install_hint "$1"
  else
    warn "$1" "not found ($3)"; install_hint "$1"
  fi
}

check_python() {
  local path version found_old=""
  if path="$(find_python)"; then
    ok python "$("$path" -c 'import platform; print(platform.python_version())') ($path)"
    return
  fi
  # Explain why nothing qualified: too old, or new enough but missing venv/ensurepip.
  for candidate in $(python_candidates); do
    path="$(command -v "$candidate" 2>/dev/null)" || continue
    version="$("$path" -c 'import platform; print(platform.python_version())' 2>/dev/null)" || continue
    if version_ge "$version" "$MIN_PYTHON"; then
      fail python "Python $version at $path cannot create virtual environments (venv/ensurepip missing)"
      install_hint venv
      return
    fi
    [ -n "$found_old" ] || found_old="$version at $path"
  done
  if [ -n "$found_old" ]; then
    fail python "need Python $MIN_PYTHON+, found only $found_old"
  else
    fail python "Python $MIN_PYTHON+ not found"
  fi
  install_hint python
  [ -z "${PYTHON:-}" ] || hint "(PYTHON=$PYTHON was set, so only it was checked; unset it or point it at a $MIN_PYTHON+ interpreter)"
}

check_existing_venv() {
  local py="$ROOT/.venv/bin/python" version
  [ -d "$ROOT/.venv" ] || return 0
  if ! version="$("$py" -c 'import platform; print(platform.python_version())' 2>/dev/null)"; then
    fail venv ".venv exists but $py does not run (moved or deleted interpreter)"
    hint "fix: rm -rf .venv && make setup"
  elif ! version_ge "$version" "$MIN_PYTHON"; then
    fail venv ".venv uses Python $version; StoryForge needs $MIN_PYTHON+"
    hint "fix: rm -rf .venv && make setup"
  else
    ok venv ".venv (Python $version) will be reused"
  fi
}

check_node() {
  local version
  if ! command -v node >/dev/null 2>&1; then
    fail node "Node.js $MIN_NODE+ not found (builds the web UI)"; install_hint node; return
  fi
  version="$(node --version 2>/dev/null | sed 's/^v//')"
  if version_ge "$version" "$MIN_NODE"; then
    ok node "v$version"
  else
    fail node "Node.js v$version is too old; need $MIN_NODE+ ($RECOMMENDED_NODE LTS recommended)"; install_hint node
  fi
}

check_pnpm() {
  local version candidate
  if command -v pnpm >/dev/null 2>&1; then
    # Inside apps/web pnpm 10+ switches itself to the pinned version, so report that one.
    version="$(cd "$ROOT/apps/web" && pnpm --version 2>/dev/null | tail -n 1)"
    if [ -z "$version" ]; then
      fail pnpm "pnpm is on PATH but does not run"; install_hint pnpm
    elif version_ge "$version" "$PNPM_MAJOR"; then
      ok pnpm "$version (package.json pins pnpm@$PNPM_PINNED)"
    else
      fail pnpm "pnpm $version is too old; need $PNPM_MAJOR+ (package.json pins pnpm@$PNPM_PINNED)"; install_hint pnpm
    fi
    return
  fi
  # Installed by the pnpm installer but the shell profile change has not been picked up yet.
  for candidate in "${PNPM_HOME:-}/pnpm" "$HOME/Library/pnpm/pnpm" "$HOME/Library/pnpm/bin/pnpm" \
    "$HOME/.local/share/pnpm/pnpm" "$HOME/.local/share/pnpm/bin/pnpm"; do
    if [ -x "$candidate" ]; then
      fail pnpm "installed at $candidate but not on PATH"
      hint "fix: open a new terminal, or run: export PATH=\"$(dirname "$candidate"):\$PATH\""
      hint "     (on macOS bash, also make sure ~/.bash_profile sources ~/.bashrc)"
      return
    fi
  done
  fail pnpm "not found (Node.js package manager for the web UI)"
  install_hint pnpm
  hint "note: Node 25+ no longer ships corepack, so 'corepack enable' may not work"
}

find_blender() {
  local explicit
  explicit="$(setting BLENDER_PATH)"
  if [ -n "$explicit" ] && [ -x "$explicit" ]; then echo "$explicit"; return 0; fi
  command -v blender 2>/dev/null && return 0
  if [ -x /Applications/Blender.app/Contents/MacOS/Blender ]; then
    echo /Applications/Blender.app/Contents/MacOS/Blender; return 0
  fi
  return 1
}

check_blender() {
  local path version
  if ! path="$(find_blender)"; then
    warn blender "Blender $MIN_BLENDER+ not found (needed to render videos, not for setup)"; install_hint blender
    [ -z "${BLENDER_PATH:-}" ] || hint "(BLENDER_PATH=$BLENDER_PATH is not an executable file)"
    return
  fi
  version="$("$path" --background --factory-startup --version 2>/dev/null | grep -i '^blender' | first_version)"
  if [ -z "$version" ]; then
    warn blender "found at $path but could not read its version"
  elif version_ge "$version" "$MIN_BLENDER"; then
    ok blender "$version ($path)"
  else
    warn blender "Blender $version at $path is too old; need $MIN_BLENDER+"; install_hint blender
  fi
}

# Same lookup as storyforge.config.find_tool: $NAME_PATH (environment, then .env), else PATH.
find_media_tool() {  # ffmpeg | ffprobe
  local var explicit
  var="$(echo "$1" | tr '[:lower:]' '[:upper:]')_PATH"
  explicit="$(setting "$var")"
  if [ -n "$explicit" ] && [ -x "$explicit" ]; then echo "$explicit"; return 0; fi
  command -v "$1" 2>/dev/null
}

check_ffmpeg() {
  local tool path ffmpeg="" full_hint=""
  for tool in ffmpeg ffprobe; do
    if path="$(find_media_tool "$tool")"; then
      ok "$tool" "$("$path" -hide_banner -version 2>/dev/null | head -n 1 | cut -d" " -f1-3) ($path)"
      [ "$tool" = ffprobe ] || ffmpeg="$path"
    else
      warn "$tool" "not found (needed to render videos and for make test, not for setup)"; install_hint ffmpeg
      return
    fi
  done
  if ! "$ffmpeg" -hide_banner -filters 2>/dev/null | grep -q ' ass '; then
    warn ffmpeg "this FFmpeg has no libass 'ass' filter (captions will fail)"
    for full_hint in /opt/homebrew/opt/ffmpeg-full/bin /usr/local/opt/ffmpeg-full/bin; do
      if [ -x "$full_hint/ffmpeg" ]; then
        hint "ffmpeg-full is installed but not used. Add to .env:"
        hint "  FFMPEG_PATH=$full_hint/ffmpeg"
        hint "  FFPROBE_PATH=$full_hint/ffprobe"
        return
      fi
    done
    install_hint ffmpeg
  fi
}

# ----------------------------------------------------------------------------------------------- main

case "${1:-}" in
  --find-python)
    find_python
    exit $? ;;
  --web)
    check_node
    check_pnpm
    if [ "$FAILS" -gt 0 ]; then
      printf '\nThe web UI needs Node.js %s+ and pnpm. Install the missing tools above, then rerun.\n' "$MIN_NODE"
      exit 1
    fi
    exit 0 ;;
  "" | --setup) ;;
  *)
    echo "usage: $0 [--setup | --web | --find-python]" >&2
    exit 2 ;;
esac

if [ "$OS" = windows ]; then
  echo "StoryForge does not run in native Windows shells (Git Bash, MSYS, Cygwin)."
  echo "Install WSL 2 with Ubuntu (in PowerShell: wsl --install), then clone and run make setup inside WSL."
  exit 1
fi

echo "Checking StoryForge prerequisites ($OS)..."
echo "Required for make setup:"
check_tool_present git 0 "only needed to clone and update the repository"
check_tool_present make 1 "runs the setup and run targets"
check_python
check_existing_venv
check_node
check_pnpm
echo "Required to render videos (checked again by make doctor):"
check_blender
check_ffmpeg
[ "$OS" != wsl ] || hint "WSL: Blender needs working GPU/OpenGL support inside WSL to render; this setup is not regularly tested."

echo
if [ "$FAILS" -gt 0 ]; then
  printf '%s%d required prerequisite(s) missing.%s Nothing was installed. Fix the items marked FAIL, then rerun make setup.\n' \
    "$C_FAIL" "$FAILS" "$C_OFF"
  exit 1
fi
if [ "$WARNS" -gt 0 ]; then
  echo "Setup can continue. Install the items marked warn before generating a video."
else
  echo "All prerequisites found."
fi
exit 0
