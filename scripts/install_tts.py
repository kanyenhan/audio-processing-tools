#!/usr/bin/env python
"""Install the optional TTS extra (Kokoro-82M speech synthesis).

Run from the project root with the app's own interpreter:

    poetry run python scripts/install_tts.py

Installs requirements-tts.txt into the current environment, then pre-downloads
the spaCy ``en_core_web_sm`` model that misaki needs for English G2P, and
finally verifies the whole TTS import chain actually works.  Safe to re-run:
pip is idempotent.  Restart the app afterwards to enable the TTS panel.

Why a separate requirements file instead of pyproject.toml: kokoro 0.9.4 /
misaki 0.9.4 declare ``requires-python <3.13``, which blocks poetry's resolver
on Python 3.14.  pip resolves the same set fine on 3.14 once the
requires-python cap is ignored (see --ignore-requires-python below): torch
ships cp314 wheels for macOS arm64 / Linux / Windows, and the only sdist-built
deps are jieba + docopt (both pure Python).

Coexistence with poetry: ``poetry install`` (run by start-macos.sh on every
launch) re-syncs tokenizers/huggingface-hub to poetry.lock's pins.  The
transformers version required here (>=5.27.1) is the one whose own
tokenizers/huggingface-hub ranges match those pins, so the two installs
coexist; the final import check below catches any future drift.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REQ_FILE = Path(__file__).resolve().parent.parent / "requirements-tts.txt"


def run(args: list[str]) -> int:
    print("+", " ".join(args), flush=True)
    return subprocess.call(args)


def main() -> int:
    if not REQ_FILE.exists():
        print(f"error: {REQ_FILE} not found", file=sys.stderr)
        return 1
    # Install into the environment running this script (the app's venv).
    # --ignore-requires-python overrides kokoro/misaki's "<3.13" cap; both
    # packages are pure Python / ship compatible wheels, so it is safe here.
    rc = run(
        [sys.executable, "-m", "pip", "install", "--ignore-requires-python", "-r", str(REQ_FILE)]
    )
    if rc != 0:
        print("error: pip install failed", file=sys.stderr)
        return rc
    # kokoro is installed separately with --no-deps: it declares a hard
    # "misaki[en]" dependency, and that extra pulls spacy-curated-transformers
    # (thinc<9.2 -> blis 0.7.x sdists) which cannot build on Python 3.14.
    # kokoro's runtime imports (misaki.en/espeak, torch, transformers,
    # huggingface_hub, loguru, numpy) are all covered by requirements-tts.txt,
    # so --no-deps skips nothing that is actually used.  Pinned to an exact
    # version on purpose: a future kokoro release could add real dependencies
    # that --no-deps would silently miss.
    rc = run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--ignore-requires-python",
            "--no-deps",
            "kokoro==0.9.4",
        ]
    )
    if rc != 0:
        print("error: kokoro install failed", file=sys.stderr)
        return rc
    # Pre-download the spaCy English model misaki uses for English G2P.
    # Best-effort: if this fails (e.g. no network), misaki retries on the
    # first English synthesis, so it is not fatal.
    rc = run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    if rc != 0:
        print(
            "warning: en_core_web_sm download failed; it will be retried on the "
            "first English synthesis.",
            file=sys.stderr,
        )
    # Verify the full TTS import chain in this environment.  Catches version
    # conflicts at install time — e.g. a later `poetry install` re-syncing
    # tokenizers/huggingface-hub past what transformers accepts (re-run this
    # script then; the transformers range in requirements-tts.txt tracks the
    # poetry.lock pins).
    check = (
        "import sys, app.tts\n"
        "if app.tts.TTS_AVAILABLE:\n"
        "    print('TTS import check: OK')\n"
        "else:\n"
        "    print('TTS import check: FAILED\\n' + app.tts.TTS_IMPORT_ERROR,\n"
        "          file=sys.stderr)\n"
        "    sys.exit(1)\n"
    )
    rc = subprocess.call(
        [sys.executable, "-c", check], env={**os.environ, "PYTHONPATH": str(REQ_FILE.parent)}
    )
    if rc != 0:
        print(
            "error: TTS import verification failed (see above).  If a "
            "`poetry install` just re-synced tokenizers/huggingface-hub, "
            "re-run this script.",
            file=sys.stderr,
        )
        return rc
    print("\nDone. Restart the app to enable the TTS panel.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
