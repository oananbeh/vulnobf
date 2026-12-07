#!/usr/bin/env bash
# Needs Hugging Face access. Pins revisions, downloads PrimeVul paired splits, builds obfuscated/normalized variants.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/pin_revisions.py
python -m src.data.prepare --compile-check
