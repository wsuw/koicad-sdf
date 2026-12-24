"""Allow invoking ``koicad-sdf`` via ``python -m koicad_sdf``."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
