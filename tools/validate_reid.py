"""Validate the canonical ReID artifact without changing project files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from promote_model import sha256, validate_reid_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("models/reid_best.pt"))
    args = parser.parse_args()
    path = args.path.expanduser().resolve()
    result = {"path": str(path), "sha256": sha256(path), "validation": validate_reid_checkpoint(path)}
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
