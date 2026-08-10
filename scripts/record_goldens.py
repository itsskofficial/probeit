"""Regenerate the Layer B golden fixture.

Run deliberately, and say why in the commit message::

    python scripts/record_goldens.py

Recording is a separate, explicit step from verifying. A suite that rewrites
its own expectations when they fail is not a suite.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from tests.fixtures.test_golden import GOLDEN_PATH, compute_goldens  # noqa: E402


def main() -> int:
    import numpy
    import sklearn

    values = compute_goldens()
    payload = {
        "note": "Regenerate with: python scripts/record_goldens.py",
        "recorded_on": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": numpy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "fixture": "probeit.data.synthetic.contrast(seed=42)",
        "values": values,
    }

    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"wrote {GOLDEN_PATH}")
    for key, value in values.items():
        print(f"  {key:36} {value!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
