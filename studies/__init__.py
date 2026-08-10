"""Studies.

Task-specific research questions live here, never in ``src/probeit/``. Each
subdirectory holds its own dataset, hypothesis RDMs, outcome metrics and a
``study.py`` exposing ``SPEC``, and registers what it needs at import time.

The engine is forbidden from importing anything under this directory; the rule
is enforced by import-linter in CI. See DECISIONS.md #8.
"""
