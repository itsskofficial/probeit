"""Single source of the version string.

Kept in its own leaf module so that low-level code (``report.schema`` stamping a
record, for instance) can read the version without importing the top-level
package, which would pull in every subpackage and create a layering cycle.
"""

from __future__ import annotations

__version__ = "0.1.0"
