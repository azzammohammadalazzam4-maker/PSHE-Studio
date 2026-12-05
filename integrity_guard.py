"""Detect accidental removal of PSHE author attribution files and branding."""

from __future__ import annotations

import hashlib
from pathlib import Path


FOUNDER_IDENTITY = "Mohammed Hussam Al-Azzam | محمد حسام العزام"
FOUNDER_SHA256 = "ed76f14a4c0a759ecb435819d13d51f644bcf94ef717d32186e852469147f608"
BRAND_LINE = (
    "PSHE Studio — Founded & Engineered by Mohammed Hussam Al-Azzam "
    "(محمد حسام العزام) & Team"
)
UI_BRAND_MARKER = BRAND_LINE.replace("&", "&amp;")


class IntegrityError(RuntimeError):
    """Raised when required attribution files or their identity are missing."""


def verify_integrity(project_root: str | Path | None = None) -> None:
    root = Path(project_root) if project_root is not None else Path(__file__).parent
    identity_hash = hashlib.sha256(FOUNDER_IDENTITY.encode("utf-8")).hexdigest()
    if identity_hash != FOUNDER_SHA256:
        raise IntegrityError("PSHE author identity fingerprint does not match.")

    required = {
        "AUTHORS.md": FOUNDER_IDENTITY,
        "README.md": FOUNDER_IDENTITY,
        "pshe_studio.py": UI_BRAND_MARKER,
    }
    missing_or_changed = []
    for filename, required_text in required.items():
        path = root / filename
        if not path.is_file():
            missing_or_changed.append(filename)
            continue
        if required_text not in path.read_text(encoding="utf-8"):
            missing_or_changed.append(filename)
    if missing_or_changed:
        files = ", ".join(missing_or_changed)
        raise IntegrityError(
            "PSHE attribution check failed. Required author notice is missing "
            f"or changed in: {files}. Restore the original attribution files."
        )
