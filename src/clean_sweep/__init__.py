"""Clean Sweep: real-time RF spectrum capture, verification, and coordination export."""

from __future__ import annotations

from importlib import metadata as _metadata
from pathlib import Path
import tomllib


def _resolve_version() -> str:
    """Resolve app version from `pyproject.toml` (single source of truth) or package metadata."""
    # Prefer pyproject.toml when running from source or inside a frozen bundle that ships it.
    from clean_sweep.platform_utils import get_resource_path

    candidates = (
        get_resource_path("pyproject.toml"),
        Path(__file__).resolve().parents[2] / "pyproject.toml",
    )
    for pyproject in candidates:
        if pyproject.is_file():
            try:
                data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
                ver = data.get("project", {}).get("version")
                if isinstance(ver, str) and ver.strip():
                    return ver.strip()
            except Exception:
                pass

    for dist_name in ("clean-sweep", "tinysa-rf-capture"):
        try:
            ver = _metadata.version(dist_name)
            if ver:
                return ver
        except _metadata.PackageNotFoundError:
            continue
    return "0.2.0"


__version__ = _resolve_version()
