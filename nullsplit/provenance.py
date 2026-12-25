"""Machine-independent paths for the provenance stored in results files.

Every results file carries the command line and the parsed arguments that produced it, so a
number can always be traced to a run. Argparse defaults here are absolute paths, which depend
on the directory layout of the machine that ran the job. ``portable`` rewrites them before
they are stored: a path under the repository becomes repository-relative, one under the temp
directory becomes ``<temp>/...``, one under the home directory becomes ``~/...``, and
anything else keeps its last two components. Relative paths and non-path strings pass
through unchanged.
"""
from __future__ import annotations

import tempfile
from pathlib import Path


def _looks_absolute(s: str) -> bool:
    return (len(s) > 2 and s[1] == ":" and s[2] in "\\/") or s.startswith(("/", "~", "\\\\"))


def portable_path(s: str, repo: Path | str | None = None) -> str:
    p = Path(s).expanduser()
    try:
        rp = p.resolve()
    except Exception:  # pragma: no cover - exotic paths
        rp = p
    bases = []
    if repo is not None:
        bases.append((Path(repo).resolve(), ""))
    bases.append((Path(tempfile.gettempdir()).resolve(), "<temp>"))
    bases.append((Path.home().resolve(), "~"))
    for base, tag in bases:
        try:
            rel = rp.relative_to(base).as_posix()
        except ValueError:
            continue
        if tag == "":
            return rel if rel != "." else "."
        return tag if rel == "." else f"{tag}/{rel}"
    parts = rp.parts
    return "/".join(parts[-2:]) if len(parts) >= 2 else rp.as_posix()


def portable(value, repo: Path | str | None = None):
    """Apply :func:`portable_path` to every absolute-looking string in a nested structure."""
    if isinstance(value, str):
        return portable_path(value, repo) if _looks_absolute(value) else value
    if isinstance(value, dict):
        return {k: portable(v, repo) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(v, repo) for v in value]
    return value
