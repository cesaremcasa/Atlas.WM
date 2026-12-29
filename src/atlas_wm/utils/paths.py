"""Path validation helpers for filesystem access.

These helpers normalize paths and, when a base directory is known, keep
resolved targets inside that directory. They reject NUL bytes, empty paths,
and ``..`` / symlink escapes from the allowed base.
"""

from __future__ import annotations

import os
from pathlib import Path


class UnsafePathError(ValueError):
    """Raised when a path is empty, contains a NUL, or escapes its base."""


def reject_unsafe_path_string(path: str) -> str:
    """Return *path* after rejecting empty strings and NUL bytes."""
    if not isinstance(path, str) or path == "":
        raise UnsafePathError("path must be a non-empty string")
    if "\x00" in path:
        raise UnsafePathError("path contains a NUL byte")
    return path


def normalize_path(path: str) -> str:
    """Return an absolute, symlink-resolved path.

    ``os.path.realpath`` is used so a later prefix check sees the real
    filesystem location rather than a ``..`` or symlink disguise.
    """
    reject_unsafe_path_string(path)
    return os.path.realpath(os.path.abspath(path))


def is_within_directory(path: str, base_dir: str) -> bool:
    """True if *path* resolves to *base_dir* or a descendant of it."""
    resolved = normalize_path(path)
    base = normalize_path(base_dir)
    try:
        return os.path.commonpath([resolved, base]) == base
    except ValueError:
        # Different drives on Windows.
        return False


def ensure_within_directory(path: str, base_dir: str) -> str:
    """Normalize *path* and require it to stay inside *base_dir*."""
    resolved = normalize_path(path)
    base = normalize_path(base_dir)
    if os.path.commonpath([resolved, base]) != base:
        raise UnsafePathError(f"path {path!r} resolves to {resolved!r}, which is outside {base!r}")
    # CodeQL PathInjection: normalize, then prefix-check the resolved path.
    prefix = base if base.endswith(os.sep) else base + os.sep
    if resolved != base and not resolved.startswith(prefix):
        raise UnsafePathError(f"path {path!r} resolves to {resolved!r}, which is outside {base!r}")
    return resolved


def safe_basename(name: str) -> str:
    """Return *name* if it is a single path component with no traversal."""
    reject_unsafe_path_string(name)
    if name in (os.curdir, os.pardir):
        raise UnsafePathError(f"refusing special path component {name!r}")
    if os.path.isabs(name) or "/" in name or "\\" in name:
        raise UnsafePathError(f"expected a bare filename, got {name!r}")
    if name != os.path.basename(name):
        raise UnsafePathError(f"expected a bare filename, got {name!r}")
    return name


def safe_join(base_dir: str, *parts: str) -> str:
    """Join *parts* under *base_dir* and require the result to stay inside it.

    Each part must be a bare filename (no separators, no ``..``). The joined
    path is resolved with ``realpath`` so a symlink inside *base_dir* cannot
    point outside it.
    """
    reject_unsafe_path_string(base_dir)
    if not parts:
        return normalize_path(base_dir)
    cleaned = [safe_basename(part) for part in parts]
    joined = os.path.join(base_dir, *cleaned)
    return ensure_within_directory(joined, base_dir)


def resolve_config_base(config_path: str, base_ref: str) -> str:
    """Resolve a YAML ``_base`` reference relative to *config_path*.

    ``_base`` must be a relative path. The resolved file must stay inside the
    config file's directory or that directory's parent, which is enough for
    the repository layout ``configs/experiments/*.yaml`` → ``../base.yaml``.
    Absolute references and deeper ``..`` walks are rejected.
    """
    reject_unsafe_path_string(config_path)
    reject_unsafe_path_string(base_ref)
    if os.path.isabs(base_ref):
        raise UnsafePathError(f"_base must be a relative path, got {base_ref!r}")

    config_dir = normalize_path(os.path.dirname(os.path.abspath(config_path)) or ".")
    parent_dir = normalize_path(os.path.dirname(config_dir) or config_dir)
    candidate = os.path.normpath(os.path.join(config_dir, base_ref))
    resolved = normalize_path(candidate)

    allowed = False
    for root in (config_dir, parent_dir):
        prefix = root if root.endswith(os.sep) else root + os.sep
        if resolved == root or resolved.startswith(prefix):
            allowed = True
            break
    if not allowed:
        raise UnsafePathError(
            f"_base {base_ref!r} resolves to {resolved!r}, which is outside "
            f"{config_dir!r} and its parent {parent_dir!r}"
        )
    return resolved


def require_suffix(path: str, suffix: str) -> str:
    """Return *path* if it ends with *suffix* (case-sensitive)."""
    reject_unsafe_path_string(path)
    if not path.endswith(suffix):
        raise UnsafePathError(f"path must end with {suffix!r}, got {path!r}")
    return path


def as_str_path(path: str | os.PathLike[str]) -> str:
    """Convert a path-like value to ``str`` and reject unsafe strings."""
    return reject_unsafe_path_string(os.fspath(path))


def existing_file(path: str) -> str:
    """Normalize *path* and require that it is an existing regular file."""
    resolved = normalize_path(path)
    if not Path(resolved).is_file():
        raise FileNotFoundError(f"file not found: {path!r}")
    return resolved
