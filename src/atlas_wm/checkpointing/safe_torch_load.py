"""Restricted unpickler for legacy PyTorch pickle checkpoints.

PyTorch checkpoint loading is pickle-based. Production checkpoint I/O stays on
safetensors; this module only supplies a pickle module that resolves tensor
reconstruction globals. Callers (the migration script) pass it to the legacy
loader so arbitrary classes and functions cannot be imported.
"""

from __future__ import annotations

import io
import pickle
from typing import Any

# Globals that appear in ordinary tensor state-dict pickles. Anything else
# is treated as a crafted payload.
_ALLOWED_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("collections", "OrderedDict"),
        ("torch._utils", "_rebuild_tensor"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch._utils", "_rebuild_tensor_v3"),
        ("torch._utils", "_rebuild_parameter"),
        ("torch._utils", "_rebuild_parameter_with_state"),
        ("torch", "Tensor"),
        ("torch", "Size"),
        ("torch", "device"),
        ("torch", "dtype"),
        ("torch", "storage"),
        ("torch.storage", "_load_from_bytes"),
        ("torch.storage", "_TypedStorage"),
        ("torch.storage", "TypedStorage"),
        ("torch.storage", "UntypedStorage"),
        ("_codecs", "encode"),
    }
)

_ALLOWED_STORAGE_NAMES: frozenset[str] = frozenset(
    {
        "Storage",
        "UntypedStorage",
        "TypedStorage",
        "FloatStorage",
        "DoubleStorage",
        "HalfStorage",
        "BFloat16Storage",
        "ByteStorage",
        "CharStorage",
        "ShortStorage",
        "IntStorage",
        "LongStorage",
        "BoolStorage",
        "ComplexFloatStorage",
        "ComplexDoubleStorage",
        "QInt8Storage",
        "QInt32Storage",
        "QUInt8Storage",
        "QUInt4x2Storage",
        "QUInt2x4Storage",
    }
)


def _is_allowed_global(module: str, name: str) -> bool:
    if (module, name) in _ALLOWED_GLOBALS:
        return True
    if module in {"torch", "torch.storage"} and name in _ALLOWED_STORAGE_NAMES:
        return True
    return False


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that refuses any global outside the tensor allowlist."""

    def find_class(self, module: str, name: str) -> Any:
        if not _is_allowed_global(module, name):
            raise pickle.UnpicklingError(
                f"refusing to unpickle {module}.{name}: only tensor reconstruction "
                "globals are allowed"
            )
        return super().find_class(module, name)


class RestrictedPickleModule:
    """Minimal pickle-module stand-in accepted by the legacy PyTorch loader.

    The weights-only mode of that loader rejects an explicit pickle module, so
    callers that need this allowlist disable weights-only and pass this module
    instead. Safety comes from :meth:`RestrictedUnpickler.find_class`, not from
    the default unpickler.
    """

    Unpickler = RestrictedUnpickler
    Pickler = pickle.Pickler
    HIGHEST_PROTOCOL = pickle.HIGHEST_PROTOCOL
    DEFAULT_PROTOCOL = pickle.DEFAULT_PROTOCOL

    @staticmethod
    def load(file: Any, **kwargs: Any) -> Any:
        return RestrictedUnpickler(file, **kwargs).load()

    @staticmethod
    def loads(data: bytes, **kwargs: Any) -> Any:
        return RestrictedUnpickler(io.BytesIO(data), **kwargs).load()

    @staticmethod
    def dump(obj: Any, file: Any, protocol: int | None = None) -> None:
        pickle.Pickler(file, protocol=protocol).dump(obj)

    @staticmethod
    def dumps(obj: Any, protocol: int | None = None) -> bytes:
        return pickle.dumps(obj, protocol=protocol)
