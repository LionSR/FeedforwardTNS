"""Base classes of the declarative configuration, on msgspec structs.

Every configuration is frozen and keyword-only. A :class:`Choice` is one of
several alternatives for a field (a problem, an ansatz, an objective, ...); its
encoding carries its class name as ``type``, so files and JSON name the choice,
and msgspec validates every field on decoding.
"""

import hashlib
from pathlib import Path

import msgspec


class Config(msgspec.Struct, frozen=True, kw_only=True):
    pass


class Choice(Config, tag=True, tag_field="type"):
    pass


def load[T](path: Path, kind: type[T]) -> T:
    """Read a ``kind`` from a ``.toml`` or ``.json`` file, validating it."""
    path = Path(path)
    decode = msgspec.toml.decode if path.suffix == ".toml" else msgspec.json.decode
    return decode(path.read_bytes(), type=kind)


def dump(path: Path, value) -> None:
    """Write ``value`` as indented JSON."""
    Path(path).write_bytes(msgspec.json.format(msgspec.json.encode(value), indent=2))


def digest(config: Config, length: int = 10) -> str:
    """A stable hash: msgspec encodes fields in their declared order."""
    return hashlib.sha256(msgspec.json.encode(config)).hexdigest()[:length]
