"""Offline IBM target selection using installed Qiskit FakeBackend snapshots."""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from typing import Any

from qiskit.providers import BackendV2
from qiskit_ibm_runtime.fake_provider import (
    FakeAachen,
    FakeBoston,
    FakeFez,
    FakeKingston,
    FakeNighthawk,
    FakeTorino,
)

_FAKE_BACKEND_CLASSES = (
    FakeKingston,
    FakeBoston,
    FakeAachen,
    FakeFez,
    FakeTorino,
    FakeNighthawk,
)


@lru_cache(maxsize=1)
def _fake_backends() -> tuple[BackendV2, ...]:
    """Instantiate curated offline snapshots once in stable tie order."""
    return tuple(backend_class() for backend_class in _FAKE_BACKEND_CLASSES)


def resolve_snapshot(name: str = "largest") -> BackendV2:
    """Return a configured fake IBM backend without account access.

    ``largest`` selects the candidate with the greatest programmable qubit
    count. Candidate order is stable, so a capacity tie selects FakeKingston.
    Other accepted names are the short family names, full Fake class names, and
    the backend's own ``fake_*`` name.

    Args:
        name: ``largest``, a supported short name, class name, or backend name.

    Returns:
        A cached, offline :class:`~qiskit.providers.BackendV2` snapshot.

    Raises:
        ValueError: If ``name`` is not a supported string.
    """
    if not isinstance(name, str):
        raise ValueError("snapshot name must be a supported string")
    normalized = name.strip().lower()
    backends = _fake_backends()
    if normalized == "largest":
        return max(backends, key=lambda backend: backend.num_qubits)

    for backend_class, backend in zip(_FAKE_BACKEND_CLASSES, backends, strict=True):
        class_name = backend_class.__name__.lower()
        family_name = class_name.removeprefix("fake")
        aliases = {
            family_name,
            class_name,
            backend.name.lower(),
        }
        if normalized in aliases:
            return backend
    raise ValueError(f"unknown IBM fake target snapshot: {name!r}")


def target_metadata(backend: BackendV2) -> dict[str, Any]:
    """Return compact, JSON-serializable metadata for a backend snapshot.

    The function reads only fields exposed by the supplied backend object. It
    performs no network, account, credential, or job operation. ``offline``
    identifies FakeBackend classes. ``access_unverified`` remains true because
    an offline snapshot cannot establish account-tier access to real hardware.

    Args:
        backend: A configured Qiskit backend, normally from
            :func:`resolve_snapshot`.

    Returns:
        A JSON-friendly mapping with the backend name, fake class, programmed
        qubit capacity, snapshot date, and access provenance flags.
    """
    properties = backend.properties()
    last_update = getattr(properties, "last_update_date", None)
    snapshot_date = _format_snapshot_date(last_update)
    class_name = type(backend).__name__
    return {
        "name": backend.name,
        "fake_class": class_name,
        "programming_capacity": backend.num_qubits,
        "snapshot_date": snapshot_date,
        "offline": class_name.lower().startswith("fake"),
        "access_unverified": True,
    }


def max_system_qubits(capacity: int, policy_bits: int) -> int:
    """Return the system-qubit budget for a supported resident policy.

    The one-bit switch policy uses ``2*N`` circuit qubits. The two-bit
    confidence policy uses ``3*N + 1``. This function applies those documented
    width formulas to a positive integer target capacity.

    Args:
        capacity: Positive programmable qubit capacity.
        policy_bits: Either one or two bits of policy memory per context.

    Returns:
        The largest integer system size that fits the selected width formula.

    Raises:
        TypeError: If either input is not an integer (or is a bool).
        ValueError: If capacity is not positive or policy_bits is not 1 or 2.
    """
    if isinstance(capacity, bool) or not isinstance(capacity, int):
        raise TypeError("capacity must be an integer")
    if isinstance(policy_bits, bool) or not isinstance(policy_bits, int):
        raise TypeError("policy_bits must be an integer")
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    if policy_bits == 1:
        return capacity // 2
    if policy_bits == 2:
        return (capacity - 1) // 3
    raise ValueError("policy_bits must be 1 or 2")


def _format_snapshot_date(value: Any) -> str | None:
    """Format a FakeBackend properties timestamp as an ISO 8601 string."""
    if isinstance(value, datetime):
        return value.isoformat()
    if value is None:
        return None
    return str(value)
