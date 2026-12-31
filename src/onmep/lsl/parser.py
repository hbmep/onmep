from dataclasses import asdict, dataclass
import hashlib

import numpy as np


def payload_hash(values) -> int:
    """Compute the existing 48-bit hash over float64 values in wire order."""
    x = np.array(values, dtype="<f8").reshape(-1)
    x[np.isnan(x)] = np.frombuffer(bytes.fromhex("000000000000f87f"), dtype="<f8")[0]
    x[x == 0] = 0.0
    return int.from_bytes(hashlib.sha256(x.tobytes()).digest()[:6], "big")


def _as_int(value) -> int:
    if not np.isfinite(value) or value != np.trunc(value):
        raise ValueError(f"Expected an integer, got {value!r}")
    return int(value)


def _as_bool(value) -> bool:
    if value not in (0.0, 1.0):
        raise ValueError(f"Expected 0 or 1, got {value!r}")
    return bool(value)


@dataclass(frozen=True)
class Packet:
    is_handshake: bool
    intensity_used: float
    intensity_max: np.ndarray
    response: np.ndarray

    trial_valid: bool = True
    feature_used: int = 0
    feature_scheduled: int | None = None

    packet_id: int | None = None
    packet_hash: int | None = None
    extra: dict[str, object] | None = None

    def state_dict(self):
        return asdict(self)

    @classmethod
    def from_state(cls, state: dict):
        return cls(**state)


@dataclass(frozen=True)
class PacketParser:
    types: list[str]
    labels: list[str]

    is_handshake: int
    intensity_used: int
    intensity_max: list[int]
    response: list[int]

    trial_valid: int | None = None
    feature_used: int | None = None
    feature_scheduled: int | None = None

    packet_id: int | None = None
    packet_hash: int | None = None
    extra: tuple[tuple[int, str], ...] = ()

    @classmethod
    def from_channels(cls, channels):
        channels = list(channels)
        types = [ch["type"] for ch in channels]
        labels = [ch["label"] for ch in channels]

        def indices(channel_type):
            return [i for i, value in enumerate(types) if value == channel_type]

        def one(channel_type, *, required=False):
            idx = indices(channel_type)
            if len(idx) > 1 or (required and not idx):
                expected = "exactly one" if required else "at most one"
                raise ValueError(f"Expected {expected} {channel_type} channel, got {idx}")
            return idx[0] if idx else None

        extra = {}
        for i in indices("extra"):
            label = labels[i]
            if label in extra:
                raise ValueError(f"Duplicate extra channel label {label!r}")

            dtype = channels[i]["dtype"]
            if dtype not in ("float", "int", "bool"):
                raise ValueError(f"Unsupported dtype {dtype!r} for extra channel {label!r}")
            extra[label] = (i, dtype)

        return cls(
            types=types,
            labels=labels,
            is_handshake=one("is_handshake", required=True),
            intensity_used=one("intensity_used", required=True),
            intensity_max=indices("intensity_max"),
            response=indices("response"),
            trial_valid=one("trial_valid"),
            feature_used=one("feature_used"),
            feature_scheduled=one("feature_scheduled"),
            packet_id=one("packet_id"),
            packet_hash=one("packet_hash"),
            extra=tuple(extra.values()),
        )

    def parse(self, sample):
        x = np.asarray(sample, dtype=np.float64).reshape(-1)

        if x.size != len(self.labels):
            raise ValueError(f"Expected {len(self.labels)} values, got {x.size}")

        def read(idx, cast, default=None):
            return default if idx is None else cast(x[idx])

        received_hash = read(self.packet_hash, _as_int)
        if self.packet_hash is not None:
            expected_hash = payload_hash(np.delete(x, self.packet_hash))
            if received_hash != expected_hash:
                raise ValueError(
                    f"Packet hash mismatch: received {received_hash}, expected {expected_hash}"
                )

        scheduled = read(self.feature_scheduled, float)
        if scheduled is not None:
            scheduled = None if np.isnan(scheduled) else _as_int(scheduled)

        casts = {"float": float, "int": _as_int, "bool": _as_bool}
        extra = {
            self.labels[i]: casts[dtype](x[i])
            for i, dtype in self.extra
        }

        return Packet(
            is_handshake=_as_bool(x[self.is_handshake]),
            intensity_used=float(x[self.intensity_used]),
            intensity_max=x[self.intensity_max],
            response=x[self.response],
            trial_valid=read(self.trial_valid, _as_bool, True),
            feature_used=read(self.feature_used, _as_int, 0),
            feature_scheduled=scheduled,
            packet_id=read(self.packet_id, _as_int),
            packet_hash=received_hash,
            extra=extra or None,
        )
