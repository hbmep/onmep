from dataclasses import dataclass, asdict
import hashlib
import numpy as np

HASH_BITS = 48
_QNAN = np.frombuffer(bytes.fromhex("000000000000f87f"), dtype="<f8")[0]


def payload_hash(values) -> int:
    """Hash of a payload (all values except the hash slot), in [0, 2**48).

    First 6 bytes (big-endian) of SHA-256 over the values as little-endian
    float64, with every NaN mapped to 0x7FF8000000000000 and -0.0 to +0.0.
    Must match onmep.payload_hash in MATLAB (ephyslab).
    """
    x = np.array(values, dtype="<f8").reshape(-1)
    x[np.isnan(x)] = _QNAN
    x[x == 0] = 0.0
    d = hashlib.sha256(x.tobytes()).digest()
    return int.from_bytes(d[:HASH_BITS // 8], "big")


def _as_int(v):
    """int(v) if v is a finite whole number, else None."""
    v = float(v)
    return int(v) if np.isfinite(v) and v == round(v) else None


def _as_finite(v):
    """float(v) if v is finite, else None."""
    v = float(v)
    return v if np.isfinite(v) else None


@dataclass(frozen=True)
class Packet:
    is_handshake: bool
    intensity_used: float
    intensity_max: np.ndarray
    response: np.ndarray

    feature_used: int = 0
    feature_scheduled: int = 0
    intensity_proposed: float | None = None
    feature_proposed: int = 0
    trial_valid: bool = True
    response_valid: np.ndarray | None = None
    brainsight: np.ndarray | None = None
    # POSIX time (s) of the trial's stim (MATLAB send_packet_id); -1 in
    # handshakes; None: no packet_id channel (or not a finite number).
    packet_id: float | None = None
    payload_hash: int | None = None
    # True: payload_hash matches payload_hash() of the rest of the packet; False: it does
    # not (or is not a valid hash); None: the stream has no payload_hash channel.
    # packet_id and payload_hash are independent: either can be sent without the other.
    payload_hash_ok: bool | None = None
    payload_hash_expected: int | None = None

    def state_dict(self):
        return asdict(self)

    @classmethod
    def from_state(cls, state: dict):
        return cls(**state)


@dataclass(frozen=True)
class PacketParser:
    types: list[str] | None = None
    labels: list[str] | None = None

    is_handshake: int | None = None
    intensity_used: int | None = None
    intensity_max: list[int] | None = None
    response: list[int] | None = None

    feature_used: int | None = None
    feature_scheduled: int | None = None
    intensity_proposed: int | None = None
    feature_proposed: int | None = None
    trial_valid: int | None = None
    response_valid: list[int] | None = None
    brainsight: list[int] | None = None
    packet_id: int | None = None
    payload_hash: int | None = None

    @classmethod
    def from_channels(cls, channels):
        types = [c["type"] for c in channels]
        labels = [c["label"] for c in channels]

        def typ(t):
            return [i for i, u in enumerate(types) if u == t]

        def one(t):
            idx = typ(t)
            if len(idx) != 1:
                raise ValueError(f"Expected one {t}, got {idx}")
            return idx[0]

        def opt(t):
            idx = typ(t)
            if len(idx) > 1:
                raise ValueError(f"Expected at most one {t}, got {idx}")
            return None if not idx else idx[0]

        def many(t):
            idx = typ(t)
            return None if not idx else idx

        return cls(
            types=types,
            labels=labels,
            is_handshake=one("is_handshake"),
            intensity_used=one("intensity_used"),
            intensity_max=typ("intensity_max"),
            response=typ("response"),
            feature_used=opt("feature_used"),
            feature_scheduled=opt("feature_scheduled"),
            intensity_proposed=opt("intensity_proposed"),
            feature_proposed=opt("feature_proposed"),
            trial_valid=opt("trial_valid"),
            response_valid=many("response_valid"),
            brainsight=many("brainsight"),
            packet_id=opt("packet_id"),
            payload_hash=opt("payload_hash"),
        )

    def parse(self, sample):
        x = np.asarray(sample).reshape(-1)

        if x.size != len(self.labels):
            raise ValueError(f"Expected {len(self.labels)} values, got {x.size}")

        def one(idx, cast=None, default=None):
            if idx is None:
                return default
            val = x[idx]
            return cast(val) if cast else val

        def many(idx, cast=None):
            if idx is None:
                return None
            val = x[idx]
            return val.astype(cast) if cast else val

        # Never raises on a bad hash: a malformed packet must not stop the agent.
        h, h_ok, h_expected = None, None, None
        if self.payload_hash is not None:
            h_expected = payload_hash(np.delete(x, self.payload_hash))
            h = _as_int(x[self.payload_hash])
            h_ok = h is not None and 0 <= h < 2 ** HASH_BITS and h == h_expected

        return Packet(
            is_handshake=bool(x[self.is_handshake]),
            intensity_used=float(x[self.intensity_used]),
            intensity_max=x[self.intensity_max].astype(float),
            response=x[self.response].astype(float),
            feature_used=one(self.feature_used, int, 0),
            feature_scheduled=one(self.feature_scheduled, int, 0),
            intensity_proposed=one(self.intensity_proposed, float),
            feature_proposed=one(self.feature_proposed, int, 0),
            trial_valid=one(self.trial_valid, bool, True),
            response_valid=many(self.response_valid, bool),
            brainsight=many(self.brainsight, float),
            packet_id=None if self.packet_id is None else _as_finite(x[self.packet_id]),
            payload_hash=h,
            payload_hash_ok=h_ok,
            payload_hash_expected=h_expected,
        )
