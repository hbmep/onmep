from dataclasses import dataclass, asdict
import numpy as np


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
        )
