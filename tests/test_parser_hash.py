import math

import numpy as np
import pytest

from onmep.lsl import PacketParser, payload_hash

# Same vector and value as test_hbmep_bridge.m (ephyslab, onmep.payload_hash):
# the two implementations must agree.
TEST_VECTOR = [1.0, 2.5, float("nan"), -0.0]
TEST_HASH = 181321402284305

PACKET_ID = 1797616801.235   # POSIX time (s) of a stim, ms resolution


def channels(with_packet_id=True, with_payload_hash=True):
    c = [
        ("is_handshake", "is_handshake"),
        ("intensity_used", "intensity_used"),
        ("intensity_max", "intensity_max"),
        ("APB", "response"),
        ("ECR", "response"),
        ("trial_valid", "trial_valid"),
    ]
    if with_packet_id:
        c += [("packet_id", "packet_id")]
    if with_payload_hash:
        c += [("payload_hash", "payload_hash")]
    return [{"label": lab, "unit": "float", "type": typ} for lab, typ in c]


def sample(packet_id=PACKET_ID, with_packet_id=True, with_payload_hash=True):
    x = [0.0, 42.0, 80.0, 0.123, float("nan"), 1.0]
    if with_packet_id:
        x += [float(packet_id)]
    if with_payload_hash:
        x += [float(payload_hash(x))]
    return x


def test_payload_hash_vector():
    assert payload_hash(TEST_VECTOR) == TEST_HASH
    # NaN sign / payload and the sign of zero do not matter
    assert payload_hash([1.0, 2.5, -float("nan"), 0.0]) == TEST_HASH
    assert 0 <= payload_hash([]) < 2 ** 48


def test_payload_hash_ok():
    parser = PacketParser.from_channels(channels())
    p = parser.parse(sample())
    assert p.payload_hash_ok is True
    assert p.payload_hash == p.payload_hash_expected
    assert p.packet_id == PACKET_ID
    # survives a float64 round trip through LSL-like lists
    assert parser.parse(np.asarray(sample(), dtype=np.float64).tolist()).payload_hash_ok is True


def test_payload_hash_differs_by_packet_id():
    # same values, stimulated 1 ms later (e.g. a repeated invalid trial)
    assert sample(PACKET_ID)[-1] != sample(PACKET_ID + 0.001)[-1]


def test_payload_hash_mismatch():
    parser = PacketParser.from_channels(channels())
    x = sample()
    x[3] += 1e-6
    p = parser.parse(x)
    assert p.payload_hash_ok is False
    assert p.payload_hash is not None and p.payload_hash != p.payload_hash_expected


def test_payload_hash_invalid_values_do_not_raise():
    parser = PacketParser.from_channels(channels())
    for bad in (float("nan"), math.inf, 12.5, -1.0, float(2 ** 48)):
        x = sample()
        x[-1] = bad
        p = parser.parse(x)
        assert p.payload_hash_ok is False
    x = sample()
    x[-2] = float("nan")   # packet_id not a number: still parsed, hash then mismatches
    p = parser.parse(x)
    assert p.packet_id is None
    assert p.payload_hash_ok is False


def test_handshake_packet_id():
    parser = PacketParser.from_channels(channels())
    x = [1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]   # MATLAB handshake: packet_id -1
    p = parser.parse(x + [float(payload_hash(x))])
    assert p.is_handshake
    assert p.packet_id == -1.0
    assert p.payload_hash_ok is True


@pytest.mark.parametrize("with_packet_id,with_payload_hash", [
    (False, False), (True, False), (False, True), (True, True),
])
def test_packet_id_and_payload_hash_independent(with_packet_id, with_payload_hash):
    parser = PacketParser.from_channels(channels(with_packet_id, with_payload_hash))
    p = parser.parse(sample(with_packet_id=with_packet_id, with_payload_hash=with_payload_hash))
    assert p.packet_id == (PACKET_ID if with_packet_id else None)
    if with_payload_hash:
        assert p.payload_hash_ok is True
        assert p.payload_hash == p.payload_hash_expected
    else:
        assert p.payload_hash_ok is None
        assert p.payload_hash is None
        assert p.payload_hash_expected is None
    assert p.response[0] == pytest.approx(0.123)
