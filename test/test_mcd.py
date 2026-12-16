"""Public MCSData regressions using generated sample words, never laboratory data."""
import hashlib
import struct

import h5py
import numpy as np
import pytest

from tad import MCSData
from tad.io import mcd


def chunk(tag, payload):
    return struct.pack("<8sQ", tag, len(payload)) + payload


@pytest.fixture
def recording_pair(tmp_path, monkeypatch):
    # Synthetic descriptors of the validated size: trust only this fixture for the test.
    filtered = bytearray(67524)
    labels = [str(100 + i).encode() for i in range(60)]
    for i, label in enumerate(labels):
        struct.pack_into("<I16s", filtered, 812 + 1112 * i, i, label)
    fmt = bytearray(148)
    struct.pack_into("<d", fmt, 8, 1.0416666666666667e-7)
    descriptors = b"".join([chunk(b"LAYOUT  ", bytes(87584)), chunk(b"STRMHDR ", bytes(1908)),
                            chunk(b"STRMFMT ", bytes(32)), chunk(b"STRMHDR ", filtered), chunk(b"STRMFMT ", fmt)])
    monkeypatch.setattr(mcd, "_PROFILE_SHA256", hashlib.sha256(descriptors).hexdigest())
    header = chunk(b"LISThdr ", chunk(b"MCSHDR  ", bytes(2328)) + descriptors)
    prefix = b"MCSSTRM " + b"\xff" * 8 + header
    codes = (np.arange(4000 * 60, dtype=np.int32).reshape(-1, 60) % 65536) - 32768
    digital = np.zeros(4000, dtype=np.int32)
    digital[1980:2030] = 1
    blocks = []
    for i in range(2):
        times = struct.pack("<QQ", i * 100000000, (i + 1) * 100000000)
        frames = slice(i * 2000, (i + 1) * 2000)
        for tag, data in [(b"digi0001", digital), (b"filt0001", codes)]:
            words = (data[frames] + 32768).astype("<u2")
            blocks.append(chunk(tag, times + words.tobytes()))
    payload = b"".join(blocks)
    index = len(prefix) + 24 + len(payload)
    path = tmp_path / "example.MCD"
    path.write_bytes(prefix + chunk(b"IDX1POS ", struct.pack("<Q", index)) + payload + chunk(b"IDX1MCS ", b""))

    with h5py.File(path.with_suffix(".h5"), "w") as f:
        group = f.create_group("Data/Recording_0/AnalogStream")
        group.create_dataset("Stream_0/ChannelData", data=digital[None, :])
        electrodes = group.create_group("Stream_1")
        electrodes["ChannelData"] = codes.T
        electrodes["ChannelDataTimeStamps"] = [[0, 0, len(codes) - 1]]
        info = np.zeros(60, dtype=[("ChannelID", "i4"), ("Label", "S16"), ("Unit", "S8"), ("Tick", "i8"),
                                   ("Exponent", "i4"), ("ConversionFactor", "i8"), ("ADZero", "i4")])
        info["ChannelID"], info["Label"], info["Unit"] = np.arange(60), labels, b"V"
        info["Tick"], info["Exponent"], info["ConversionFactor"] = 50, -12, 104166
        electrodes["InfoChannel"] = info
    return path, codes, digital


def test_mcd_public_parity(recording_pair):
    path, codes, digital = recording_pair
    data = MCSData(str(path), load_digital=True)
    reference = MCSData(str(path.with_suffix(".h5")), load_digital=True)
    assert data.fsample == reference.fsample == 20000
    assert data.processing_history.dataset.to_dict()["stream_id"] == "filt0001"
    np.testing.assert_array_equal(data.ch_ids, reference.ch_ids)
    np.testing.assert_array_equal(data.electrode_labels, reference.electrode_labels)
    np.testing.assert_array_equal(data.recording.get_traces(), codes)
    np.testing.assert_array_equal(data.digital_recording, digital)
    for scaled in (False, True):
        kwargs = dict(tstart=.099, tstop=.101, channel_ids=["Ch121", "Ch103"], return_in_uV=scaled)
        np.testing.assert_array_equal(data.get_traces(**kwargs), reference.get_traces(**kwargs))
    for obj in [data, reference]:
        obj.get_triggers(method="digital_trigger")
    assert len(data.triggers.slots) == 1
    assert data._serialize_triggers() == reference._serialize_triggers()
    assert MCSData(str(path)).digital_recording is None


def test_mcd_rejects_unknown_configuration(recording_pair, monkeypatch):
    path, _, _ = recording_pair
    monkeypatch.setattr(mcd, "_PROFILE_SHA256", "unvalidated")
    with pytest.raises(mcd.UnsupportedMCDProfileError, match="configuration"):
        MCSData(str(path))


def test_mcd_rejects_truncated_file(recording_pair):
    path, _, _ = recording_pair
    with path.open("rb+") as f:
        f.truncate(80)
    with pytest.raises(ValueError, match="Truncated"):
        MCSData(str(path))
