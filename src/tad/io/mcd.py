"""Read the validated continuous MC_Card digi0001/filt0001 MC_Rack profile."""

import hashlib
from pathlib import Path
import struct

import numpy as np
from spikeinterface.core import BaseRecording, BaseRecordingSegment


class UnsupportedMCDProfileError(ValueError):
    """The file does not use a supported MC_Rack recording configuration."""


# Descriptors determine interleaving, ADC encoding, layout and calibration.
# Exclude the per-acquisition MCSHDR (contains the filename and date).
_PROFILE_SHA256 = "be881217a9563e77d93abc21153c6a082a40e4fbcd6db15d5e3559d5c7adef03"
_CHUNK = struct.Struct("<8sQ")
_BLOCK_FRAMES = 2000
_BLOCK_NS = 100_000_000
_ELECTRODES = 60
_CHANNEL_RECORD_BYTES = 1112


def _stream_fields(name, channels):
    return [
        (name + "_tag", "S8"),
        (name + "_size", "<u8"),
        (name + "_times", "<u8", (2,)),
        (name, "<u2", (_BLOCK_FRAMES, channels)),
    ]


_PAIR = np.dtype(_stream_fields("digital", 1) + _stream_fields("electrodes", _ELECTRODES))


def _read_exact(handle, size):
    data = handle.read(size)
    if len(data) != size:
        raise ValueError("Truncated MC_Rack file")
    return data


def _open_mcd(path):
    with path.open("rb") as handle:
        if _read_exact(handle, 16) != b"MCSSTRM " + b"\xff" * 8:
            raise UnsupportedMCDProfileError("Expected an MC_Rack MCSSTRM recording")
        if _CHUNK.unpack(_read_exact(handle, 16)) != (b"LISThdr ", 159620):
            raise UnsupportedMCDProfileError("Unsupported MC_Rack header; expected continuous digi0001/filt0001")
        header = _read_exact(handle, 159620)
        if header[:16] != _CHUNK.pack(b"MCSHDR  ", 2328):
            raise UnsupportedMCDProfileError("Unsupported MC_Rack acquisition descriptor")
        descriptors = header[16 + 2328:]
        if hashlib.sha256(descriptors).hexdigest() != _PROFILE_SHA256:
            streams = [tag.decode() for tag in (b"digi0001", b"filt0001", b"elec0001") if tag in descriptors]
            raise UnsupportedMCDProfileError(f"Unvalidated MC_Rack configuration (recognized stream tags: {streams})")

        if _read_exact(handle, 16) != _CHUNK.pack(b"IDX1POS ", 8):
            raise ValueError("Missing MC_Rack index pointer")
        index, = struct.unpack("<Q", _read_exact(handle, 8))
        data_offset = handle.tell()
        nblocks, tail = divmod(index - data_offset, _PAIR.itemsize)
        if nblocks < 1 or tail or index + 16 > path.stat().st_size:
            raise ValueError("Invalid MC_Rack sample block extent")
        handle.seek(index)
        index_tag, index_size = _CHUNK.unpack(_read_exact(handle, 16))
        if index_tag != b"IDX1MCS " or index_size > path.stat().st_size - handle.tell():
            raise ValueError("Invalid MC_Rack terminal index")

    # The validated layout ends with the filtered stream's description and format.
    chunks = {}
    offset = 0
    while offset < len(descriptors):
        tag, size = _CHUNK.unpack_from(descriptors, offset)
        offset += _CHUNK.size
        chunks[tag] = descriptors[offset:offset + size]
        offset += size
    filtered = chunks[b"STRMHDR "]
    channel_ids, labels = [], []
    for row in range(_ELECTRODES):
        pos = 812 + row * _CHANNEL_RECORD_BYTES
        channel_id, label = struct.unpack_from("<I16s", filtered, pos)
        channel_ids.append(channel_id)
        labels.append(label.split(b"\0", 1)[0].decode("ascii"))
    volts_per_code, = struct.unpack_from("<d", chunks[b"STRMFMT "], 8)
    pairs = np.memmap(path, dtype=_PAIR, mode="r", offset=data_offset, shape=(nblocks,))
    for key, tag, channels in (("digital", b"digi0001", 1), ("electrodes", b"filt0001", _ELECTRODES)):
        size = 16 + 2 * channels * _BLOCK_FRAMES
        if not np.all(pairs[key + "_tag"] == tag) or not np.all(pairs[key + "_size"] == size):
            raise ValueError(f"Unexpected MC_Rack {key} block layout")

    times = pairs["electrodes_times"]
    if (not np.array_equal(times, pairs["digital_times"])
            or np.any(times[:, 1] <= times[:, 0])
            or not np.all(times[:, 1] - times[:, 0] == _BLOCK_NS)
            or not np.array_equal(times[:-1, 1], times[1:, 0])):
        raise UnsupportedMCDProfileError("Expected continuous synchronized 100 ms MC_Rack blocks")
    return pairs, channel_ids, labels, volts_per_code


class MCDRecordingExtractor(BaseRecording):
    """Expose the 60 filtered electrodes at 20 kHz as a lazy SpikeInterface recording."""

    def __init__(self, file_path):
        path = Path(file_path).resolve()
        pairs, ids, labels, volts_per_code = _open_mcd(path)
        fs = _BLOCK_FRAMES * 1e9 / _BLOCK_NS
        super().__init__(sampling_frequency=fs, channel_ids=ids, dtype=np.dtype("int32"))
        self.add_recording_segment(_MCDElectrodeSegment(pairs["electrodes"], fs))
        self._digital_blocks = pairs["digital"]
        self.annotate(mcd_stream_id="filt0001", is_filtered=True)
        self.set_property("electrode_labels", labels)
        # Match DataManager's integer pV/code representation before conversion to µV.
        self.set_channel_gains(int(volts_per_code * 1e12) * 1e-6)
        self.set_channel_offsets(0.0)
        self._kwargs = {"file_path": str(path)}

    def read_digital(self):
        """Return the centered digital words, in the same encoding as MCS HDF5."""
        digital = self._digital_blocks.astype(np.int32).reshape(-1)
        digital -= 32768
        return digital


class _MCDElectrodeSegment(BaseRecordingSegment):
    def __init__(self, blocks, fs):
        super().__init__(sampling_frequency=fs)
        self.blocks = blocks

    def get_num_samples(self):
        return len(self.blocks) * _BLOCK_FRAMES

    def get_traces(self, start_frame, end_frame, channel_indices):
        channels = slice(None) if channel_indices is None else channel_indices
        n_channels = np.arange(_ELECTRODES)[channels].size
        result = np.empty((end_frame - start_frame, n_channels), dtype=np.int32)
        pos = start_frame
        while pos < end_frame:
            block, offset = divmod(pos, _BLOCK_FRAMES)
            count = min(_BLOCK_FRAMES - offset, end_frame - pos)
            frames = self.blocks[block, offset:offset + count]
            result[pos - start_frame:pos - start_frame + count] = frames[:, channels]
            pos += count
        result -= 32768
        return result
