"""Bounded in-memory validation for candidate audio uploads."""

import math
import struct
import wave
import io


class AudioValidationError(ValueError):
    pass


_MIME_FORMATS = {
    "audio/webm": "webm",
    "audio/ogg": "ogg",
    "application/ogg": "ogg",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mp4": "mp4",
    "audio/x-m4a": "mp4",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
}


def _format_from_magic(data):
    if data.startswith(b"\x1aE\xdf\xa3"):
        return "webm"
    if data.startswith(b"OggS"):
        return "ogg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if len(data) >= 8 and data[4:8] == b"ftyp":
        return "mp4"
    if data.startswith(b"fLaC"):
        return "flac"
    if data.startswith(b"ID3") or (len(data) >= 2 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
        return "mp3"
    return None


def _ebml_vint(data, offset, is_size=False):
    if offset >= len(data) or data[offset] == 0:
        raise AudioValidationError("The recording is not a valid WebM audio file.")
    first = data[offset]
    mask = 0x80
    length = 1
    while length <= 8 and not first & mask:
        mask >>= 1
        length += 1
    if length > 8 or offset + length > len(data):
        raise AudioValidationError("The recording is not a valid WebM audio file.")
    value = first & (mask - 1) if is_size else first
    for byte in data[offset + 1:offset + length]:
        value = (value << 8) | byte
    if is_size and value == (1 << (7 * length)) - 1:
        return length, None
    return length, value


def _webm_duration(data):
    # Prefer the explicit Duration field, then estimate a conservative duration
    # from the last audio block for MediaRecorder files that omit Duration.
    offset = 0
    timecode_scale = 1_000_000
    explicit_duration = None
    latest_block_ticks = 0
    while offset < len(data) - 2:
        element_id_length, element_id = _ebml_vint(data, offset)
        size_length, size = _ebml_vint(data, offset + element_id_length, is_size=True)
        payload = offset + element_id_length + size_length
        if size is None:
            end = len(data)
        else:
            end = payload + size
            if end > len(data):
                raise AudioValidationError("The recording is truncated or malformed.")
        if element_id == 0x18538067:  # Segment
            pos = payload
            while pos < end:
                child_id_len, child_id = _ebml_vint(data, pos)
                child_size_len, child_size = _ebml_vint(data, pos + child_id_len, is_size=True)
                child_payload = pos + child_id_len + child_size_len
                if child_size is None:
                    child_end = data.find(b"\x1f\x43\xb6\x75", child_payload)
                    child_end = child_end if child_end >= 0 else end
                else:
                    child_end = child_payload + child_size
                if child_end > end:
                    raise AudioValidationError("The recording is truncated or malformed.")
                if child_id == 0x1549A966:  # Info
                    info_pos = child_payload
                    while info_pos < child_end:
                        info_id_len, info_id = _ebml_vint(data, info_pos)
                        info_size_len, info_size = _ebml_vint(data, info_pos + info_id_len, is_size=True)
                        info_payload = info_pos + info_id_len + info_size_len
                        info_end = info_payload + (info_size if info_size is not None else 0)
                        if info_end > child_end:
                            raise AudioValidationError("The recording is truncated or malformed.")
                        raw = data[info_payload:info_end]
                        if info_id == 0x2AD7B1 and len(raw) in (1, 2, 3, 4, 8):
                            timecode_scale = int.from_bytes(raw, "big")
                        elif info_id == 0x4489 and len(raw) in (4, 8):
                            explicit_duration = struct.unpack(">f" if len(raw) == 4 else ">d", raw)[0]
                        info_pos = info_end
                elif child_id == 0x1F43B675:  # Cluster
                    cluster_pos = child_payload
                    cluster_time = 0
                    blocks = []
                    while cluster_pos < child_end:
                        block_id_len, block_id = _ebml_vint(data, cluster_pos)
                        block_size_len, block_size = _ebml_vint(data, cluster_pos + block_id_len, is_size=True)
                        block_payload = cluster_pos + block_id_len + block_size_len
                        if block_size is None:
                            break
                        block_end = block_payload + block_size
                        if block_end > child_end:
                            raise AudioValidationError("The recording is truncated or malformed.")
                        raw = data[block_payload:block_end]
                        if block_id == 0xE7 and raw:
                            cluster_time = int.from_bytes(raw, "big")
                        elif block_id == 0xA3 and len(raw) >= 4:  # SimpleBlock
                            track_length, _track = _ebml_vint(raw, 0, is_size=True)
                            if track_length + 3 <= len(raw):
                                relative = int.from_bytes(raw[track_length:track_length + 2], "big", signed=True)
                                blocks.append(relative)
                        elif block_id == 0xA0:  # BlockGroup
                            group_pos = block_payload
                            relative = None
                            block_duration = 0
                            while group_pos < block_end:
                                group_id_len, group_id = _ebml_vint(data, group_pos)
                                group_size_len, group_size = _ebml_vint(data, group_pos + group_id_len, is_size=True)
                                group_payload = group_pos + group_id_len + group_size_len
                                group_end = group_payload + (group_size or 0)
                                if group_end > block_end or group_size is None:
                                    break
                                value = data[group_payload:group_end]
                                if group_id == 0xA1 and len(value) >= 4:
                                    track_length, _track = _ebml_vint(value, 0, is_size=True)
                                    if track_length + 3 <= len(value):
                                        relative = int.from_bytes(value[track_length:track_length + 2], "big", signed=True)
                                elif group_id == 0x9B and value:
                                    block_duration = int.from_bytes(value, "big")
                                group_pos = group_end
                            if relative is not None:
                                blocks.append(relative + block_duration)
                        cluster_pos = block_end
                    if blocks:
                        latest_block_ticks = max(latest_block_ticks, max(0, cluster_time + max(blocks) + 20))
                pos = child_end
                if child_size is None and child_end == end:
                    break
        if size is None or end <= offset:
            break
        offset = end
    if explicit_duration is not None and math.isfinite(explicit_duration) and explicit_duration > 0:
        return explicit_duration * timecode_scale / 1_000_000_000
    if latest_block_ticks > 0:
        return latest_block_ticks * timecode_scale / 1_000_000_000
    raise AudioValidationError("The recording duration could not be verified. Try another recording format.")


def _duration_seconds(data, media_format):
    try:
        if media_format == "wav":
            with wave.open(io.BytesIO(data), "rb") as audio:
                return audio.getnframes() / audio.getframerate()
        if media_format == "webm":
            return _webm_duration(data)
        if media_format == "mp4":
            def atoms(start, end):
                pos = start
                while pos + 8 <= end:
                    size = int.from_bytes(data[pos:pos + 4], "big")
                    atom_type = data[pos + 4:pos + 8]
                    header = 8
                    if size == 1:
                        if pos + 16 > end:
                            break
                        size = int.from_bytes(data[pos + 8:pos + 16], "big")
                        header = 16
                    elif size == 0:
                        size = end - pos
                    if size < header or pos + size > end:
                        break
                    yield atom_type, pos + header, pos + size
                    pos += size

            for atom_type, atom_start, atom_end in atoms(0, len(data)):
                if atom_type != b"moov":
                    continue
                for child_type, child_start, child_end in atoms(atom_start, atom_end):
                    if child_type != b"mvhd" or child_end - child_start < 20:
                        continue
                    version = data[child_start]
                    if version == 1 and child_end - child_start >= 32:
                        timescale = int.from_bytes(data[child_start + 20:child_start + 24], "big")
                        duration = int.from_bytes(data[child_start + 24:child_start + 32], "big")
                    elif version == 0:
                        timescale = int.from_bytes(data[child_start + 12:child_start + 16], "big")
                        duration = int.from_bytes(data[child_start + 16:child_start + 20], "big")
                    else:
                        continue
                    if timescale and duration:
                        return duration / timescale
        if media_format == "ogg":
            rate = 48_000 if b"OpusHead" in data[:256] else None
            if rate is None and len(data) > 40 and data[28:32] == b"\x01vor":
                rate = int.from_bytes(data[40:44], "little")
            if not rate:
                raise AudioValidationError("The Ogg recording codec is unsupported.")
            pos = 0
            last_granule = 0
            while True:
                page = data.find(b"OggS", pos)
                if page < 0 or page + 27 > len(data):
                    break
                segments = data[page + 26]
                table_end = page + 27 + segments
                if table_end > len(data):
                    raise AudioValidationError("The recording is truncated or malformed.")
                body_length = sum(data[page + 27:table_end])
                if page + 6 + 8 <= len(data):
                    granule = int.from_bytes(data[page + 6:page + 14], "little")
                    if granule != (1 << 64) - 1:
                        last_granule = max(last_granule, granule)
                pos = table_end + body_length
            if last_granule:
                return last_granule / rate
        if media_format == "mp3":
            pos = 0
            if data.startswith(b"ID3") and len(data) >= 10:
                tag_size = sum((data[i] & 0x7F) << (7 * (3 - (i - 6))) for i in range(6, 10))
                pos = min(len(data), 10 + tag_size)
            rates_mpeg1 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
            rates_mpeg2 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]
            for index in range(pos, min(len(data) - 4, pos + 8192)):
                header = int.from_bytes(data[index:index + 4], "big")
                if header >> 21 != 0x7FF:
                    continue
                version = (header >> 19) & 3
                layer = (header >> 17) & 3
                bitrate_index = (header >> 12) & 15
                sample_index = (header >> 10) & 3
                if version == 1 or layer != 1 or bitrate_index in (0, 15) or sample_index == 3:
                    continue
                sample_rates = [44100, 48000, 32000]
                rate = sample_rates[sample_index] // (2 if version == 2 else 4 if version == 0 else 1)
                frame_count = 0
                cursor = index
                while cursor + 4 <= len(data):
                    frame = int.from_bytes(data[cursor:cursor + 4], "big")
                    if frame >> 21 != 0x7FF:
                        break
                    idx = (frame >> 12) & 15
                    sr_idx = (frame >> 10) & 3
                    if idx in (0, 15) or sr_idx == 3:
                        break
                    frame_version = (frame >> 19) & 3
                    frame_rates = rates_mpeg1 if frame_version == 3 else rates_mpeg2
                    br = frame_rates[idx]
                    sr = sample_rates[sr_idx] // (2 if frame_version == 2 else 4 if frame_version == 0 else 1)
                    length = (144000 if frame_version == 3 else 72000) * br // sr
                    if length <= 0 or cursor + length > len(data):
                        break
                    frame_count += 1
                    cursor += length
                if frame_count:
                    samples_per_frame = 1152 if version == 3 else 576
                    return frame_count * samples_per_frame / rate
        if media_format == "flac" and len(data) > 42:
            offset = 4
            while offset + 4 <= len(data):
                header = int.from_bytes(data[offset:offset + 4], "big")
                last = (header >> 31) & 1
                block_type = (header >> 24) & 0x7F
                block_size = header & 0xFFFFFF
                offset += 4
                if block_type == 0 and block_size == 34 and offset + 34 <= len(data):
                    packed = int.from_bytes(data[offset + 10:offset + 18], "big")
                    rate = (packed >> 44) & 0xFFFFF
                    total_samples = packed & ((1 << 36) - 1)
                    return total_samples / rate if rate and total_samples else None
                offset += block_size
                if last:
                    break
    except (wave.Error, EOFError, ZeroDivisionError, struct.error, IndexError):
        raise AudioValidationError("The recording is not a valid audio file.")
    raise AudioValidationError("The recording duration could not be verified. Try another recording format.")


def validate_audio(data, mimetype, max_bytes, max_seconds):
    if not data:
        raise AudioValidationError("The recording is empty. Record your response again.")
    if len(data) > max_bytes:
        raise AudioValidationError(f"The recording exceeds the {max_bytes // (1024 * 1024)} MB limit.")
    declared = _MIME_FORMATS.get((mimetype or "").split(";", 1)[0].strip().lower())
    actual = _format_from_magic(data)
    if not declared or not actual or declared != actual:
        raise AudioValidationError("Unsupported or mismatched audio format. Use WebM, Ogg, WAV, MP3, M4A, or FLAC.")
    duration = _duration_seconds(data, actual)
    if not math.isfinite(duration) or duration <= 0:
        raise AudioValidationError("The recording has no usable audio.")
    if duration > max_seconds:
        raise AudioValidationError(f"The recording must be no longer than {max_seconds} seconds.")
    return actual, duration
