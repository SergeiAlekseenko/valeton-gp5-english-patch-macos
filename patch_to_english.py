#!/usr/bin/env python3
"""macOS port of the Valeton PatchToEnglish scripts."""

import argparse
import json
import struct
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    version: bytes
    version_offset: int
    region: tuple[int, int]
    output_suffix: str


PROFILES = {
    "gp-5": Profile(b"V106", 0x90, (0x162348, 0x1624AC), "v5"),
    "gp-5-v1_0_6": Profile(b"V106", 0x90, (0x162180, 0x1625D0), "v1_0_6"),
    "gp-50": Profile(b"V105", 0x90, (0x165840, 0x166000), "v5"),
    "gp-100": Profile(b"V200", 0x6C, (0x27A000, 0x27D000), "v2"),
}
TRANSLATIONS = Path(__file__).resolve().with_name("translations.json")
HTFW_FILE_CRC_OFFSET = 0x04
HTFW_FILE_CRC_START = 0x06


def crc16_modbus(data: memoryview) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            low_bit = crc & 1
            crc >>= 1
            if low_bit:
                crc ^= 0xA001
    return crc


def gp5_app_section(data: bytearray) -> tuple[int, int, int]:
    """Validate the GP-5 HTFW container and locate its app CRC and payload."""
    header_size = 0x38
    entry_size = 0x10
    if len(data) < header_size or data[:4] != b"HTFW":
        raise ValueError("expected a GP-5 HTFW firmware file")
    if data[0x0C:0x1C].split(b"\0", 1)[0] != b"GP-5" or data[0x21]:
        raise ValueError("expected an uncompressed GP-5 firmware file")

    section_count = data[0x22]
    payload_start = header_size + section_count * entry_size
    file_size = struct.unpack_from("<I", data, 0x08)[0]
    payload_size = struct.unpack_from("<I", data, 0x24)[0]
    if file_size != len(data) or payload_start + payload_size != file_size:
        raise ValueError("GP-5 firmware header has inconsistent lengths")

    app_section = None
    cursor = payload_start
    payload = memoryview(data)
    for entry in range(header_size, payload_start, entry_size):
        section_type, flash_address, offset, length = struct.unpack_from(
            "<BIII", data, entry + 3
        )
        start = payload_start + offset
        end = start + length
        if start != cursor or end > file_size or not length:
            raise ValueError(f"invalid GP-5 section bounds for type {section_type:#04x}")

        # HTFW stores the CRC-16/MODBUS with the high byte first.
        stored_crc = struct.unpack_from(">H", data, entry)[0]
        if stored_crc != crc16_modbus(payload[start:end]):
            raise ValueError(f"GP-5 section {section_type:#04x} has an invalid CRC")
        if section_type == 0x62:
            if app_section is not None or flash_address != 0:
                raise ValueError("invalid GP-5 app section")
            app_section = (entry, start, end)
        cursor = end

    if app_section is None or cursor != file_size:
        raise ValueError("incomplete GP-5 firmware section table")

    # Valeton Suite also checks the header CRC against all bytes after that field.
    stored_file_crc = struct.unpack_from(">H", data, HTFW_FILE_CRC_OFFSET)[0]
    if stored_file_crc != crc16_modbus(payload[HTFW_FILE_CRC_START:]):
        raise ValueError("GP-5 firmware has an invalid whole-file CRC")
    return app_section


def parse_address(value: str) -> int:
    try:
        return int(value, 16 if value.lower().startswith("0x") else 10)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid address {value!r} (use decimal or 0x-prefixed hexadecimal)"
        ) from None


def scan_strings(data: bytearray, start: int, end: int) -> list[tuple[int, int]]:
    strings = []
    offset = start
    while offset < end - 1:
        if 0x20 <= data[offset] < 0xFF:
            terminator = data.find(b"\0", offset, end)
            if terminator == -1:
                terminator = end
            strings.append((offset, terminator))
            offset = terminator
        offset += 1
    return strings


def patch_strings(
    data: bytearray,
    start: int,
    end: int,
    translations: dict[str, str],
    report_untranslated: bool,
) -> int:
    strings = scan_strings(data, start, end)
    next_starts = [offset for offset, _ in strings[1:]] + [end]
    patched = 0
    untranslated = Counter()
    first_offsets = {}

    for (offset, terminator), next_start in zip(strings, next_starts):
        source = data[offset:terminator]
        if not any(byte >= 0xE4 for byte in source):
            continue
        original = source.decode("utf-8", errors="replace")
        translation = translations.get(original.lower())
        if translation is None:
            if report_untranslated:
                untranslated[original] += 1
                first_offsets.setdefault(original, offset)
            continue

        replacement = translation.encode("ascii") + b"\0"
        available = next_start - offset
        if len(replacement) > available:
            print(
                f"Skipped at {offset:#x}: {translation!r} needs "
                f"{len(replacement)} bytes, but only {available} are available.",
                file=sys.stderr,
            )
            continue

        # Match the PowerShell patcher's padding up to the next string.
        data[offset:next_start] = replacement.ljust(available, b"\0")
        patched += 1

    if untranslated:
        print(f"Untranslated strings ({len(untranslated)} unique):")
        for original, count in untranslated.items():
            print(f"  {first_offsets[original]:#x} (x{count}): {original[:40]!r}")
    return patched


def write_firmware(destination: Path, data: bytearray) -> None:
    output = destination.open("xb")
    try:
        with output:
            output.write(data)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Patch supported Valeton firmware strings to English.",
        epilog=(
            "The default profile is gp-5 (firmware V1.0.6, original v6 script). "
            "The output is saved next to the input unless --output is supplied. "
            "See README.md for firmware downloads and installation instructions."
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--man", action="help", help="show usage and exit")
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default="gp-5",
        help="patch profile (default: gp-5)",
    )
    parser.add_argument(
        "-i", "--input", "-input", required=True, type=Path, help="original .bin file"
    )
    parser.add_argument("-o", "--output", "-output", type=Path, help="new .bin file")
    parser.add_argument(
        "-r",
        "--region",
        nargs=2,
        type=parse_address,
        metavar=("START", "END"),
        help="override the byte range (end is exclusive)",
    )
    parser.add_argument(
        "--force-patch", action="store_true", help="skip the firmware version check"
    )
    args = parser.parse_args()
    profile = PROFILES[args.profile]
    destination = args.output or args.input.with_name(
        f"{args.input.stem}-PatchedToEnglish-{profile.output_suffix}.bin"
    )

    try:
        data = bytearray(args.input.read_bytes())
        version_end = profile.version_offset + len(profile.version)
        if len(data) < version_end:
            raise ValueError(f"input is too short to contain the {args.profile} version marker")
        version = bytes(data[profile.version_offset:version_end])
        if args.force_patch:
            print(f"Version check skipped (found {version!r}).", file=sys.stderr)
        elif version.upper() != profile.version:
            raise ValueError(f"{args.profile} expects {profile.version!r}, found {version!r}")

        start, end = args.region or profile.region
        if not 0 <= start < end <= len(data):
            raise ValueError(
                f"expected 0 <= start < end <= {len(data):#x}, got {start:#x}–{end:#x}"
            )

        app_section = None
        if args.profile in ("gp-5", "gp-5-v1_0_6"):
            app_section = gp5_app_section(data)
            _, app_start, app_end = app_section
            if not app_start <= start < end <= app_end:
                raise ValueError(
                    f"GP-5 patch region must be within the app section "
                    f"({app_start:#x}–{app_end:#x})"
                )

        table = json.loads(TRANSLATIONS.read_text(encoding="utf-8"))[args.profile]
        translations = {original.lower(): english for original, english in table.items()}
        patched = patch_strings(data, start, end, translations, args.profile == "gp-100")
        if not patched:
            raise ValueError(f"no strings patched in {start:#x}–{end:#x} with profile {args.profile}")

        if app_section is not None:
            crc_offset, app_start, app_end = app_section
            payload = memoryview(data)
            app_crc = crc16_modbus(payload[app_start:app_end])
            struct.pack_into(">H", data, crc_offset, app_crc)
            file_crc = crc16_modbus(payload[HTFW_FILE_CRC_START:])
            struct.pack_into(">H", data, HTFW_FILE_CRC_OFFSET, file_crc)

        write_firmware(destination, data)
    except FileExistsError:
        print(
            f"Error: output already exists: {destination}. Choose a new --output path.",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"{args.profile}: patched {patched} strings. Saved to {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
