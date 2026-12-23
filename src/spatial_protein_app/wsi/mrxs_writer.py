"""Stream MIRAX bundles from SlideReader. Layout: https://openslide.org/formats/mirax/."""

from __future__ import annotations

import math
import os
import struct
import tempfile
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Event
from typing import Any, Literal
from uuid import uuid4

import imagecodecs
import numpy as np
from PIL import Image

from .mrxs_reader import MAX_RECORDS, legacy_color_adjust
from .readers import TILE, Pixels, SlideCoordinateSystem, SlideReader
from .tiles import color_for

VOLUME = 256 * 1024**2
Progress = Callable[[int, str], None]
Adjustment = tuple[int, int, float]


def colors(reader: SlideReader) -> list[str]:
    palette = getattr(reader, "channel_colors", None)
    return [(palette[i] if palette else None) or color_for(name, i) for i, name in enumerate(reader.info.channels)]


@lru_cache(maxsize=16)
def _lut(white: int) -> Pixels:
    values = np.minimum(np.arange(65536, dtype=np.uint16), white).astype(np.float32)
    table: Pixels = np.rint(values * (255 / white)).astype(np.uint8)
    table.flags.writeable = False
    return table


def eight(block: Pixels, white: int) -> Pixels:
    if block.dtype == np.uint8:
        return block
    return np.asarray(_lut(white)[block])


def _percentile_tables(reader: SlideReader, cancel: Event) -> list[Pixels]:
    """Sample at most nine 256² L0 windows, avoiding coarse-level averaging bias."""
    w, h = reader.info.sizes[0]
    channels = len(reader.info.channels)
    samples = []
    for y in sorted({0, max(0, (h - TILE) // 2), max(0, h - TILE)}):
        for x in sorted({0, max(0, (w - TILE) // 2), max(0, w - TILE)}):
            if cancel.is_set():
                raise InterruptedError("转换已取消。")
            samples.append(reader.read_region(0, x, y, min(w, TILE), min(h, TILE)).reshape(-1, channels))
    limits = np.percentile(np.concatenate(samples), 99.8, axis=0)
    return [_lut(min(reader.info.white, max(255, math.ceil(v)))) for v in limits]


def encode_legacy_color_adjust(black: int, white: int, gamma: float = 1.0) -> tuple[int, int, float]:
    """Invert the discrete legacy controls, choosing the nearest representable interval."""
    if not 0 <= black < white <= 255 or not 0.05 <= gamma <= 2:
        raise ValueError("无效的 MRXS 显示范围或 gamma。")
    stored = max(0.001, round(2 - gamma, 2))
    best = (256, 512, 256, 0, 0)
    # Integer brightness translates both rounded endpoints. Include edge fits
    # since clipping can make an interval narrower than the highest gain.
    for contrast in range(101):
        gain = 1 + contrast / 32.125
        left = math.floor(128 - 127.5 / gain) - black
        right = math.floor(128 + (128.5 - round(2 - stored, 2)) / gain) - white
        for shift in (left, right, (left + right) // 2):
            decoded = legacy_color_adjust(str(shift), str(contrast), str(stored))
            if decoded is None:
                continue
            a, b = abs(decoded[0] - black), abs(decoded[2] - white)
            best = min(best, (max(a, b), a + b, abs(shift), contrast, shift))
    return best[4], best[3], stored


def _display(reader: SlideReader, channel: int, hist: Pixels, enabled: bool) -> Adjustment:
    if not enabled:
        return 0, 0, 1
    saved = getattr(reader, "channel_adjustments", ()) or ()
    gammas = getattr(reader, "channel_gammas", ()) or ()
    stored = gammas[channel] if channel < len(gammas) else None
    entry = saved[channel] if channel < len(saved) else None
    if entry is not None:
        try:
            low, gamma, high = entry
            return encode_legacy_color_adjust(int(low), int(high), float(gamma))
        except (TypeError, ValueError, OverflowError):
            pass
    # Raw channel_gammas use the INI convention (2 - visible gamma).
    gamma = 2 - stored if isinstance(stored, (int, float)) and 0 < stored <= 1.95 else 1.0
    counts = hist[1:].cumsum()
    total = int(counts[-1])
    if total < 256:
        return 0, 0, round(2 - gamma, 3)
    low, high = (int(counts.searchsorted(math.ceil(total * p))) + 1 for p in (0.02, 0.995))
    # The highest legacy gain spans about 62 codes. CaseViewer applies the
    # *unclipped* transfer at zero even when its black-point control reads 0.
    # Keep two codes of headroom and never lift zero in the auto-generated LUT.
    high = max(64, high)
    low = min(low, high // 4, high - 62)
    shift, contrast, encoded_gamma = encode_legacy_color_adjust(low, high, gamma)
    max_shift = math.floor(127.5 - 127.5 / (1 + contrast / 32.125))
    return min(shift, max_shift), contrast, encoded_gamma


def _preview(raw: Pixels, reader: SlideReader, settings: list[Adjustment]) -> Pixels:
    """Soft screen blend, using the very same quantized endpoints as the viewer."""
    result = np.ones((*raw.shape[:2], 3), np.float32)
    for i, (color, (shift, contrast, stored)) in enumerate(zip(colors(reader), settings, strict=True)):
        low, gamma, high = legacy_color_adjust(str(shift), str(contrast), str(stored)) or (0, 1.0, 255)
        values = np.clip((np.arange(256, dtype=np.float32) - low) / (high - low), 0, 1) ** (1 / gamma)
        rgb = np.array(list(bytes.fromhex(color.lstrip("#"))), dtype=np.float32) / 255
        result *= (1 - values[:, None] * rgb)[raw[..., i]]
    return np.asarray(np.rint((1 - result) * 255), dtype=np.uint8)


def _objective(reader: SlideReader, co: SlideCoordinateSystem) -> float:
    if reader.info.objective is not None:
        return reader.info.objective
    if not co.calibrated:
        return 20
    return 40 if co.x_um <= 0.30 else 20 if co.x_um <= 0.60 else 10 if co.x_um <= 1.20 else 5


def rgb8(raw: Pixels, white: int) -> Pixels:
    rgb = eight(raw[:, :, :3], white)
    if raw.shape[2] == 4:
        a = eight(raw[:, :, 3], white).astype(np.uint16)[:, :, None]
        return (255 - ((255 - rgb) * a + 127) // 255).astype(np.uint8)
    return rgb


class Volumes:
    def __init__(self, root: Path, uid: str, *, reserve_black: bool = False, tile_size: int = TILE):
        self.root, self.uid = root, uid
        self.reserve_black = reserve_black
        self.tile_size = tile_size
        self.names: list[str] = []
        self.stream: Any = None

    def put(self, data: bytes | bytearray, *, first: bool = False) -> tuple[int, int, int]:
        # A sparse group may first occur after a volume rollover. Leave room
        # in Data0000 for one compressed black tile without writing it eagerly.
        if first:
            self.reserve_black = False
        if first and len(self.names) > 1:
            with (self.root / self.names[0]).open("ab") as stream:
                offset = stream.seek(0, os.SEEK_END)
                stream.write(data)
            return offset, len(data), 0
        reserve = 8192 if self.tile_size > TILE else 4096
        limit = VOLUME - reserve if len(self.names) == 1 and self.reserve_black else VOLUME
        if not self.names or (not first and self.stream.tell() + len(data) > limit):
            self.close()
            n = len(self.names)
            if n > 999:
                raise ValueError("MRXS 数据卷数超限。")
            name = f"Data{n:04}.dat"
            self.names.append(name)
            self.stream = (self.root / name).open("xb")
            # Seven ASCII digits for the volume number, then ASCII zero padding.
            # A shorter field looks identical for Data0000 but breaks later volumes.
            self.stream.write(("01.02" + self.uid + f"{n:07}").encode().ljust(296, b"0"))
        offset = self.stream.tell()
        self.stream.write(data)
        return offset, len(data), len(self.names) - 1

    def close(self) -> None:
        if self.stream:
            self.stream.close()
            self.stream = None


def index_file(path: Path, uid: str, slot_count: int, slots: dict[int, bytearray], extras: list[tuple[int, int, int]]) -> None:
    marker = ("01.02" + uid).encode()
    first = len(marker) + 8
    buf = bytearray(marker + bytes(8 + 4 * slot_count))

    def page(slot: int, items: bytes | bytearray, stride: int) -> None:
        struct.pack_into("<I", buf, slot, len(buf))
        buf.extend(struct.pack("<II", 0, len(buf) + 8 if items else 0))
        for start in range(0, len(items), 128 * stride):
            part = items[start : start + 128 * stride]
            nxt = len(buf) + 8 + len(part) if start + len(part) < len(items) else 0
            buf.extend(struct.pack("<II", len(part) // stride, nxt))
            buf.extend(part)

    for i in sorted(slots):
        page(first + 4 * i, slots[i], 16)
    stop = len(buf)
    buf.extend(bytes(len(extras) * 4))
    for i, loc in enumerate(extras):
        page(stop + i * 4, struct.pack("<5I", 0, 0, *loc), 20)
    struct.pack_into("<II", buf, len(marker), first, stop)
    path.write_bytes(buf)


def _associated(reader: SlideReader, v: Volumes, extras: list[tuple[int, int, int]], images: dict[str, tuple[int, int]]) -> None:
    try:
        source = getattr(reader, "associated_images", None)
        if source is None:
            source = getattr(getattr(reader, "_slide", None), "associated_images", None)
        if source is None:
            return
        source = source() if callable(source) else source
    except Exception:
        return
    for key, label in (("macro", "Macro"), ("label", "Barcode")):
        try:
            image = source[key]
            if image.width * image.height > 8_000_000:
                continue
            data = imagecodecs.jpeg8_encode(np.asarray(image.convert("RGB")), level=90, optimize=True)
        except Exception:
            continue
        extras.append(v.put(data))
        images[label] = image.size


def metadata(
    reader: SlideReader, v: Volumes, gx: int, gy: int, levels: int, fmt: str, q: int, co: SlideCoordinateSystem,
    images: dict[str, tuple[int, int]], settings: list[Adjustment],
) -> None:
    info = reader.info
    fl = not info.composite
    general = dict(
        SLIDE_VERSION="01.03",
        CURRENT_SLIDE_VERSION="2.3" if fl else "2.5",
        SLIDE_CREATIONDATETIME=datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        SLIDE_ID=v.uid,
        SLIDE_NAME=v.root.name,
        SLIDE_CREATION_FINISHED="True",
        SLIDE_CONTENT="DIGITAL_SLIDE",
        PROJECT_NAME="SPCA",
        IMAGENUMBER_X=gx,
        IMAGENUMBER_Y=gy,
        CameraImageDivisionsPerSide=1,
        OBJECTIVE_MAGNIFICATION=f"{_objective(reader, co):g}",
        COMPRESSED=True,
        COMPRESSION=fmt,
        COMPRESSION_FACTOR=q,
        CONFOCAL="NO",
        DISK_POSITION=0,
        SLIDE_IS_DOUBLE_WIDE=False,
        VIMSLIDE_CAMERA_REAL_BITDEPTH=8,
        SLIDE_POSITION_X=0,
        SLIDE_POSITION_Y=0,
        SLIDE_TYPE="SLIDE_TYPE_FLUORESCENCE" if fl else "SLIDE_TYPE_BRIGHTFIELD",
        VIMSLIDE_SLIDE_BITDEPTH=8,
        IMAGE_OVERLAP_MICROMETERS_X=0,
        IMAGE_OVERLAP_MICROMETERS_Y=0,
        SPCA_SPARSE=int(fl),
        SPCA_WIDTH=info.sizes[0][0],
        SPCA_HEIGHT=info.sizes[0][1],
        SPCA_CALIBRATED=int(co.calibrated),
    )
    h: dict[str, Any] = dict(INDEXFILE="Index.dat", PAGEELEMENTCOUNT=128, PAGELENGTH=2048, HIER_COUNT=4 if fl else 1, NONHIER_COUNT=1)
    sections: dict[str, Any] = {
        "GENERAL": general,
        "HIERARCHICAL": h,
        "DATAFILE": {"FILE_COUNT": len(v.names), **{f"FILE_{i}": n for i, n in enumerate(v.names)}},
    }

    def layer(n: int, name: str, entries: list[tuple[str, dict[str, Any]]], prefix: str = "HIER") -> None:
        k = f"{prefix}_{n}"
        title = ("NONHIER" if prefix == "NONHIER" else "") + f"LAYER_{n}"
        h.update({k + "_NAME": name, k + "_COUNT": len(entries), k + "_DEFAULT": 0, k + "_SECTION": title + "_SECTION"})
        sections[title + "_SECTION"] = {}
        for i, (label, fields) in enumerate(entries):
            sub = f"{title}_LEVEL_{i}_SECTION"
            key = f"{k}_VAL_{i}"
            h[key], h[key + "_SECTION"] = label, sub
            sections[sub] = fields
            if prefix == "NONHIER":
                h[key + "_IMAGENUMBER_X"] = h[key + "_IMAGENUMBER_Y"] = 1

    layer(
        0,
        "Slide zoom level",
        [
            (
                f"ZoomLevel_{i}",
                dict(
                    IMAGE_FILL_COLOR_BGR=0 if fl else 16777215,
                    MICROMETER_PER_PIXEL_X=co.x_um * 2**i,
                    MICROMETER_PER_PIXEL_Y=co.y_um * 2**i,
                    DIGITIZER_WIDTH=v.tile_size,
                    DIGITIZER_HEIGHT=v.tile_size,
                    OVERLAP_X=0,
                    OVERLAP_Y=0,
                    IMAGE_CONCAT_FACTOR=int(i > 0),
                    IMAGE_FORMAT=fmt,
                    IMAGE_COMPRESSION_FACTOR=q,
                ),
            )
            for i in range(levels)
        ],
    )
    sections["LAYER_0_SECTION"]["SHARPENED"] = 16
    if fl:
        layer(1, "Slide zoom mask level2", [("ZoomMaskDefault", {}), ("ZoomMaskData", {})])
        entries = []
        for i, (ch, color) in enumerate(zip(info.channels, colors(reader), strict=True)):
            ch = ch.replace("（", " (").replace("）", ")").strip()
            fields: dict[str, Any] = dict(
                FILTER_NAME=ch,
                DATA_IN_THIS_FILTER_LEVEL=f"FilterLevel_{i // 3}",
                STORING_CHANNEL_NUMBER=i % 3,
                BRIGHTNESS=settings[i][0],
                CONTRAST=settings[i][1],
                GAMMA=f"{settings[i][2]:g}",
                XDIFF=0,
                YDIFF=0,
                ZDIFF=0,
                ZSTACK_FIRST_LEVEL=0,
                ZSTACK_STEP_COUNT=0,
                USE_RED_CHANNEL=True,
                USE_GREEN_CHANNEL=False,
                USE_BLUE_CHANNEL=False,
                FILTER_REAL_POSITION=i,
                IS_MASTER_FILTER=i == 0,
                IS_STITCHING_FILTER=int(i == 0),
                ACTIVE="ON",
                MODIFY="ON",
                THRESHOLD=0,
                EXPOSUREPERCENTAGE=100,
                EXCITATIONPERCENTAGE=100,
                DIGITALGAIN=0,
                EXPOSURE_TIME=30000,
                EXTENDED_STEP_SIZE=0,
                EXTENDED_STEP_COUNT=1,
                VIMSLIDE_HISTOGRAM_DATA_CHANNEL_SIZE=256,
                OPTIMAL_HISTOGRAM_MINVAL=0,
                OPTIMAL_HISTOGRAM_MAXVAL=1,
                EXCITATION_WAVELENGTH=0,
                EXCITATION_BANDWIDTH=0,
                EMISSION_WAVELENGTH=0,
                EMISSION_BANDWIDTH=0,
            )
            for axis, val in zip("RGB", bytes.fromhex(color.lstrip("#")), strict=True):
                fields["COLOR_" + axis] = fields["MODIFIED_COLOR_" + axis] = val
            entries.append((f"FilterLevel_{i}", fields))
        layer(2, "Slide filter level", entries)
        layer(3, "Microscope focus level", [("ExtFocusLevel", {"OFFSET_IN_MICROMETERS": 0})])
        sections["LAYER_3_SECTION"].update(EXTENDED_FOCUS_LEVEL=-1, ZERO_FOCUS_LEVEL=0, LAST_Z_STACKED_ZOOM_LEVEL=levels)
        h["NONHIER_COUNT"] = 2
        layer(0, "VIMSLIDE_HISTOGRAM_DATA", [("default", {})], "NONHIER")
        sections["NONHIERLAYER_0_SECTION"].update(
            VIMSLIDE_HISTOGRAM_DATA_FORMAT_VERSION=257,
            VIMSLIDE_HISTOGRAM_DATA_CHANNEL_NUM=len(info.channels),
            VIMSLIDE_HISTOGRAM_DATA_CHANNEL_SIZE=256,
        )
    layer(
        int(fl),
        "Scan data layer",
        [
            (
                "ScanDataLayer_Slide" + label,
                {label.upper() + "_IMAGE_" + k: val for k, val in zip(("TYPE", "WIDTH", "HEIGHT"), ("JPEG", *thumb), strict=True)},
            )
            for label, thumb in images.items()
        ],
        "NONHIER",
    )
    text = "".join(
        "[" + key + "]\n" + "".join(f"{k} = {value}\n" for k, value in fields.items()) + "\n"
        for key, fields in sections.items()
        if fields
    )
    (v.root / "Slidedat.ini").write_text(text, encoding="utf-8-sig")


def stream_pyramid(
    reader: SlideReader,
    levels: int,
    channels: int,
    dtype: np.dtype[Any],
    bg: int,
    cancel: Event,
    prepare: Callable[[Pixels], Pixels],
    emit: Callable[[int, int, int, Pixels], None],
    average: bool = True,
    tile_size: int = TILE,
) -> None:
    """Depth-first; at most one parent buffer per zoom and bounded native tiles."""
    w, h = reader.info.sizes[0]
    gx, gy = math.ceil(w / tile_size), math.ceil(h / tile_size)
    stride = 2 ** (levels - 1)

    accumulator = np.uint32 if dtype.itemsize > 1 else np.uint16
    half = tile_size // 2
    scratch = np.empty((half, half, channels), accumulator)

    def visit(level: int, x: int, y: int) -> Pixels:
        if cancel.is_set():
            raise InterruptedError("转换已取消。")
        tile = np.full((tile_size, tile_size, channels), bg, dtype)
        if x >= gx or y >= gy:
            return tile
        if level == 0:
            px, py = x * tile_size, y * tile_size
            raw = reader.read_region(0, px, py, min(tile_size, w - px), min(tile_size, h - py))
            tile[: raw.shape[0], : raw.shape[1]] = prepare(raw)
        else:
            for j in range(2):
                for i in range(2):
                    child = visit(level - 1, x + i * 2 ** (level - 1), y + j * 2 ** (level - 1))
                    if not average:
                        tile[j * half : (j + 1) * half, i * half : (i + 1) * half] = child[::2, ::2]
                        continue
                    np.add(child[::2, ::2], child[1::2, ::2], dtype=accumulator, out=scratch)
                    scratch[...] += child[::2, 1::2]
                    scratch[...] += child[1::2, 1::2]
                    scratch[...] += 2
                    scratch[...] >>= 2
                    tile[j * half : (j + 1) * half, i * half : (i + 1) * half] = scratch
        emit(level, x, y, tile)
        return tile

    for y in range(0, gy, stride):
        for x in range(0, gx, stride):
            visit(levels - 1, x, y)


def write_mrxs(
    reader: SlideReader,
    output: Path,
    cancel: Event,
    progress: Progress,
    *,
    compression: str = "jpeg",
    quality: int = 80,
    mask_threshold: int = 0,
    coordinates: SlideCoordinateSystem | None = None,
    auto_display_adjust: bool = True,
    bit_depth_mode: Literal["linear", "auto_percentile"] = "linear",
) -> Path:
    fmt = compression.upper()
    info = reader.info
    co = coordinates or info.coordinates
    w, h = info.sizes[0]
    fl = not info.composite
    channels = len(info.channels) if fl else 3
    groups = (channels + 2) // 3
    if not 1 <= channels <= 12 or fmt not in ("PNG", "JPEG") or not 60 <= quality <= 95 or not 0 <= mask_threshold <= 30:
        raise ValueError("MRXS 需要 1–12 通道、JPEG 60–95 或 PNG、跳空阈值 0–30。")
    if bit_depth_mode not in ("linear", "auto_percentile"):
        raise ValueError("MRXS 位深映射模式无效。")
    if fl:
        names = [ch.replace("（", " (").replace("）", ")").strip() for ch in info.channels]
        if any(not name or len(name) > 100 for name in names) or any(not ch.isprintable() for ch in info.channels):
            raise ValueError("MRXS 通道名称无效。")
        if len({name.casefold() for name in names}) != channels:
            raise ValueError("MRXS 通道名称不唯一。")
    target = output.with_suffix("")
    if output.suffix.lower() != ".mrxs" or target.exists() or output.exists():
        raise FileExistsError("需要新的 .mrxs 入口和同名目录；不会覆盖。")
    for size in (TILE, 512):
        gx, gy = math.ceil(w / size), math.ceil(h / size)
        levels = max(1, math.ceil(math.log2(max(gx, gy) / 2)) + 1)
        total = sum(math.ceil(gx / 2**i) * math.ceil(gy / 2**i) for i in range(levels))
        if total * groups <= MAX_RECORDS:
            break
    if levels > 12 or gx * gy > 10000000:
        raise ValueError("切片超过 MIRAX 网格上限。")
    if not co.calibrated:
        progress(0, "未知物理分辨率，MRXS 默认 1 µm/px（未校准）")
    if info.objective is None:
        progress(0, f"未知物镜倍率，MRXS 暂记 {_objective(reader, co):g}×")
    tables: list[Pixels] = []
    if fl and info.dtype == np.uint16 and bit_depth_mode == "auto_percentile":
        progress(0, "按通道采样 99.8% 分位映射至 8-bit。")
        tables = _percentile_tables(reader, cancel)
    elif info.dtype.itemsize > 1:
        progress(0, f"满量程 0–{info.white} 映射至 8-bit；保留原位深请选无损 OME-TIFF。")

    def prepare(raw: Pixels) -> Pixels:
        if tables:
            mapped = np.empty(raw.shape, np.uint8)
            for c, table in enumerate(tables):
                mapped[..., c] = table[raw[..., c]]
            return mapped
        return eight(raw, info.white) if fl else rgb8(raw, info.white)

    # The pointer table spans the Cartesian product of all axes. Only actual
    # filter groups and the shared mask need roots, even for an empty slide.
    slot_count = levels * 2 * channels if fl else levels
    slots = {2 * levels * g + level: bytearray() for g in range(groups) for level in range(levels)}
    if fl:
        slots.update({levels + level: bytearray() for level in range(levels)})
    histogram = np.zeros((channels, 256), dtype="<u8")
    done = stored = 0
    bg = 0 if fl else 255
    stride = 2 ** (levels - 1)
    overview = np.full((math.ceil(gy / stride) * size, math.ceil(gx / stride) * size, channels), bg, np.uint8)
    black: tuple[int, int, int] | None = None

    workers = min(os.cpu_count() or 4, 6)
    pending: deque[tuple[int, int, bool, Future[bytes] | None]] = deque()
    black_queued = False

    def encode(rgb: Pixels) -> bytes:
        if cancel.is_set():
            raise InterruptedError("转换已取消。")
        if fmt == "PNG":
            return bytes(imagecodecs.png_encode(rgb))
        if fl:
            return bytes(imagecodecs.jpeg8_encode(rgb, level=quality, colorspace="RGB", outcolorspace="RGB", optimize=True))
        return bytes(imagecodecs.jpeg8_encode(rgb, level=quality, optimize=True))

    def drain() -> None:
        nonlocal black
        slot, key, empty, job = pending.popleft()
        if cancel.is_set():
            raise InterruptedError("转换已取消。")
        if job is None:
            assert black is not None
            location = black
        else:
            location = vol.put(job.result(), first=empty)
            if empty:
                black = location
        slots[slot].extend(struct.pack("<4I", key, *location))

    def store_group(part: Pixels, slot: int, key: int) -> None:
        nonlocal black_queued
        if len(pending) >= 2 * workers:
            drain()
        empty = fl and (int(part.max()) <= mask_threshold if mask_threshold else not part.any())
        if empty and mask_threshold:
            part.fill(0)  # Keep L0 statistics and subsequent pyramid levels in sync.
        if empty and black_queued:
            pending.append((slot, key, True, None))
            return
        if empty:
            black_queued = True
        rgb = part
        if fl:
            rgb = np.zeros((size, size, 3), np.uint8)
            rgb[:, :, ::-1][:, :, : part.shape[2]] = part
        pending.append((slot, key, empty, pool.submit(encode, rgb)))

    def emit(level: int, x: int, y: int, tile: Pixels) -> None:
        nonlocal done, stored
        blank = tile.max() <= mask_threshold if fl else tile.min() >= 255 - mask_threshold
        if blank:
            tile.fill(bg)
        if not blank or (not fl and x == y == 0):
            if fl:
                slots[levels + level].extend(struct.pack("<4I", y * gx + x, *mask))
            for group in range(groups):
                part = tile[:, :, 3 * group : 3 * group + 3] if fl else tile
                slot = 2 * levels * group + level
                store_group(part, slot, y * gx + x)
                stored += 1
                if fl and stored > MAX_RECORDS:
                    raise ValueError("非空瓦片超出当前 MRXS 读取索引预算，请选 OME-TIFF。")
        if fl and level == 0:
            # Count valid pixels once, including skipped black tiles but never grid padding.
            valid = tile[: min(size, h - y * size), : min(size, w - x * size)]
            if blank:
                histogram[:, 0] += valid.shape[0] * valid.shape[1]
            else:
                for c in range(channels):
                    histogram[c] += np.bincount(valid[:, :, c].ravel(), minlength=256).astype("<u8")
        done += 1
        if done % max(1, total // 200) == 0 or done == 1:
            progress(done * 99 // total, f"MRXS 瓦片 {done}/{total}")
        if level == levels - 1:
            a, b = y // stride * size, x // stride * size
            overview[a : a + size, b : b + size] = tile

    with tempfile.TemporaryDirectory(prefix=".mirax-", dir=output.parent) as folder:
        entry = Path(folder) / output.name
        root = entry.with_suffix("")
        root.mkdir()
        vol = Volumes(root, uuid4().hex.upper(), reserve_black=fl and groups > 1, tile_size=size)
        try:
            if fl:
                png = BytesIO()
                Image.new("1", (size, size), 1).save(png, format="PNG")
                mask = vol.put(png.getvalue())
            pool = ThreadPoolExecutor(max_workers=workers)
            try:
                stream_pyramid(reader, levels, channels, np.dtype(np.uint8), bg, cancel, prepare, emit, tile_size=size)
                while pending:
                    drain()
            finally:
                pool.shutdown(cancel_futures=True)
            settings = [_display(reader, c, hist, auto_display_adjust) for c, hist in enumerate(histogram)] if fl else []
            preview = _preview(overview, reader, settings) if fl else overview
            data = imagecodecs.jpeg8_encode(preview, level=90, optimize=True)
            extras = [vol.put(histogram.tobytes())] if fl else []
            loc = vol.put(data)
            extras.extend([loc, loc])
            dims = (overview.shape[1], overview.shape[0])
            images = {"Thumbnail": dims, "Preview": dims}
            _associated(reader, vol, extras, images)
            index_file(root / "Index.dat", vol.uid, slot_count, slots, extras)
            metadata(reader, vol, gx, gy, levels, fmt, quality, co, images, settings)
        finally:
            vol.close()
        if cancel.is_set():
            raise InterruptedError("转换已取消。")
        entry.write_bytes(data)
        root.rename(target)
        try:
            entry.rename(output)
        except BaseException:
            target.rename(root)
            raise
    progress(100, "MRXS 转换完成")
    return output
