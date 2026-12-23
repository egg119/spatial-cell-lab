"""Bounded, read-only image previews and explicit fluorescence display composition.

This is presentation I/O, not a scientific image measurement pipeline. Original
pixels are never rewritten. Preview decimation is recorded, not called lossless.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, TiffImagePlugin

COLORS = {"DAPI": "#0066FF", "PANCK": "#00FFFF", "CD4": "#00FF00", "CD8": "#FF3333",
          "KI67": "#FF00FF", "CD31": "#FFFF00", "VIMENTIN": "#FF8800"}
PALETTE = tuple(COLORS.values())


@dataclass
class ImagePreview:
    path: Path
    channels: tuple[np.ndarray, ...]
    names: tuple[str, ...]
    colors: tuple[str, ...]
    rgb: bool
    width: int
    height: int
    metadata: dict


def normalize_channel(values):
    values = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(values.shape, dtype=np.float32)
    low, high = np.percentile(values[finite], (1, 99))
    if high <= low:
        low, high = np.min(values[finite]), np.max(values[finite])
    if high <= low:
        # Constant zero stays black; a positive constant is a uniform signal.
        return np.where(finite, float(high > 0), 0).astype(np.float32)
    return np.clip(np.where(finite, (values - low) / (high - low), 0), 0, 1).astype(np.float32)


def cell_image_location(dataset, pixel_size):
    """Return a verifiable translation and occupied bounds, never a tissue ROI.

    Local XY alone does not identify an origin within a whole-slide image.
    Source/local coordinate pairs must agree for every finite row.
    """
    if dataset is None or pixel_size is None or not math.isfinite(pixel_size) or pixel_size <= 0:
        return None
    if dataset.coordinate_unit.casefold() not in ("µm", "μm", "um"):
        return None
    frame = dataset.frame
    required = [dataset.x_column, dataset.y_column, "SourceX_um", "SourceY_um"]
    if not all(column in frame for column in required):
        return None
    values = frame[required].to_numpy(dtype=float)
    values = values[np.isfinite(values).all(axis=1)]
    if not len(values):
        return None
    shifts = values[:, 2:] - values[:, :2]
    shift = np.median(shifts, axis=0)
    if not np.allclose(shifts, shift, rtol=0, atol=max(1e-6, pixel_size * .001)):
        return None
    return {"translation_um": shift.tolist(), "cell_bounds_um": [*values[:, :2].min(axis=0), *values[:, :2].max(axis=0)],
            "source_cell_bounds_px": [*np.floor(values[:, 2:].min(axis=0) / pixel_size).astype(int).tolist(),
                                      *np.ceil(values[:, 2:].max(axis=0) / pixel_size).astype(int).tolist()],
            "validated_rows": len(values), "boundary_kind": "cell occupied extent, not tissue boundary"}


def _crop_for_dataset(dataset, size, pixel_size):
    location = cell_image_location(dataset, pixel_size)
    if location is None:
        return None, {"crop_policy": "no verifiable global/local coordinates; full image retained"}
    # Prefer an exact recorded ROI only after checking it against the cell table.
    for candidate in (Path(dataset.source_path).parent / "metadata.json", Path(dataset.source_path).parent.parent / "metadata.json"):
        if not candidate.is_file():
            continue
        try:
            record = json.loads(candidate.read_text(encoding="utf-8-sig"))
            origin, dims = record["source_crop_origin_px"], record["image_size_px"]
            if (record.get("cell_count") != len(dataset.frame)
                or not np.allclose(record["source_crop_origin_um"], location["translation_um"], rtol=0, atol=1e-6)
                or not np.allclose(np.asarray(origin, dtype=float) * pixel_size, location["translation_um"], rtol=0, atol=1e-6)
                or not math.isclose(record["pixel_size_um"], pixel_size, rel_tol=1e-6)):
                continue
            raw_box = (origin[0], origin[1], origin[0] + dims["width"], origin[1] + dims["height"])
            box = tuple(int(v) for v in raw_box)
            if not np.allclose(raw_box, box, rtol=0, atol=0):
                continue
            if not (0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]):
                continue
            occupied = location["source_cell_bounds_px"]
            if not (box[0] <= occupied[0] <= occupied[2] <= box[2] and box[1] <= occupied[1] <= occupied[3] <= box[3]):
                continue
            return box, location | {"crop_policy": "recorded ROI, translation verified against every finite cell",
                                    "crop_record": str(candidate), "recorded_pixel_size_um": pixel_size}
        except (ValueError, TypeError, KeyError, OSError):
            continue
    # User-approved fallback: an occupied cell extent is locatable, but is NOT
    # advertised as the missing exact image crop or the biological tissue edge.
    box = tuple(location["source_cell_bounds_px"])
    box = (max(0, box[0]), max(0, box[1]), min(size[0], box[2] + 1), min(size[1], box[3] + 1))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None, location | {"crop_policy": "cell extent outside image; full image retained"}
    return box, location | {"crop_policy": "cells-derived occupied extent; exact tissue/crop boundary unknown",
                            "recorded_pixel_size_um": pixel_size}


def _tiff_array(image, path, box, step):
    tags = image.tag_v2
    width, height = image.size
    samples = int(tags.get(277, 1))
    bits = tuple(tags.get(258, (8,)))
    offsets, counts = tuple(tags.get(273, ())), tuple(tags.get(279, ()))
    contiguous = len(offsets) == len(counts) > 0 and all(
        offsets[i] + counts[i] == offsets[i + 1] for i in range(len(offsets) - 1))
    kind = {1: "u", 2: "i", 3: "f"}.get(int(tags.get(339, (1,))[0]) if isinstance(tags.get(339, 1), tuple)
                                          else int(tags.get(339, 1)))
    if (tags.get(259, 1) == 1 and tags.get(284, 1) == 1 and tags.get(262, 1) in (0, 1, 2)
        and contiguous and len(set(bits)) == 1
        and bits[0] in (8, 16, 32, 64) and kind is not None and samples in (1, 3, 4)):
        with path.open("rb") as stream:
            endian = "<" if stream.read(2) == b"II" else ">"
        dtype = np.dtype(f"{endian}{kind}{bits[0] // 8}")
        needed = width * height * samples * dtype.itemsize
        if sum(counts) < needed or offsets[0] + needed > path.stat().st_size:
            raise ValueError("TIFF strip 数据越界或不完整。")
        mapped = np.memmap(path, mode="r", offset=offsets[0], dtype=dtype,
                           shape=(height, width) if samples == 1 else (height, width, samples))
        try:
            # Copy only the decimated view, not the full 868-MB page.
            return np.array(mapped[box[1]:box[3]:step, box[0]:box[2]:step], copy=True), "memory-mapped contiguous TIFF strips"
        finally:
            del mapped
    if width * height * samples > 40_000_000:
        raise ValueError("此超大压缩/分块 TIFF 无有界解码路径；请先提供 ROI 或缩小预览图，不会整图解码耗尽内存。")
    values = np.asarray(image.convert("RGBA") if image.mode in ("P", "LA") else
                        image.convert("RGB") if image.mode in ("CMYK", "YCbCr") else image)
    return values[box[1]:box[3]:step, box[0]:box[2]:step].copy(), "bounded Pillow decode"


def load_preview(path, dataset=None, *, max_side=2048, cancel=None):
    path = Path(path).resolve(strict=True)
    tiff = path.suffix.casefold() in {".tif", ".tiff"}
    # TiffImageFile reads IFD headers directly; never disable Pillow's global
    # decompression-bomb protection for unrelated images or other threads.
    with (TiffImagePlugin.TiffImageFile(path) if tiff else Image.open(path)) as image:
        size = image.size
        frames = getattr(image, "n_frames", 1)
        if frames > 32:
            raise ValueError("最多支持32个独立通道；多时间/Z-stack需先导出对应平面。")
        names, scale = [], None
        if tiff:
            description = str(image.tag_v2.get(270, ""))
            if "<OME" in description:
                try:
                    xml = ET.fromstring(description)
                    pixels = next(element for element in xml.iter() if element.tag.endswith("}Pixels"))
                    if int(pixels.get("SizeZ", "1")) != 1 or int(pixels.get("SizeT", "1")) != 1:
                        raise ValueError("请先导出单个 Z/时间平面，不能把 Z/时间当荧光通道。")
                    names = [element.get("Name", f"Channel {i+1}") for i, element in enumerate(pixels)
                             if element.tag.endswith("}Channel")]
                    scale = float(pixels.get("PhysicalSizeX", "nan"))
                    unit = pixels.get("PhysicalSizeXUnit", "µm").replace("Â", "")
                    sy = float(pixels.get("PhysicalSizeY", str(scale)))
                    if unit not in ("µm", "um", "μm") or not math.isfinite(scale) or not math.isclose(scale, sy, rel_tol=1e-6):
                        scale = None
                except (ET.ParseError, StopIteration):
                    pass
        rgb = image.mode in ("RGB", "RGBA", "RGBX") and frames == 1
        if scale is None and dataset is not None:
            candidate = dataset.metadata.get("pixel_size_um")
            if isinstance(candidate, int | float) and math.isfinite(candidate) and candidate > 0:
                scale = float(candidate)
        box, provenance = _crop_for_dataset(dataset, size, scale) if tiff else (None, {})
        crop_applied = box is not None
        box = box or (0, 0, *size)
        width, height = box[2] - box[0], box[3] - box[1]
        step = max(1, math.ceil(max(width, height) / max_side))
        channels, methods = [], []
        for index in range(frames):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("图像读取已取消。")
            image.seek(index)
            if image.size != size:
                raise ValueError("多页图像尺寸不同，不能按同一底图通道合成。")
            if tiff:
                values, method = _tiff_array(image, path, box, step)
                if method.startswith("memory-mapped") and image.tag_v2.get(262) == 0:
                    values = -values.astype(np.float32)  # MINISWHITE raw strips; Pillow fallback is already decoded.
            else:
                if size[0] * size[1] > 40_000_000:
                    raise ValueError("普通图像超过安全解码预算，请提供缩小图或 ROI。")
                values = np.asarray(image.convert("RGBA") if image.mode in ("P", "LA") else image)
                values = values[::step, ::step].copy()
                method = "bounded Pillow decode"
            if values.ndim == 3:
                if frames != 1:
                    raise ValueError("多页 RGB 不作为独立荧光通道；请导出单页 RGB 或灰度通道。")
                rgb = True
                original_dtype = values.dtype
                values = values.astype(np.float32)
                if original_dtype == np.uint8:
                    values /= 255
                else:
                    values = np.stack([normalize_channel(values[..., i]) for i in range(values.shape[-1])], axis=-1)
                if values.shape[-1] == 4:
                    values = values[..., :3] * values[..., 3:4]
                channels.append(np.clip(values[..., :3], 0, 1))
            else:
                channels.append(normalize_channel(values))
            methods.append(method)
        if rgb:
            names = ["底图亮度/强度"]
        elif len(names) != len(channels):
            names = ["灰度" if len(channels) == 1 else f"Channel {i+1}" for i in range(len(channels))]
        colors = tuple(COLORS.get(name.upper().replace("-", "").replace(" ", ""), PALETTE[i % len(PALETTE)])
                       for i, name in enumerate(names))
        if rgb:
            colors = ("#FFFFFF",)
        metadata = provenance | {"original_size_px": list(size), "crop_box_px": list(box), "pixel_size_um_from_image": scale,
                                 "preview_stride": step, "preview_size_px": list(channels[0].shape[:2][::-1]),
                                 "decode_methods": methods, "file_bytes": path.stat().st_size, "file_mtime_ns": path.stat().st_mtime_ns,
                                 "normalization": "per-channel preview 1–99 percentile; degenerate min/max fallback",
                                 "preview_limitation": "raster preview is decimated; zoom does not restore discarded image pixels"}
        if crop_applied and "translation_um" in provenance and scale is not None:
            metadata["crop_origin_local_um"] = [box[i] * scale - provenance["translation_um"][i] for i in range(2)]
        return ImagePreview(path, tuple(channels), tuple(names), colors, rgb, width, height, metadata)


def composite_image(preview, enabled, gains):
    if preview.rgb:
        return np.clip(preview.channels[0] * gains[0], 0, 1)
    rgb = np.zeros((*preview.channels[0].shape, 3), dtype=np.float32)
    for plane, color, selected, gain in zip(preview.channels, preview.colors, enabled, gains, strict=True):
        if selected:
            vector = np.array([int(color[i:i+2], 16) / 255 for i in (1, 3, 5)], dtype=np.float32)
            rgb += plane[..., None] * float(gain) * vector
    return np.clip(rgb, 0, 1)
