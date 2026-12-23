"""Stream slide conversions without creating a full decoded level."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from threading import Event
from typing import Literal

import imagecodecs
import numpy as np

from spatial_protein_app.wsi.readers import (
    MAX_DECODE_BYTES,
    TILE,
    Pixels,
    RasterReader,
    SlideCoordinateSystem,
    SlideReader,
    TiffPyramidReader,
    open_slide,
)
from spatial_protein_app.wsi.tiles import compose, opening_display

from .mrxs_writer import colors, eight, rgb8, stream_pyramid, write_mrxs

RASTERS = {".png", ".jpg", ".jpeg"}


def _publish(temp: Path, output: Path) -> None:
    if os.name == "nt":
        temp.rename(output)
    else:
        os.link(temp, output)


def _sequential_raster(source: Path, stage: Path, cancel: Event, progress: Callable[[int, str], None]) -> None:
    try:
        import pyvips
    except (ImportError, OSError) as error:
        raise ValueError("超大 PNG/JPEG 需要可选的 pyvips[binary] 流式解码器；也可以先导出分块 TIFF。") from error
    if source.suffix.casefold() == ".png":
        with source.open("rb") as stream:
            header = stream.read(29)
        if len(header) != 29 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[28]:
            raise ValueError("超大 PNG 必须是有效的非交错 PNG；请先导出分块 TIFF。")
    if cancel.is_set():
        raise InterruptedError("已取消转换。")
    try:
        image = pyvips.Image.new_from_file(str(source), access="sequential", fail_on="error")
        if source.suffix.casefold() in {".jpg", ".jpeg"} and image.get_typeof("jpeg-multiscan") and image.get("jpeg-multiscan"):
            raise ValueError("超大渐进式 JPEG 不能有界逐行处理；请使用非渐进 JPEG 或分块 TIFF。")
        if image.width * max(4, image.bands * 2) > MAX_DECODE_BYTES // 32:
            raise ValueError("PNG/JPEG 扫描行过宽，超出流式转换预算。")
        image.set_progress(True)

        def on_eval(_image: object, status: object) -> None:
            if cancel.is_set():
                image.set_kill(True)
            else:
                progress(int(getattr(status, "percent", 0)) // 5, "流式预处理 PNG/JPEG")

        image.signal_connect("eval", on_eval)
        image.tiffsave(str(stage), tile=True, tile_width=TILE, tile_height=TILE, bigtiff=True, compression="none")
    except pyvips.Error as error:
        if cancel.is_set():
            raise InterruptedError("已取消转换。") from error
        raise ValueError(f"PNG/JPEG 流式解码失败：{error}") from error


class SlideConverterService:
    def convert(
        self,
        source: Path,
        output: Path,
        cancel: Event,
        progress: Callable[[int, str], None],
        compression: str = "zstd",
        coordinates: SlideCoordinateSystem | None = None,
        *,
        quality: int = 80,
        mask_threshold: int = 0,
        auto_display_adjust: bool = True,
        bit_depth_mode: Literal["linear", "auto_percentile"] = "linear",
        skip_existing: bool = False,
    ) -> Path:
        suffix = source.suffix.casefold()
        mirax = output.suffix.lower() == ".mrxs"
        if suffix == ".kfb":
            raise ValueError(".kfb 为江丰私有格式，请先用扫描仪配套工具转换为 SVS/TIFF/MRXS 后导入。")
        if mirax:
            if compression == "zstd":
                compression = "jpeg"
        elif not output.name.lower().endswith((".ome.tif", ".ome.tiff")) or compression not in {"zstd", "lzw", "jpeg"}:
            raise ValueError("请选择 MRXS 或金字塔 OME-TIFF。")
        if not 60 <= quality <= 95:
            raise ValueError("JPEG 质量范围为 60–95。")
        if skip_existing and (output.exists() or mirax and output.with_suffix("").exists()):
            progress(100, "跳过已有目标")
            return output
        if output.exists() or (mirax and output.with_suffix("").exists()) or source.resolve() == output.resolve():
            raise FileExistsError("输出已存在；不会覆盖原文件或已有转换结果。")
        fd, temporary = tempfile.mkstemp(prefix=".wsi-", suffix=".partial", dir=output.parent)
        os.close(fd)
        temp = Path(temporary)
        stage = temp.with_suffix(".stage.tif")

        def staged_progress(n: int, msg: str) -> None:
            progress(20 + n * 79 // 100, msg)

        region_progress: Callable[[int, str], None]
        try:
            if suffix in RASTERS:
                from PIL import Image

                try:
                    with Image.open(source) as header:
                        large = header.width * header.height * 4 > MAX_DECODE_BYTES
                except Image.DecompressionBombError:
                    large = True
                if large:
                    _sequential_raster(source, stage, cancel, progress)
                    reader: SlideReader = TiffPyramidReader(stage)
                    region_progress = staged_progress
                else:
                    reader = RasterReader(source, preserve=True)
                    region_progress = progress
            else:
                reader = open_slide(source)
                region_progress = progress
            with reader:
                if isinstance(reader, TiffPyramidReader) and reader.series_count != 1 and suffix != ".qptiff":
                    raise ValueError("输入有多个独立 TIFF 图像系列，不能假定它们是已配准通道；请先导出单系列多通道 OME-TIFF。")
                self._write(
                    reader, output if mirax else temp, cancel, region_progress, compression, coordinates, quality,
                    mask_threshold=mask_threshold, auto_display_adjust=auto_display_adjust, bit_depth_mode=bit_depth_mode,
                )
                if mirax:
                    return output
            if cancel.is_set():
                raise InterruptedError("已取消转换。")
            _publish(temp, output)
            progress(100, "转换完成")
        finally:
            temp.unlink(missing_ok=True)
            stage.unlink(missing_ok=True)
        return output

    @staticmethod
    def _write(
        reader: SlideReader,
        temp: Path,
        cancel: Event,
        progress: Callable[[int, str], None],
        compression: str,
        coordinates: SlideCoordinateSystem | None = None,
        quality: int = 80,
        *,
        mask_threshold: int = 0,
        auto_display_adjust: bool = True,
        bit_depth_mode: Literal["linear", "auto_percentile"] = "linear",
    ) -> None:
        if temp.suffix.lower() == ".mrxs":
            write_mrxs(
                reader, temp, cancel, progress, compression=compression, coordinates=coordinates, quality=quality,
                mask_threshold=mask_threshold, auto_display_adjust=auto_display_adjust, bit_depth_mode=bit_depth_mode,
            )
            return

        from tifffile import TiffWriter

        info = reader.info
        sizes = [info.sizes[0]]
        while max(sizes[-1]) > TILE:
            w, h = sizes[-1]
            sizes.append(((w + 1) // 2, (h + 1) // 2))
        jpeg = compression == "jpeg"
        dtype = np.dtype(np.uint8) if jpeg else info.dtype
        channels = 3 if info.composite and jpeg else len(info.channels)
        if jpeg and info.dtype.itemsize > 1:
            progress(0, f"JPEG 按 0–{info.white} 映射至 8-bit，保留原位深请选择无损 OME-TIFF。")
        planes = channels if not info.composite else 1
        total = planes * sum(math.ceil(w / TILE) * math.ceil(h / TILE) for w, h in sizes)
        completed = 0
        metadata: dict[str, object] = {"axes": "YXS" if info.composite else "CYX"}
        if not info.composite:
            metadata["Channel"] = {
                "Name": list(info.channels),
                "Color": [int(c[1:] + "ff", 16) - (2**32 if int(c[1], 16) >= 8 else 0) for c in colors(reader)],
            }
            if info.significant_bits and not jpeg:
                metadata["SignificantBits"] = info.significant_bits
        coords = coordinates or info.coordinates
        if coords.calibrated:
            for axis, v in zip("XY", (coords.x_um, coords.y_um), strict=True):
                metadata[f"PhysicalSize{axis}"] = v
                metadata[f"PhysicalSize{axis}Unit"] = "µm"

        # SubIFDs require planar order. Stage encoded bytes, never a decoded level.
        with tempfile.TemporaryFile(dir=temp.parent) as spool, TiffWriter(temp, bigtiff=True, ome=True) as writer:
            indexes = [np.zeros((planes, math.ceil(h / TILE), math.ceil(w / TILE), 2), dtype=np.int64) for w, h in sizes]
            # Reuse the entropy-coded black tile. Every TIFF tile still contains
            # an independent JPEG stream (no sparse/zero-length TIFF offsets).
            empty = None
            if jpeg and not info.composite:
                empty = imagecodecs.jpeg8_encode(np.zeros((TILE, TILE), np.uint8), level=quality, optimize=True)

            def emit(level: int, x: int, y: int, block: Pixels) -> None:
                nonlocal completed
                for c in range(planes):
                    a = np.ascontiguousarray(block if info.composite else block[:, :, c])
                    if jpeg:
                        if empty is not None and not a.any():
                            data = empty
                        else:
                            data = imagecodecs.jpeg8_encode(a, level=quality, optimize=True)
                    elif compression == "zstd":
                        data = imagecodecs.zstd_encode(a.tobytes())
                    else:
                        data = imagecodecs.lzw_encode(a.tobytes())
                    indexes[level][c, y >> level, x >> level] = spool.tell(), len(data)
                    spool.write(data)
                    completed += 1
                    if completed == 1 or completed % max(1, total // 200) == 0:
                        progress(85 * completed // total, f"编码瓦片 {completed}/{total}")

            def prepare(a: Pixels) -> Pixels:
                if not jpeg:
                    return a
                return rgb8(a, info.white) if info.composite else eight(a, info.white)

            bg = int(np.iinfo(dtype).max) if info.composite else 0
            stream_pyramid(reader, len(sizes), channels, dtype, bg, cancel, prepare, emit, average=jpeg)
            written = 0

            def tiles(level: int) -> Iterator[bytes]:
                nonlocal written
                for offset, length in indexes[level].reshape(-1, 2):
                    if cancel.is_set():
                        raise InterruptedError("已取消转换。")
                    spool.seek(int(offset))
                    if not length:
                        raise ValueError("金字塔瓦片不完整。")
                    written += 1
                    if written % max(1, total // 100) == 0:
                        progress(85 + 14 * written // total, f"写入层级 {level + 1}/{len(sizes)}")
                    yield spool.read(int(length))

            for level, (w, h) in enumerate(sizes):
                role = "rgb" if info.composite else "miniswhite" if getattr(reader, "miniswhite", False) else "minisblack"
                writer.write(
                    tiles(level),
                    shape=(h, w, channels) if info.composite else (channels, h, w),
                    dtype=dtype,
                    tile=(TILE, TILE),
                    compression=compression,
                    photometric=role,
                    maxworkers=1,
                    metadata=metadata if not level else None,
                    subifds=len(sizes) - 1 if not level else None,
                    subfiletype=1 if level else 0,
                    extrasamples=[getattr(reader, "alpha_sample", 2) or 2] if info.composite and channels == 4 else None,
                )

    def convert_mrxs(
        self,
        source: Path,
        output: Path,
        cancel: Event,
        progress: Callable[[int, str], None],
        *,
        mode: str = "raw",
        level: int = 0,
        compression: str = "zstd",
        coordinates: SlideCoordinateSystem | None = None,
        skip_existing: bool = False,
    ) -> Path:
        """Stream native planes into independent gray TIFFs, or one pseudocolor RGB TIFF."""
        from tifffile import TiffWriter

        if skip_existing and output.exists():
            progress(100, "跳过已有目标")
            return output
        if mode not in {"raw", "color"} or compression not in {"zstd", "lzw"}:
            raise ValueError("MRXS 转换模式或压缩不受支持。")
        if (
            mode == "color"
            and output.suffix.casefold() not in {".tif", ".tiff"}
            or mode == "raw"
            and output.suffix.casefold() != ".channels"
        ):
            raise ValueError("分通道输出需为 .channels 目录，伪彩输出需为 .tiff 文件。")
        if output.exists() or source.resolve() == output.resolve():
            raise FileExistsError("输出已存在，不会覆盖。")
        if cancel.is_set():
            raise InterruptedError("已取消转换。")
        staging = Path(tempfile.mkdtemp(prefix=".mrxs-", dir=output.parent))
        files: list[Path] = []
        try:
            with open_slide(source) as reader:
                info = reader.info
                if not 0 <= level < len(info.sizes):
                    raise ValueError(f"切片没有第 {level} 层；最高层号为 {len(info.sizes) - 1}。")
                if mode == "raw" and info.composite:
                    raise ValueError("这份切片没有独立荧光平面，不能导出虚假通道；请选择复合 TIFF。")
                active = tuple(range(len(info.channels))) if mode == "raw" else (None,)
                control = opening_display(reader, best_fit=True) if mode == "color" else ()
                width, height = info.sizes[level]
                coords = coordinates or info.coordinates
                sx, sy = info.scales[level]
                res = (10_000 / coords.x_um / sx, 10_000 / coords.y_um / sy) if coords.calibrated else None
                total = (math.ceil(width / TILE) * math.ceil(height / TILE)) * len(active)
                done = 0

                def tiles(channel: int | None) -> Iterator[Pixels]:
                    nonlocal done
                    rgb = channel is None
                    for y in range(0, height, TILE):
                        for x in range(0, width, TILE):
                            if cancel.is_set():
                                raise InterruptedError("已取消转换。")
                            w, h = min(width - x, TILE), min(height - y, TILE)
                            if channel is not None and hasattr(reader, "read_plane"):
                                block = reader.read_plane(level, x, y, w, h, channel)
                            else:
                                raw = reader.read_region(level, x, y, w, h)
                                block = raw[:, :, channel] if channel is not None else compose(
                                    raw, info, control, invert=getattr(reader, "miniswhite", False)
                                )[..., :3]
                                if info.composite and raw.shape[-1] == 4:
                                    block = np.where(raw[..., 3, None] > 0, block, 0).astype(np.uint8)
                            tile = np.zeros((TILE, TILE, 3) if rgb else (TILE, TILE), dtype=np.uint8 if rgb else info.dtype)
                            tile[:h, :w] = block
                            done += 1
                            if done == 1 or done % max(1, total // 100) == 0:
                                progress(min(99, done * 100 // total), f"切片第 {level} 层：瓦片 {done}/{total}")
                            yield tile

                for channel in active:
                    name = info.channels[channel] if channel is not None else "Enhanced Color"
                    # The numerical prefix is unique even after sanitizing names.
                    safe = "".join(c if c.isalnum() or c in " _-" else "_" for c in name)[:64].strip()
                    path = staging / (f"{channel + 1:02d}_{safe}.tiff" if channel is not None else "composite.tiff")
                    files.append(path)
                    with TiffWriter(path, bigtiff=True) as writer:
                        writer.write(
                            tiles(channel),
                            shape=(height, width, 3) if channel is None else (height, width),
                            dtype=np.uint8 if channel is None else info.dtype,
                            tile=(TILE, TILE),
                            compression=compression,
                            maxworkers=1,
                            photometric="rgb" if channel is None else "minisblack",
                            resolution=res,
                            resolutionunit="CENTIMETER" if res else None,
                            metadata={"Channel": name, "SourceLevel": level, "DownsampleX": sx, "DownsampleY": sy},
                        )
            if cancel.is_set():
                raise InterruptedError("已取消转换。")
            if mode == "raw":
                if output.exists():
                    raise FileExistsError("输出已存在，不会覆盖。")
                staging.rename(output)
            else:
                _publish(files[0], output)
            progress(100, "转换完成")
            return output
        finally:
            if staging.is_dir():
                for file in files:
                    file.unlink(missing_ok=True)
                staging.rmdir()
