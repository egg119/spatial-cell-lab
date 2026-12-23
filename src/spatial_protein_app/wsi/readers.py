"""Bounded region readers. Coordinates at the API boundary are level-local pixels."""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Self
from xml.etree import ElementTree

import numpy as np
from numpy.typing import NDArray
from PIL import Image

Pixels = NDArray[Any]
MAX_DECODE_BYTES = 32 * 1024**2
TILE = 256


def positive(value: object) -> float | None:
    try:
        number = float(str(value))
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


@dataclass(frozen=True, slots=True)
class SlideCoordinateSystem:
    x_um: float = 1.0
    y_um: float = 1.0
    calibrated: bool = False

    def __post_init__(self) -> None:
        if positive(self.x_um) is None or positive(self.y_um) is None:
            raise ValueError('像素尺寸必须是有限正值。')

    def pixel_to_um(self, x: float, y: float) -> tuple[float, float]:
        return x * self.x_um, y * self.y_um

    def um_to_pixel(self, x: float, y: float) -> tuple[float, float]:
        return x / self.x_um, y / self.y_um

    def distance_um(self, dx: float, dy: float) -> float:
        return math.hypot(*self.pixel_to_um(dx, dy))


@dataclass(frozen=True, slots=True)
class SlideInfo:
    sizes: tuple[tuple[int, int], ...]
    scales: tuple[tuple[float, float], ...]
    coordinates: SlideCoordinateSystem
    objective: float | None
    channels: tuple[str, ...]
    composite: bool
    dtype: np.dtype[Any]
    conversion_recommended: bool = False
    significant_bits: int | None = None

    @property
    def white(self) -> int:
        return (1 << self.significant_bits) - 1 if self.significant_bits else int(np.iinfo(self.dtype).max)


class SlideReader:
    """Reads Y×X×C tiles; a lock serializes access and protects native close."""

    info: SlideInfo

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = RLock()
        self.closed = False

    def read_region(self, level: int, x: int, y: int, width: int, height: int) -> Pixels:
        with self.lock:
            if self.closed:
                raise ValueError('切片已关闭。')
            if not 0 <= level < len(self.info.sizes):
                raise ValueError('切片层级越界。')
            w, h = self.info.sizes[level]
            if min(x, y) < 0 or min(width, height) <= 0 or x + width > w or y + height > h:
                raise ValueError('瓦片范围越界。')
            if width * height * len(self.info.channels) * self.info.dtype.itemsize > MAX_DECODE_BYTES:
                raise ValueError('单次区域读取超过内存预算。')
            return self._read(level, x, y, width, height)

    def _check_plane(self, level: int, x: int, y: int, w: int, h: int, plane: int) -> None:
        if self.closed or not 0 <= level < len(self.info.sizes) or not 0 <= plane < len(self.info.channels):
            raise ValueError('切片已关闭，或层级/通道越界。')
        width, height = self.info.sizes[level]
        if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height or w*h*self.info.dtype.itemsize > MAX_DECODE_BYTES:
            raise ValueError('单通道区域越界或超过读取预算。')

    def read_tile(self, level: int, col: int, row: int) -> Pixels:
        x, y = col * TILE, row * TILE
        w, h = self.info.sizes[level]
        return self.read_region(level, x, y, min(TILE, w - x), min(TILE, h - y))

    def _read(self, level: int, x: int, y: int, w: int, h: int) -> Pixels:
        raise NotImplementedError

    def close(self) -> None:
        with self.lock:
            if not self.closed:
                self.closed = True
                self._close()

    def _close(self) -> None:
        pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


class OpenSlideReader(SlideReader):
    def __init__(self, path: Path) -> None:
        super().__init__(path)
        import openslide

        if path.suffix.casefold() == '.mrxs' and not (path.with_suffix('') / 'Slidedat.ini').is_file():
            raise ValueError('MRXS 需要保留同名数据目录及其中的 Slidedat.ini、索引和切片数据。')
        self._slide = openslide.OpenSlide(path)
        try:
            self._slide.set_cache(openslide.OpenSlideCache(24 * 1024**2))
            self._properties = dict(self._slide.properties)
            props = self._properties
            mx, my = (positive(props.get(f'openslide.mpp-{axis}')) for axis in 'xy')
            coords = SlideCoordinateSystem(mx, my, True) if mx and my else SlideCoordinateSystem()
            sizes = tuple(self._slide.level_dimensions)
            self._exported = 'mirax.GENERAL.SPCA_WIDTH' in props
            if self._exported:
                width, height = (int(props['mirax.GENERAL.SPCA_'+axis]) for axis in ('WIDTH','HEIGHT'))
                if not (0 < width <= sizes[0][0] and 0 < height <= sizes[0][1]):
                    raise ValueError('导出尺寸与 MRXS 网格不一致。')
                sizes = tuple((math.ceil(width/s),math.ceil(height/s)) for s in self._slide.level_downsamples)
                if props.get('mirax.GENERAL.SPCA_CALIBRATED') == '0':
                    coords = SlideCoordinateSystem()
            self.info = SlideInfo(sizes, tuple((s, s) for s in self._slide.level_downsamples),
                                  coords, positive(props.get('openslide.objective-power')), ('R', 'G', 'B', 'A'),
                                  True, np.dtype('uint8'))
        except BaseException:
            self._slide.close()
            raise

    def _read(self, level: int, x: int, y: int, w: int, h: int) -> Pixels:
        sx, sy = self.info.scales[level]
        pixels = np.array(self._slide.read_region((round(x * sx), round(y * sy)), level, (w, h)))
        if self._exported:
            pixels[pixels[...,3] == 0] = 255
        return pixels

    def _close(self) -> None:
        self._slide.close()

    def scan_properties(self) -> dict[str, str]:
        return self._properties.copy()


def _ome_metadata(xml: str | None, index: int) -> tuple[SlideCoordinateSystem | None, tuple[str, ...], int | None, tuple[str | None, ...]]:
    if not xml or len(xml) > 4_000_000 or '<!DOCTYPE' in xml.upper():
        return None, (), None, ()
    try:
        root = ElementTree.fromstring(xml)
        images = [e for e in root if e.tag.rsplit('}', 1)[-1] == 'Image']
        px = next(e for e in images[index] if e.tag.rsplit('}', 1)[-1] == 'Pixels')
    except (ElementTree.ParseError, IndexError, StopIteration):
        return None, (), None, ()
    scale = {'µm': 1., 'μm': 1., 'um': 1., 'nm': .001, 'mm': 1000., 'cm': 10_000., 'm': 1_000_000.}
    x, y = (positive(px.get(f'PhysicalSize{axis}')) for axis in 'XY')
    ux, uy = (scale.get(px.get(f'PhysicalSize{axis}Unit', 'µm')) for axis in 'XY')
    coords = SlideCoordinateSystem(x * ux, y * uy, True) if x and y and ux and uy else None
    names = tuple(e.get('Name', '') for e in px if e.tag.rsplit('}', 1)[-1] == 'Channel')
    colors: list[str | None] = []
    for channel in px:
        if channel.tag.rsplit('}',1)[-1]=='Channel':
            try:
                value = int(channel.get('Color',''))
                rgb = (value >> 8) & 0xffffff
                colors.append(f'#{rgb:06X}' if rgb else None)
            except ValueError:
                colors.append(None)
    bits = px.get('SignificantBits', '')
    return coords, names, int(bits) if bits.isascii() and bits.isdigit() and len(bits) <= 2 else None, tuple(colors)


def _resolution(page: Any) -> SlideCoordinateSystem:
    unit = int(page.tags['ResolutionUnit'].value) if 'ResolutionUnit' in page.tags else 1
    factor = {2: 25_400.0, 3: 10_000.0}.get(unit)
    if factor:
        values = []
        for axis in 'XY':
            tag = page.tags.get(f'{axis}Resolution')
            n, d = tag.value if tag else (0, 0)
            if n <= 0 or d <= 0:
                return SlideCoordinateSystem()
            values.append(factor * d / n)
        return SlideCoordinateSystem(values[0], values[1], True)
    return SlideCoordinateSystem()


class TiffPyramidReader(SlideReader):
    """Supports uint8/uint16 YX, CYX, YXS and matching generic page stacks.

    Uncompressed contiguous strips are memory mapped. Other inputs are indexed
    by the native TIFF chunks; oversized compressed strips are rejected before decode.
    """

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        import tifffile

        self._tiff = tifffile.TiffFile(path)
        self._stores: dict[int, tuple[Any, Any]] = {}
        self._mapped: dict[int, Any] = {}
        self._chunks: OrderedDict[tuple[int, int, int, int | None], Pixels] = OrderedDict()
        self._chunk_bytes = 0
        try:
            series = self._tiff.series[0]
            self.series_count = len(self._tiff.series)
            self._levels = tuple(series.levels)
            page = series.keyframe
            axes = series.axes
            if axes not in {'YX', 'CYX', 'QYX', 'IYX', 'YXS', 'SYX'}:
                raise ValueError(f'不支持 TIFF 轴 {axes}；请导出单 Z、单时间点的平面或通道栈。')
            self._axes = axes
            composite = 'S' in axes and int(page.photometric) in (2, 6)
            if 'S' in axes and not composite:
                raise ValueError('不明确的 TIFF Samples 轴；请使用标明通道的 OME-TIFF。')
            if 'Orientation' in page.tags and int(page.tags['Orientation'].value) != 1:
                raise ValueError('TIFF Orientation 非 TopLeft，请先导出统一方向的切片。')
            dtype = np.dtype(series.dtype)
            if dtype.kind != 'u' or dtype.itemsize not in (1, 2):
                raise ValueError('切片仅支持无符号 8/16 位。')
            count = 1 if axes == 'YX' else int(series.shape[-1] if axes == 'YXS' else series.shape[0])
            if not 1 <= count <= 32 or composite and count not in (3, 4):
                raise ValueError('独立通道数须为 1–32，RGB(A) 需要 3 或 4 个分量。')
            self.miniswhite = int(page.photometric) == 0
            self.alpha_sample = int(page.extrasamples[0]) if composite and count == 4 and page.extrasamples else None
            sizes = tuple((int(s.shape[s.axes.index('X')]), int(s.shape[s.axes.index('Y')])) for s in self._levels)
            x0, y0 = sizes[0]
            pyramid = len(sizes) > 1
            coords, names, bits, colors = _ome_metadata(self._tiff.ome_metadata, 0)
            if not composite and len(colors)==count and any(colors):
                self.channel_colors = colors
                self.prefer_scanner_colors = True
            if composite:
                names = ('R', 'G', 'B', 'A')[:count]
            else:
                names = tuple((names[i] if i < len(names) else '') or f'通道 {i+1}' for i in range(count))
            for i, s in enumerate(self._levels):
                if s.axes != axes:
                    raise ValueError('TIFF 不同层级的轴不一致。')
                components = 1 if axes == 'YX' else s.shape[-1] if axes == 'YXS' else s.shape[0]
                if np.dtype(s.dtype) != dtype or components != count:
                    raise ValueError('TIFF 不同层级的位深或通道数不一致。')
                if s.dataoffset is not None:
                    try:
                        self._mapped[i] = tifffile.memmap(path, series=0, level=i, mode='r')
                    except (ValueError, OSError):
                        pass
                if i not in self._mapped:
                    p = s.keyframe
                    rows = p.tilelength if p.is_tiled else p.rowsperstrip
                    cols = p.tilewidth if p.is_tiled else p.imagewidth
                    planes = p.samplesperpixel if int(p.planarconfig) == 1 else 1
                    if rows * cols * planes * dtype.itemsize > MAX_DECODE_BYTES or max(p.databytecounts, default=0) > MAX_DECODE_BYTES:
                        raise ValueError('压缩 TIFF 单块过大，无法有界解码；请用外部工具先导出分块 TIFF。') from None
            self._native_sizes = sizes
            # Plain images get virtual coarse levels; each output region samples
            # only the native data blocks it actually needs, never a full image.
            virtual = [sizes[0]]
            while not pyramid and max(virtual[-1]) > TILE:
                w, h = virtual[-1]
                virtual.append(((w + 1)//2, (h + 1)//2))
            if not pyramid:
                sizes = tuple(virtual)
            scales = tuple((float(2**i),float(2**i)) if (w,h) == (math.ceil(x0/2**i),math.ceil(y0/2**i))
                           else (x0/w,y0/h) for i,(w,h) in enumerate(sizes))
            width_bits = int(page.bitspersample)
            effective_bits = bits if bits and 0 < bits <= width_bits else width_bits
            self.info = SlideInfo(sizes, scales, coords or _resolution(page), None, names, composite, dtype,
                                  not pyramid and (path.stat().st_size > 200_000_000 or x0 * y0 > 50_000_000),
                                  effective_bits if not composite else None)
        except BaseException:
            self.close()
            raise

    def _array(self, native: int) -> Any:
        if native in self._mapped:
            return self._mapped[native]
        if native not in self._stores:
            import zarr

            store = self._tiff.series[0].aszarr(level=native, maxworkers=1)
            try:
                arr = zarr.open(store, mode='r')
            except BaseException:
                store.close()
                raise
            self._stores[native] = (store, arr)
        return self._stores[native][1]

    def _block(self, arr: Any, xs: slice, ys: slice, channel: int | None) -> Pixels:
        axes = self._axes
        if axes == 'YX':
            return np.asarray(arr[ys, xs])[..., None]
        if axes == 'YXS':
            return np.asarray(arr[ys, xs, :] if channel is None else arr[ys, xs, channel:channel+1])
        return np.moveaxis(np.asarray(arr[:, ys, xs] if channel is None else arr[channel:channel+1, ys, xs]), 0, -1)

    def sampled(self, x: int, y: int, w: int, h: int, step: int, channel: int | None = None,
                native: int = 0) -> Pixels:
        """Boundedly sample base or native pixels; one Zarr spatial chunk at a time."""
        with self.lock:
            if self.closed:
                raise ValueError('切片已关闭。')
            arr = self._array(native)
            if native in self._mapped:
                return self._block(arr, slice(x, x+w*step, step), slice(y, y+h*step, step), channel).copy()
            count = len(self.info.channels) if channel is None else 1
            result = np.empty((h, w, count), dtype=self.info.dtype)
            chunk_x = arr.chunks[self._axes.index('X')]
            chunk_y = arr.chunks[self._axes.index('Y')]
            oy = 0
            while oy < h:
                sy = y + oy*step
                ey = min(h, oy+1+(chunk_y-1-sy % chunk_y)//step)
                ox = 0
                while ox < w:
                    sx = x + ox*step
                    ex = min(w, ox+1+(chunk_x-1-sx % chunk_x)//step)
                    # Zarr decodes the entire native chunk even for a small slice.
                    # Cache interleaved samples together and planar channels separately.
                    cx, cy = sx - sx % chunk_x, sy - sy % chunk_y
                    plane = None if self._axes == 'YXS' else channel
                    key = (native, cx, cy, plane)
                    block = self._chunks.get(key)
                    if block is None:
                        block = self._block(arr, slice(cx, cx+chunk_x), slice(cy, cy+chunk_y), plane)
                        if block.nbytes <= MAX_DECODE_BYTES:
                            while self._chunk_bytes + block.nbytes > MAX_DECODE_BYTES:
                                self._chunk_bytes -= self._chunks.popitem(last=False)[1].nbytes
                            self._chunks[key] = block
                            self._chunk_bytes += block.nbytes
                    else:
                        self._chunks.move_to_end(key)
                    if self._axes == 'YXS' and channel is not None:
                        block = block[..., channel:channel+1]
                    result[oy:ey, ox:ex] = block[sy-cy::step, sx-cx::step][:ey-oy, :ex-ox]
                    ox = ex
                oy = ey
            return result

    def _read(self, level: int, x: int, y: int, w: int, h: int) -> Pixels:
        native = level if level < len(self._native_sizes) else 0
        step = 1 if level == native else 2**level
        if self._axes in {'CYX', 'QYX', 'IYX', 'SYX'} and native not in self._mapped:
            planes = [self.sampled(x*step, y*step, w, h, step, c, native) for c in range(len(self.info.channels))]
            return np.concatenate(planes, axis=-1)
        return self.sampled(x*step, y*step, w, h, step, native=native)

    def read_plane(self, level: int, x: int, y: int, w: int, h: int, plane: int, *, native: bool = False) -> Pixels:
        with self.lock:
            self._check_plane(level, x, y, w, h, plane)
            if native and level >= len(self._native_sizes):
                raise ValueError('TIFF 没有该原生层级。')
            index = level if level < len(self._native_sizes) else 0
            step = 1 if index == level else 2**level
            return self.sampled(x*step, y*step, w, h, step, plane, index)[..., 0]

    def _close(self) -> None:
        self._chunks.clear()
        self._chunk_bytes = 0
        for store, _ in self._stores.values():
            store.close()
        self._stores.clear()
        for mm in self._mapped.values():
            if mm._mmap is not None:
                mm._mmap.close()
        self._mapped.clear()
        self._tiff.close()


class RasterReader(SlideReader):
    """PNG/JPEG do not have random-access pyramids: cap their decode size."""

    def __init__(self, path: Path, *, preserve: bool = False) -> None:
        super().__init__(path)
        with Image.open(path) as image:
            w, h = image.size
            if w * h * 4 > MAX_DECODE_BYTES:
                raise ValueError('PNG/JPEG 超过有界解码预算，请先导出分块 TIFF。')
            sample = image.mode
            gray = preserve and (sample in {'1','L','I','I;16','I;16L','I;16B'})
            if gray:
                data = np.array(image)
                dtype = np.uint16 if sample.startswith('I') else np.uint8
                self._pixels = ((data*255) if sample == '1' else data).astype(dtype)[...,None]
            else:
                rgb = preserve and sample in {'RGB','CMYK','YCbCr'}
                self._pixels = np.array(image.convert('RGB' if rgb else 'RGBA'))
        channels = ('通道 1',) if gray else ('R','G','B','A')[:self._pixels.shape[-1]]
        self.miniswhite = False
        self.alpha_sample = 2 if len(channels) == 4 else None
        sizes = [(w, h)]
        while max(sizes[-1]) > TILE:
            a, b = sizes[-1]
            sizes.append(((a+1)//2, (b+1)//2))
        self.info = SlideInfo(tuple(sizes), tuple((float(2**i), float(2**i)) for i in range(len(sizes))),
                              SlideCoordinateSystem(), None, channels, not gray, self._pixels.dtype)

    def sampled(self, x: int, y: int, w: int, h: int, step: int, channel: int | None = None) -> Pixels:
        with self.lock:
            if self.closed:
                raise ValueError('切片已关闭。')
            span = self._pixels[y:y+h*step:step,x:x+w*step:step]
            return (span if channel is None else span[...,channel:channel+1]).copy()

    def _close(self) -> None:
        del self._pixels

    def _read(self, level: int, x: int, y: int, w: int, h: int) -> Pixels:
        s = 2**level
        return self.sampled(x*s, y*s, w, h, s)


def open_slide(path: Path) -> SlideReader:
    suffix = path.suffix.casefold()
    if suffix == '.mrxs':
        from spatial_protein_app.wsi.mrxs_reader import MrxsCompositeOnly, MrxsMultichannelReader

        try:
            return MrxsMultichannelReader(path)
        except MrxsCompositeOnly:
            return OpenSlideReader(path)
    if suffix == '.svs':
        from spatial_protein_app.wsi.svs_fl_reader import NotFluorescenceSvs, SvsFluorescenceReader

        try:
            return SvsFluorescenceReader(path)
        except NotFluorescenceSvs:
            return OpenSlideReader(path)
    if suffix == '.ndpi':
        return OpenSlideReader(path)
    if suffix == '.kfb':
        raise ValueError('.kfb 为江丰私有格式，请先用扫描仪配套工具转换为 SVS/TIFF/MRXS 后导入。')
    if suffix in {'.tif', '.tiff', '.qptiff'}:
        return TiffPyramidReader(path)
    if suffix in {'.png', '.jpg', '.jpeg'}:
        return RasterReader(path)
    raise ValueError(f'暂不支持切片格式 {suffix}。')
