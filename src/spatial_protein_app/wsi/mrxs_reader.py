"""Read aligned fluorescence MIRAX bundles without flattening their filter groups.

Index pages follow the public OpenSlide MIRAX format description. The grouped
pyramid layout and BGR storage slots are validated for the scanner profile here;
this is not a general reader for overlapping, focus-stack or other variants.
"""

from __future__ import annotations

import configparser
import math
import re
import struct
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image

from spatial_protein_app.wsi.readers import MAX_DECODE_BYTES, Pixels, SlideCoordinateSystem, SlideInfo, SlideReader, positive

MAX_HANDLES = 8
MAX_TILE_BYTES = 16 * 1024**2
MAX_INDEX = 16 * 1024**2
MAX_RECORDS = 400_000
MAX_ENCODED_TILE = 4 * 1024**2
HEADER = struct.Struct('<II')
RECORD = struct.Struct('<IIII')


class MrxsCompositeOnly(ValueError):
    """No independent fluorescence filters are declared."""


@dataclass(frozen=True, slots=True)
class FilterPlane:
    name: str
    group: int
    component: int
    color: str | None
    gamma: float | None
    display: tuple[int, float, int] | None = None


def legacy_color_adjust(brightness: str | None, contrast: str | None, gamma: str | None) -> tuple[int, float, int] | None:
    """Decode the legacy 8-bit settings, calibrated against CaseViewer 2.4.

    INI brightness is an integer shift in input codes. Contrast controls
    the interval about the 127.5-code midpoint. The stored gamma uses the
    old 2-G convention, not the visible control's reciprocal exponent.
    Endpoints use empirical code quantization (see the compatibility report).
    Unknown/partial encodings must not be applied as if they were a LUT.
    """
    try:
        shift, contrast_code = int(brightness or ''), int(contrast or '')
        stored = float(gamma or '')
    except ValueError:
        return None
    if not (-255 <= shift <= 255 and 0 <= contrast_code <= 100 and 0 < stored <= 1.95):
        return None
    g = round(2. - stored,2)
    if g < .05:
        return None
    gain = 1. + contrast_code / 32.125
    middle = 127.5 - shift
    black = max(0,min(255,math.floor(middle - 127.5/gain + .5)))
    white = max(0,min(255,math.floor(middle + (127.5 - (g-1))/gain + .5)))
    return (black,g,white) if black < white else None


@dataclass(frozen=True, slots=True)
class Location:
    file: int
    offset: int
    length: int


def _limited_read(path: Path, limit: int) -> bytes:
    with path.open('rb') as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f'MRXS {path.name} 超过读取预算。')
    return data


def _member(root: Path, name: str) -> Path:
    # Scanner members are literal leaf names, never arbitrary links or paths.
    if not name or name in {'.', '..'} or any(c in name for c in '/\\:'):
        raise ValueError('MRXS 索引或数据文件名无效。')
    path = root / name
    if path.resolve().parent != root or not path.is_file():
        raise ValueError(f'MRXS 同名目录中找不到可用成员：{name}')
    return path


def _pages(index: bytes, slot: int, stop: int, max_page: int) -> Iterator[tuple[int, int, int, int]]:
    if not 0 <= slot <= stop - 4:
        raise ValueError('MRXS 索引槽位越界。')
    head = struct.unpack_from('<I', index, slot)[0]
    if not 0 < head <= stop - HEADER.size:
        raise ValueError('MRXS 索引根指针越界。')
    count, page = HEADER.unpack_from(index, head)
    if count != 0:
        raise ValueError('MRXS 索引首记录格式不受支持。')
    seen: set[int] = {head}
    while page:
        if page in seen or not 0 < page <= stop - HEADER.size:
            raise ValueError('MRXS 瓦片索引含循环或越界指针。')
        seen.add(page)
        count, following = HEADER.unpack_from(index, page)
        start = page + HEADER.size
        end = start + count * RECORD.size
        if not 0 < count <= max_page or end > stop:
            raise ValueError('MRXS 瓦片索引页长度无效。')
        yield from RECORD.iter_unpack(memoryview(index)[start:end])
        page = following


def _planes(ini: configparser.ConfigParser, hier: configparser.SectionProxy) -> tuple[FilterPlane, ...]:
    count = int(hier.get('hier_2_count', '0'))
    if hier.get('hier_2_name') != 'Slide filter level' or not 1 <= count <= 12:
        raise ValueError('不支持此 MRXS 荧光滤镜索引布局。')
    result = []
    for i in range(count):
        entry = ini[hier[f'hier_2_val_{i}_section']]
        group = re.fullmatch(r'FilterLevel_([0-3])', entry['data_in_this_filter_level'])
        slot = int(entry['storing_channel_number'])
        if (group is None or slot not in (0, 1, 2) or float(entry.get('xdiff', '0')) or float(entry.get('ydiff', '0'))
                or int(entry.get('zstack_step_count', '0')) or int(entry.get('extended_step_count', '1')) != 1):
            raise ValueError('不支持此 MRXS 荧光分组、焦层或通道偏移。')
        name = entry['filter_name'].replace('（', ' (').replace('）', ')').strip()
        if not name or len(name) > 100:
            raise ValueError('MRXS 通道标签无效。')
        rgb = tuple(int(entry.get('modified_color_'+key,entry.get('color_'+key,'-1'))) for key in 'rgb')
        color = '#' + ''.join(f'{v:02X}' for v in rgb) if all(0 <= v <= 255 for v in rgb) and any(rgb) else None
        # The scanner numbers the slots in BGR order, independently per group.
        settings = legacy_color_adjust(entry.get('brightness'),entry.get('contrast'),entry.get('gamma'))
        result.append(FilterPlane(name,int(group[1]),2-slot,color,positive(entry.get('gamma')),settings))
    keys = {(p.group, p.component) for p in result}
    if len(keys) != count or len({p.name.casefold() for p in result}) != count or 0 not in {p.group for p in result}:
        raise ValueError('MRXS 滤镜槽位或通道标签不唯一。')
    return tuple(result)


class MrxsMultichannelReader(SlideReader):
    """Sparse index + block decode, returning independently addressable H×W×C planes."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        root = path.with_suffix('').resolve()
        ini = configparser.ConfigParser(interpolation=None, strict=False)
        try:
            ini.read_string(_limited_read(_member(root, 'Slidedat.ini'), 1024**2).decode('utf-8-sig', errors='replace'))
            general, hier = ini['GENERAL'], ini['HIERARCHICAL']
            self._scan_summary = {k:v for k,v in general.items() if any(
                name in k for name in ('slide_type','objective','camera','scanner','version','magnification'))}
            slide_type = general.get('slide_type', '').upper()
            if slide_type != 'SLIDE_TYPE_FLUORESCENCE':
                if ('FLUORESCENCE' in slide_type or
                        (hier.get('hier_2_name') == 'Slide filter level' and int(hier.get('hier_2_count', '0')) > 1)):
                    raise ValueError('此 MRXS 声明了滤镜但其扫描类型未识别；不会拆分复合图。')
                raise MrxsCompositeOnly('该 MRXS 没有独立荧光平面。')
            self.planes = _planes(ini, hier)
            self.channel_colors = tuple(p.color for p in self.planes)
            self.channel_gammas = tuple(p.gamma for p in self.planes)
            self.channel_adjustments = tuple(p.display for p in self.planes)
            self.slide_id = general['slide_id']
            self._grid_x = gx = int(general['imagenumber_x'])
            gy = int(general['imagenumber_y'])
            levels = int(hier['hier_0_count'])
            if (hier['hier_0_name'] != 'Slide zoom level' or hier['hier_1_name'] != 'Slide zoom mask level2'
                    or general.get('cameraimagedivisionsperside') != '1' or not 1 <= levels <= 16
                    or not 1 <= gx * gy <= 10_000_000 or min(gx, gy) <= 0
                    or int(hier.get('hier_3_count', '1')) != 1):
                raise ValueError('仅支持单焦层、无重叠的规则网格 MRXS 荧光布局。')
            zoom = [ini[hier[f'hier_0_val_{i}_section']] for i in range(levels)]
            tw, th = (int(zoom[0][f'digitizer_{axis}']) for axis in ('width', 'height'))
            self._tile_w, self._tile_h = tw, th
            if not 1 <= min(tw, th) <= max(tw, th) <= 1024:
                raise ValueError('MRXS 原生瓦片尺寸超过预算。')
            for i, descriptor in enumerate(zoom):
                if (any(float(descriptor[k]) for k in ('overlap_x', 'overlap_y'))
                        or int(descriptor['image_concat_factor']) != int(i > 0)
                        or (int(descriptor['digitizer_width']), int(descriptor['digitizer_height'])) != (tw, th)):
                    raise ValueError('MRXS 金字塔包含未支持的重叠、拼接或变尺寸瓦片。')
            mx, my = (positive(zoom[0].get(f'micrometer_per_pixel_{axis}')) for axis in 'xy')
            if mx is None or my is None:
                raise ValueError('MRXS 缺少有效物理像素尺寸。')
            sizes = tuple((gx * tw // (2**i), gy * th // (2**i)) for i in range(levels))
            self.prefer_scanner_colors = 'spca_width' in general
            if 'spca_width' in general:
                width,height=int(general['spca_width']),int(general['spca_height'])
                if not ((gx-1)*tw < width <= gx*tw and (gy-1)*th < height <= gy*th):
                    raise ValueError('MRXS 原始尺寸不符合网格。')
                sizes=tuple(((width-1)//2**i+1,(height-1)//2**i+1) for i in range(levels))
            if min(sizes[-1]) <= 0:
                raise ValueError('MRXS 粗层尺寸无效。')
            self.info = SlideInfo(sizes, tuple((float(2**i),float(2**i)) for i in range(levels)),
                                  SlideCoordinateSystem(mx,my,general.get('spca_calibrated')!='0'),
                                  positive(general.get('objective_magnification')),
                                  tuple(p.name for p in self.planes), False, np.dtype(np.uint8))
            self._formats = tuple(d['image_format'].upper() for d in zoom)
            if not set(self._formats) <= {'JPEG', 'PNG', 'BMP'}:
                raise ValueError('MRXS 瓦片压缩格式不受支持。')
            section = ini['DATAFILE']
            size = int(section['file_count'])
            if not 1 <= size <= 1024:
                raise ValueError('MRXS 文件数超出预算。')
            self._files = tuple(_member(root, section[f'file_{i}']) for i in range(size))
            lengths = tuple(p.stat().st_size for p in self._files)
            index = _limited_read(_member(root, hier['indexfile']), MAX_INDEX)
            marker = b'01.02' + general['slide_id'].encode('ascii')
            if not index.startswith(marker) or len(index) < len(marker) + HEADER.size:
                raise ValueError('MRXS 索引版本或切片 ID 不匹配。')
            first, stop = HEADER.unpack_from(index, len(marker))
            if not len(marker) + HEADER.size <= first < stop <= len(index):
                raise ValueError('MRXS 主索引边界无效。')
            self._indexes: dict[tuple[int, int], dict[int, Location]] = {}
            count = 0
            for level in range(levels):
                for group in sorted({plane.group for plane in self.planes}):
                    # Each filter group spans both zoom and mask pyramids. Only the
                    # original SPCA writer packed group 2 directly after group 1.
                    slot = 2 * levels * group + level
                    if group == 2 and 'spca_width' in general and hier.get('hier_1_val_1') == 'ZoomMaskLevel':
                        slot = 3 * levels + level
                    records: dict[int, Location] = {}
                    for key, offset, length, file in _pages(index, first + 4*slot, stop, min(gx * gy, MAX_RECORDS)):
                        y, x = divmod(key, gx)
                        if (file >= len(lengths) or not 0 < length <= MAX_ENCODED_TILE or offset + length > lengths[file]
                                or y >= gy or x % (2**level) or y % (2**level) or key in records):
                            raise ValueError('MRXS 索引含无效瓦片记录。')
                        records[key] = Location(file, offset, length)
                        count += 1
                        if count > MAX_RECORDS:
                            raise ValueError('MRXS 瓦片索引超过内存预算。')
                    if (not records and general.get('spca_sparse') != '1') or (group and records.keys() != self._indexes[level, 0].keys()):
                        raise ValueError('MRXS 两组荧光的瓦片坐标不一致；不会填造通道。')
                    self._indexes[level, group] = records
            self._handles: OrderedDict[int, BinaryIO] = OrderedDict()
            self._tiles: OrderedDict[tuple[int, Location], Pixels] = OrderedDict()
            self._bytes = 0
            tiles = self._indexes[0, 0]
            if not tiles:
                self.content_bounds = (0,0,*sizes[0])
                return
            x0, x1 = min(k % gx for k in tiles), max(k % gx for k in tiles) + 1
            y0, y1 = min(k // gx for k in tiles), max(k // gx for k in tiles) + 1
            self.content_bounds = (x0*tw, y0*th, min(sizes[0][0], x1*tw)-x0*tw, min(sizes[0][1], y1*th)-y0*th)
        except (configparser.Error, KeyError, struct.error, UnicodeError) as error:
            raise ValueError('MRXS 荧光元数据或索引不完整。') from error

    def scan_properties(self) -> dict[str, str]:
        return self._scan_summary.copy()

    def _decode(self, loc: Location, level: int) -> Pixels:
        # Both read entry points hold self.lock across seek, decode and cache eviction.
        key = (level, loc)
        if key in self._tiles:
            self._tiles.move_to_end(key)
            return self._tiles[key]
        if loc.file not in self._handles:
            if len(self._handles) >= MAX_HANDLES:
                self._handles.popitem(last=False)[1].close()
            self._handles[loc.file] = self._files[loc.file].open('rb')
        self._handles.move_to_end(loc.file)
        stream = self._handles[loc.file]
        stream.seek(loc.offset)
        encoded = stream.read(loc.length)
        try:
            with Image.open(BytesIO(encoded), formats=(self._formats[level],)) as tile:
                if (len(encoded) != loc.length or tile.size != (self._tile_w,self._tile_h) or tile.mode != 'RGB'
                        or tile.format == 'JPEG' and tile.info.get('adobe_transform') != 0):
                    raise ValueError('MRXS 瓦片并非已核实的独立 BGR 槽位编码。')
                data = np.array(tile)
                while self._tiles and self._bytes + data.nbytes > MAX_TILE_BYTES:
                    self._bytes -= self._tiles.popitem(last=False)[1].nbytes
                if data.nbytes <= MAX_TILE_BYTES:
                    self._tiles[key] = data
                    self._bytes += data.nbytes
                return data
        except OSError as error:
            raise ValueError('无法解码 MRXS 荧光瓦片。') from error

    def _read(self, level: int, x: int, y: int, w: int, h: int) -> Pixels:
        return self._read_planes(level, x, y, w, h, self.planes)

    def read_plane(self, level: int, x: int, y: int, w: int, h: int, plane: int) -> Pixels:
        """Read a single scalar plane without opening the other group's bytes."""
        with self.lock:
            if self.closed or not 0 <= level < len(self.info.sizes) or not 0 <= plane < len(self.planes):
                raise ValueError('MRXS 切片已关闭，或层级/通道越界。')
            width, height = self.info.sizes[level]
            if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height or w*h > MAX_DECODE_BYTES:
                raise ValueError('MRXS 单通道区域越界或超过读取预算。')
            return self._read_planes(level, x, y, w, h, (self.planes[plane],))[..., 0]

    def _read_planes(self, level: int, x: int, y: int, w: int, h: int, planes: tuple[FilterPlane, ...]) -> Pixels:
        output = np.zeros((h,w,len(planes)), dtype=np.uint8)
        tw,th,step = self._tile_w,self._tile_h,2**level
        for row in range(y//th, math.ceil((y+h)/th)):
            iy, ey = max(y, row*th), min(y+h, (row+1)*th)
            for col in range(x//tw, math.ceil((x+w)/tw)):
                ix, ex = max(x, col*tw), min(x+w, (col+1)*tw)
                key = (row*self._grid_x + col)*step
                loaded: dict[int, Pixels] = {}
                for c, plane in enumerate(planes):
                    loc = self._indexes[level, plane.group].get(key)
                    if loc is not None:
                        if plane.group not in loaded:
                            loaded[plane.group] = self._decode(loc, level)
                        block = loaded[plane.group]
                        output[iy-y:ey-y,ix-x:ex-x,c] = block[iy-row*th:ey-row*th,ix-col*tw:ex-col*tw,plane.component]
        return output

    def _close(self) -> None:
        self._indexes.clear()
        self._tiles.clear()
        self._bytes = 0
        while self._handles:
            self._handles.popitem()[1].close()
