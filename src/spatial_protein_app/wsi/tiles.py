"""Display-only tile composition and byte-bounded LRU."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import lru_cache
from math import log2
from typing import Generic, TypeVar

import numpy as np
from scipy import ndimage

from spatial_protein_app.wsi.readers import TILE, Pixels, SlideInfo, SlideReader

K = TypeVar('K')
PALETTE = ('#0048FF', '#00C800', '#EE1C25', '#FFD400', '#00D8E8', '#F155E7', '#FFA548', '#FFFFFF')
KNOWN = dict(zip(('DAPI','FITC','CY3','CY5','SPAQUA'), PALETTE, strict=False))


def color_for(name: str, index: int, scanner_color: str | None = None) -> str:
    label = name.upper().split('(')[0].split('（')[0].strip()
    return KNOWN.get(label, scanner_color or PALETTE[index % len(PALETTE)])


@dataclass(frozen=True, slots=True)
class ChannelDisplay:
    enabled: bool = True
    brightness: int = 100
    contrast: int = 100
    low: float = 0.
    high: float = 1.
    gamma: float = 1.
    color: str | None = None


def initial_display(reader: SlideReader) -> tuple[ChannelDisplay, ...]:
    """Identity intensity transfer; never inspect pixels or stretch on open."""
    if reader.info.composite:
        return (ChannelDisplay(),)
    colors = getattr(reader, 'channel_colors', (None,) * len(reader.info.channels))
    prefer_scanner = getattr(reader, 'prefer_scanner_colors', False)
    return tuple(ChannelDisplay(color=(colors[i] if prefer_scanner and colors[i] else color_for(name,i,colors[i])))
                 for i,name in enumerate(reader.info.channels))


def opening_display(reader: SlideReader, *, embedded: bool = True, best_fit: bool = False) -> tuple[ChannelDisplay, ...]:
    """Prefer valid embedded settings, then the opted-in tissue-aware fallback."""
    neutral = initial_display(reader)
    saved = getattr(reader, 'channel_adjustments', ()) if embedded else ()
    entries = [saved[i] if i < len(saved) else None for i in range(len(neutral))]
    fallback = automatic_display(reader) if best_fit and any(v is None for v in entries) else neutral
    ceiling = reader.info.white
    colors = getattr(reader,'channel_colors',(None,) * len(neutral))
    return tuple(replace(n,low=v[0]/ceiling,gamma=v[1],high=v[2]/ceiling,color=colors[i] or n.color)
                 if v is not None else fallback[i] for i,(n,v) in enumerate(zip(neutral,entries,strict=True)))


def thumbnail_samples(reader: SlideReader) -> tuple[Pixels, ...]:
    """Bounded systematic windows from a representative low-resolution level."""
    info = reader.info
    overview = getattr(reader, 'sampled_overview', None)
    if overview is not None:
        return (overview().reshape(-1, len(info.channels)),)
    native_bounds = getattr(reader, 'content_bounds', None)
    x, y, w, h = native_bounds or (0, 0, *info.sizes[0])
    target = log2(max(1., max(w,h)/1800))
    level = min(range(len(info.scales)),key=lambda i: abs(log2(max(info.scales[i]))-target))
    width, height = info.sizes[level]
    sx, sy = info.scales[level]
    x0, y0 = min(width - 1, int(x/sx)), min(height - 1, int(y/sy))
    w, h = min(width-x0, max(1, int(w/sx + 1))), min(height-y0, max(1, int(h/sy + 1)))
    # A non-pyramidal TIFF still reads only a small set of bounded windows.
    step = min(192, max(32, 960 // max(1, len(info.channels))))
    ww, hh = min(step, w), min(step, h)
    fractions = (.18,.5,.82) if native_bounds else (0.,.5,1.)

    def starts(origin: int, extent: int, window: int) -> list[int]:
        return sorted({max(origin, min(origin+extent-window, int(origin+f*extent-window/2))) for f in fractions})

    samples = tuple(
        reader.read_region(level,i,j,ww,hh)[::2, ::2].reshape(-1,len(info.channels))
        for i in starts(x0,w,ww) for j in starts(y0,h,hh)
    )
    if getattr(reader,'miniswhite',False):
        return tuple(info.white - np.minimum(info.white,s) for s in samples)
    return samples


def tissue_levels(samples: Pixels, ceiling: int) -> tuple[int, int]:
    """Reject glass, find the low-intensity mode's right shoulder and robust white."""
    # In normalized detector units, exclude at most the first ~2 8-bit codes.
    glass = round(2*ceiling/255)
    signal = np.clip(samples[samples > glass],0,ceiling)
    if len(signal) < 32:
        return 0,ceiling
    low, upper_band, shoulder_limit, high = (float(v) for v in np.percentile(signal,(1,65,90,99.8)))
    if high-low < max(2,4*ceiling/255):
        return 0,ceiling
    unit = max(1,(ceiling+1)//512)
    counts = np.bincount(np.asarray(signal//unit,dtype=np.intp),minlength=ceiling//unit+1)
    smoothed = np.convolve(counts,[1,2,3,2,1],mode='same')
    start = min(len(counts)-1,(glass+1)//unit)
    end = max(start+1,min(len(counts),int(upper_band)//unit+1))
    band = smoothed[start:end]
    peak = start+int(np.argmax(band))
    stop = max(end,min(len(counts),int(shoulder_limit)//unit+4))
    # Without a distinct pedestal, don't interpret a broad signal tail as background.
    right = smoothed[peak+1:stop]
    if len(right) and smoothed[peak] >= max(12,1.35*float(np.min(right))):
        shoulder = peak
        for i in range(peak+1,stop):
            if smoothed[i] > smoothed[i-1] or smoothed[i] < .16*smoothed[peak]:
                break
            shoulder = i
        low = max(low,(shoulder+1)*unit-1)
    white = min(ceiling,int(np.ceil(high)))
    return max(0,min(white-max(1,round(4*ceiling/255)),int(low))),white


def tissue_support(sample: Pixels, ceiling: int) -> Pixels:
    """Exclude jointly dim glass when the thumbnail has separated foreground."""
    if sample.shape[1] <= 1 or sample.shape[0] < 64:
        return sample
    scales = np.maximum(np.percentile(sample,90,axis=0),max(1.,.047*ceiling))
    score = np.minimum(sample/scales,1.2).mean(axis=1)
    positive = score[score > 0.]
    if len(positive) < 64:
        return sample
    counts,edges = np.histogram(positive,bins=96,range=(0.,1.2))
    probability = counts/len(positive)
    below = np.cumsum(probability)
    weighted = np.cumsum(probability*np.arange(len(counts)))
    valid = (below >= .10) & (below <= .90)
    separation = (weighted[-1]*below-weighted)**2/np.maximum(below*(1-below),1e-12)
    if not np.any(valid):
        return sample
    cut = int(np.argmax(np.where(valid,separation,-1)))
    dim_mean = weighted[cut]/below[cut]
    bright_mean = (weighted[-1]-weighted[cut])/(1-below[cut])
    if dim_mean > .55*bright_mean:
        return sample
    foreground = sample[score >= edges[cut+1]]
    return foreground if len(foreground) >= 32 else sample


def automatic_display(reader: SlideReader) -> tuple[ChannelDisplay, ...]:
    """Tissue-aware Best Fit from bounded thumbnail samples, with neutral gamma."""
    defaults = initial_display(reader)
    ceiling = reader.info.white
    raw = np.concatenate(thumbnail_samples(reader))
    if reader.info.composite:
        # A composite has one shared level control. Exclude transparent pixels
        # and measure the strongest component so saturated dyes remain eligible.
        if raw.shape[1] == 4:
            raw = raw[raw[:,3] > 0]
        black,white = tissue_levels(np.max(raw[:,:3],axis=1),ceiling)
        return (replace(defaults[0],low=black/ceiling,high=white/ceiling),)
    sample = tissue_support(raw,ceiling)
    controls = []
    for i, control in enumerate(defaults):
        black,white = tissue_levels(sample[:,i],ceiling)
        # Keep the high tail of a channel even when its dye is sparse and
        # individual bright pixels fall outside the joint foreground mask.
        above_glass = raw[:,i][raw[:,i] > round(2*ceiling/255)]
        if len(above_glass) >= 32:
            white = min(ceiling,max(white,int(np.ceil(np.percentile(above_glass,99.8)))))
        controls.append(replace(control,low=black/ceiling,high=white/ceiling))
    return tuple(controls)


def transfer(values: Pixels, low: float, high: float, gamma: float,
             brightness: int = 100, contrast: int = 100, preserve_black: bool = True) -> Pixels:
    """One transfer used for tile LUTs and the on-screen control curve."""
    t = np.clip((values-low)/max(high-low,1e-6),0.,1.)
    if brightness != 100 or contrast != 100:
        adjusted = np.clip(((t-.5)*contrast/100+.5)*brightness/100,0.,1.)
        t = np.where(values <= low,0.,adjusted) if preserve_black else adjusted
    return np.power(t,1./max(gamma,.05))


@lru_cache(maxsize=96)
def _intensity_lut(size: int, ceiling: int, low: float, high: float, gamma: float,
                   brightness: int, contrast: int, invert: bool, preserve_black: bool) -> Pixels:
    values = np.arange(size,dtype=np.float64)/ceiling
    if invert:
        values = 1.-values
    lut = transfer(values,low,high,gamma,brightness,contrast,preserve_black).astype(np.float32)
    lut.flags.writeable = False
    return lut


def has_adjustments(channels: tuple[ChannelDisplay, ...]) -> bool:
    return any((c.low,c.high,c.gamma,c.brightness,c.contrast) != (0.,1.,1.,100,100) for c in channels)


def fluorescence_tile(reader: SlideReader, level: int, x: int, y: int) -> tuple[Pixels, Pixels]:
    """Estimate slowly varying fluorescence background with a seam-safe halo.

    Spatial opening is display-only, independently per detector plane. Two
    radius-15 passes need 30 source pixels on either side of each tile.
    """
    left, top = x*TILE, y*TILE
    width, height = reader.info.sizes[level]
    right, bottom = min(width, left+TILE), min(height, top+TILE)
    halo = 30
    ox, oy = max(0, left-halo), max(0, top-halo)
    span = min(width,right+halo)-ox, min(height,bottom+halo)-oy
    pixels = reader.read_region(level,ox,oy,*span)
    area = (slice(top-oy,bottom-oy),slice(left-ox,right-ox))
    bg = ndimage.grey_opening(pixels,size=(31,31,1),mode='nearest')
    return np.ascontiguousarray(pixels[area]),np.ascontiguousarray(bg[area])


def subtract_fluorescence(raw: Pixels, background: Pixels, strength: int) -> Pixels:
    if not strength:
        return raw
    subtraction = (background.astype(np.int32)*max(0,min(100,strength))+50)//100
    return np.asarray(np.maximum(0,raw.astype(np.int32)-subtraction),dtype=raw.dtype)


def compose(tile: Pixels, info: SlideInfo, channels: tuple[ChannelDisplay, ...], invert: bool = False,
            gray_channel: int | None = None) -> Pixels:
    ceiling = info.white
    size = 1 << (8*info.dtype.itemsize)

    def stretch(plane: Pixels, control: ChannelDisplay, *, preserve_black: bool = False) -> Pixels:
        lut = _intensity_lut(size,ceiling,control.low,control.high,control.gamma,
                             control.brightness,control.contrast,invert,preserve_black)
        return lut[plane]

    if info.composite:
        rgb = stretch(tile[..., :3], channels[0])
        if tile.shape[-1] == 4:
            rgba = np.empty((*tile.shape[:2],4), dtype=np.uint8)
            rgba[..., :3] = np.rint(rgb*255).astype(np.uint8)
            rgba[..., 3] = np.rint(tile[..., 3]*(255./ceiling)).astype(np.uint8)
            return rgba
    else:
        if gray_channel is not None:
            g = np.rint(stretch(tile[..., gray_channel], channels[gray_channel], preserve_black=True)*255).astype(np.uint8)
            return np.repeat(g[..., None],3,axis=2)
        rgb = np.zeros((*tile.shape[:2],3), dtype=np.float32)
        for i, c in enumerate(channels):
            if c.enabled:
                color = (c.color or color_for(info.channels[i], i)).lstrip('#')
                vector = np.array([int(color[j:j+2],16)/255 for j in (0,2,4)],dtype=np.float32)
                rgb += stretch(tile[..., i], c, preserve_black=True)[..., None]*vector
    return np.asarray(np.rint(np.clip(rgb,0,1)*255), dtype=np.uint8)


class TileCache(Generic[K]):
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.bytes = 0
        self.items: OrderedDict[K, Pixels] = OrderedDict()

    def get(self, key: K) -> Pixels | None:
        if key not in self.items:
            return None
        self.items.move_to_end(key)
        return self.items[key]

    def put(self, key: K, value: Pixels) -> None:
        old = self.items.pop(key, None)
        if old is not None:
            self.bytes -= old.nbytes
        if value.nbytes <= self.limit:
            while self.bytes + value.nbytes > self.limit:
                _, previous = self.items.popitem(last=False)
                self.bytes -= previous.nbytes
            self.items[key] = value
            self.bytes += value.nbytes

    def clear(self) -> None:
        self.items.clear()
        self.bytes = 0
