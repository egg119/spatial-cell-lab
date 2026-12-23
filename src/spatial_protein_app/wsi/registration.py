"""Read-only multi-scale rigid registration; output coordinates are level zero."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import cos, radians, sin
from threading import Event
from typing import Any

import numpy as np
from scipy import fft, ndimage

from spatial_protein_app.wsi.readers import TILE, SlideReader

Array = np.ndarray[Any, Any]
Progress = Callable[[int, str], None]


@dataclass(frozen=True, slots=True)
class Registration:
    """Moving level-zero pixels to fixed level-zero pixels, positive Y down."""

    dx_px: float = 0.
    dy_px: float = 0.
    angle_deg: float = 0.
    scale: float = 1.
    residual_px: float | None = None
    residual_um: float | None = None
    patches: int = 0


def _rotation(angle: float) -> Array:
    c,s = cos(radians(angle)),sin(radians(angle))
    return np.asarray(((c,-s),(s,c)))


def phase_shift(reference: Array, moving: Array, *, upsample: int = 20,
                taper: bool = False) -> tuple[float,float]:
    """Return the displacement (x,y) applied to moving, by local upsampled DFT.

    The local matrix-multiply DFT evaluates the correlation peak without a
    globally zero-padded FFT. See Guizar-Sicairos et al., doi:10.1364/OL.33.000156.
    """
    if reference.ndim != 2 or moving.shape != reference.shape or min(reference.shape) < 8 or not 1 <= upsample <= 40:
        raise ValueError('配准需要同形二维纹理块和有效的上采样倍率。')
    a = np.asarray(reference,dtype=np.float32)
    b = np.asarray(moving,dtype=np.float32)
    a,b = a-a.mean(),b-b.mean()
    if min(float(a.std()),float(b.std())) < 1e-6 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('可见区域缺少配准纹理。')
    if taper:
        window = np.hanning(a.shape[0])[:,None]*np.hanning(a.shape[1])
        a,b = a*window,b*window
    cross = fft.fft2(a)*np.conj(fft.fft2(b))
    # Retain part of the magnitude in low S/N fluorescence rather than
    # amplifying nearly empty frequency bins to the same weight as signal.
    power = np.abs(cross)
    peak = float(power.max())
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError('两块纹理缺少共同频率。')
    cross = cross/np.sqrt(np.maximum(power,max(peak*1e-8, float(np.finfo(power.dtype).tiny))))
    ij = np.unravel_index(np.argmax(np.abs(fft.ifft2(cross))),cross.shape)
    cy,cx = (float(i if i <= n//2 else i-n) for i,n in zip(ij,cross.shape,strict=True))
    if upsample == 1:
        return cx,cy
    offsets = np.arange(-upsample,upsample+1,dtype=np.float32)/upsample
    ys,xs = cy+offsets,cx+offsets
    ey = np.exp(2j*np.pi*np.outer(ys,fft.fftfreq(a.shape[0]))).astype(np.complex64)
    ex = np.exp(2j*np.pi*np.outer(fft.fftfreq(a.shape[1]),xs)).astype(np.complex64)
    row,col = np.unravel_index(np.argmax(np.abs(ey@cross@ex)),(len(ys),len(xs)))
    return float(xs[col]),float(ys[row])


def _plane(raw: Array, channel: int | None, composite: bool) -> Array:
    if composite:
        rgb = raw[...,:3].astype(np.float32)
        return np.asarray(rgb @ np.asarray([.2126,.7152,.0722],dtype=np.float32))
    return np.asarray(raw[...,channel if channel is not None else 0],dtype=np.float32)


def common_channel(reader: SlideReader) -> int | None:
    if reader.info.composite:
        return None
    return next((i for i,name in enumerate(reader.info.channels) if 'dapi' in name.casefold()),0)


def physical_ratio(fixed: SlideReader, moving: SlideReader, *, x_um: float | None = None,
                   y_um: float | None = None) -> tuple[float,float]:
    f,m = fixed.info.coordinates,moving.info.coordinates
    # The legacy uncalibrated view supplies its default y pitch without an x override.
    if not f.calibrated and x_um is None and y_um == f.y_um:
        return 1., 1.
    if x_um is not None or y_um is not None:
        if x_um is None or y_um is None or not np.isfinite([x_um, y_um]).all() or min(x_um, y_um) <= 0:
            raise ValueError('校准像素尺寸须成对提供有限正值。')
        return (m.x_um/x_um, m.y_um/y_um) if m.calibrated else (1., 1.)
    return (m.x_um/f.x_um, m.y_um/f.y_um) if f.calibrated and m.calibrated else (1., 1.)


def _patch(reader: SlideReader, channel: int | None, xx: Array, yy: Array,
           spacing: float, cancel: Event) -> Array:
    """Bound source reads and decode only the channel used for correlation."""
    if cancel.is_set():
        raise InterruptedError('配准已取消。')
    info = reader.info
    level = max((i for i,scales in enumerate(info.scales) if max(scales) <= max(1.,spacing)*1.25),default=0)
    while level + 1 < len(info.scales):
        sx, sy = info.scales[level]
        if (np.ptp(xx)/sx + 6) * (np.ptp(yy)/sy + 6) <= 2_000_000:
            break
        level += 1
    sx,sy = info.scales[level]
    width,height = info.sizes[level]
    ix,iy = xx/sx,yy/sy
    left,top = max(0,int(np.floor(ix.min()))-2),max(0,int(np.floor(iy.min()))-2)
    right,bottom = min(width,int(np.ceil(ix.max()))+3),min(height,int(np.ceil(iy.max()))+3)
    if left >= right or top >= bottom:
        return np.zeros(xx.shape,dtype=np.float32)
    if (right-left)*(bottom-top) > 2_000_000:
        # Some SVS pyramids stop above 3000 px. Split the destination grid,
        # preserving interpolation halos without materializing the full level.
        axis = int(xx.shape[1] > xx.shape[0])
        chunks = zip(np.array_split(xx, 2, axis=axis), np.array_split(yy, 2, axis=axis), strict=True)
        return np.concatenate([_patch(reader, channel, u, v, spacing, cancel) for u, v in chunks], axis=axis)
    values = np.empty((bottom-top,right-left),dtype=np.float32)
    plane = getattr(reader, 'read_plane', None) if not info.composite else None
    stride = 768 if plane is not None else TILE
    for y in range(top,bottom,stride):
        for x in range(left,right,stride):
            if cancel.is_set():
                raise InterruptedError('配准已取消。')
            w,h = min(stride,right-x),min(stride,bottom-y)
            block = (plane(level,x,y,w,h,channel) if plane is not None else
                     _plane(reader.read_region(level,x,y,w,h),channel,info.composite))
            values[y-top:y-top+h,x-left:x-left+w] = block
    return np.asarray(ndimage.map_coordinates(values,(iy-top,ix-left),order=1,mode='constant',cval=0.))


def _match(a: Array, b: Array) -> float:
    a,b = a-a.mean(),b-b.mean()
    return float(np.sum(a*b)/max(1e-10,np.sqrt(np.sum(a*a)*np.sum(b*b))))


def _contrast(image: Array, *, local: bool = False) -> Array:
    """Suppress dark glass and isolated saturating pixels, independent of display LUTs."""
    positive = image[image > 0]
    if positive.size < 32:
        return np.zeros_like(image)
    low, high = np.percentile(positive, (3, 99.7))
    if high <= low:
        low = 0.
    result = np.clip((image - float(low)) / max(float(high - low), 1e-6), 0., 1.)
    if local:
        # Correlate structure, not changing illumination across staining rounds.
        result = result - ndimage.gaussian_filter(result, 6.)
    return np.asarray(result, dtype=np.float32)


def _preview_grid(fixed: SlideReader, moving: SlideReader, rx: float, ry: float) -> tuple[Array, Array, float]:
    # Ignore unscanned slide margins, but keep the union in a single level-zero frame.
    fx, fy, fw, fh = getattr(fixed, 'content_bounds', (0, 0, *fixed.info.sizes[0]))
    mx, my, mw, mh = getattr(moving, 'content_bounds', (0, 0, *moving.info.sizes[0]))
    left, top = min(fx, mx*rx), min(fy, my*ry)
    right, bottom = max(fx+fw, (mx+mw)*rx), max(fy+fh, (my+mh)*ry)
    step = max(1., (right-left)/1000, (bottom-top)/1000)
    gx, gy = np.meshgrid(np.arange(left, right, step), np.arange(top, bottom, step))
    if min(gx.shape) < 16:
        raise ValueError('切片比例过于狭长，无法可靠粗配准。')
    return gx, gy, step


def _coarse(a: Array, b: Array, search: bool, cancel: Event, report: Progress) -> tuple[float, Array, Array]:
    best: tuple[float, float, Array, Array] | None = None
    angles = range(-10, 11) if search else range(1)
    for i, angle in enumerate(angles):
        if cancel.is_set():
            raise InterruptedError('配准已取消。')
        rotated = np.asarray(ndimage.rotate(b, -angle, reshape=False, order=1, prefilter=False))
        dx, dy = phase_shift(a, rotated, upsample=1, taper=True)
        aligned = np.asarray(ndimage.shift(rotated, (dy, dx), order=1, prefilter=False))
        score = _match(a, aligned)
        if best is None or score > best[0]:
            best = score, float(angle), np.array([dx, dy]), aligned
        report(8 + 22*(i+1)//len(angles), '低倍率共同组织与角度搜索')
    if best is None or best[0] < .12:
        raise ValueError('两轮切片低倍率重合不足；请核对两轮及公共通道。')
    return best[1], best[2], best[3]


def _windows(a: Array, aligned: Array, step: float, origin: Array, size: int,
             spacing: float, count: int) -> list[tuple[float, float]]:
    """Find textured local maxima in both scans; spread centers over the foreground."""
    radius = max(2, round(size * spacing / step / 2))
    extent = min(max(5, radius), 51)
    quality = []
    for plane in (a, aligned):
        smooth = ndimage.gaussian_filter(plane, 1.2)
        mask = smooth > max(.035, .14*float(np.percentile(smooth, 99)))
        coverage = ndimage.uniform_filter(mask.astype(np.float32), 2*extent+1)
        texture = ndimage.uniform_filter(ndimage.gaussian_gradient_magnitude(plane, 1.), extent)
        quality.append(np.where(mask & (coverage > .35), texture * coverage, 0.))
    weight = np.minimum(*quality)
    margin = min(radius, min(a.shape)//5)
    weight[:margin] = weight[-margin:] = 0.
    weight[:, :margin] = weight[:, -margin:] = 0.
    # Greedy spacing, progressively relaxing it for compact foreground islands.
    separation = max(radius*1.55, min(a.shape)*.22)
    centers: list[tuple[float, float]] = []
    for distance in (separation, max(radius*1.4, separation*.55), radius*1.4):
        candidates = weight.copy()
        for x, y in centers:
            _exclude(candidates, round((x-origin[0])/step), round((y-origin[1])/step), distance)
        while len(centers) < count:
            row, col = np.unravel_index(candidates.argmax(), candidates.shape)
            if candidates[row, col] <= 1e-6:
                break
            centers.append((float(origin[0]+col*step), float(origin[1]+row*step)))
            _exclude(candidates, int(col), int(row), distance)
        if len(centers) == count:
            break
    return centers


def _exclude(weights: Array, x: int, y: int, distance: float) -> None:
    r = int(np.ceil(distance))
    y0, x0 = max(0, y-r), max(0, x-r)
    yy, xx = np.ogrid[y0:min(y+r+1, weights.shape[0]), x0:min(x+r+1, weights.shape[1])]
    weights[y0:y+r+1, x0:x+r+1][(xx-x)**2+(yy-y)**2 <= distance**2] = 0.


def _fit(rows: Array, rotate: bool, spacing: float) -> tuple[float, float, Array, Array]:
    """Robust similarity on intermediate grids, strictly rigid at native resolution."""
    if len(rows) < 3:
        raise ValueError('共同前景中可靠匹配不足 3 块；请检查切片和公共通道。')
    points, moves = rows[:, :2], rows[:, 2:]
    targets = points + moves
    angle = 0.
    scale = 1.
    fit_scale = rotate and spacing > 1 and len(rows) >= 6
    if rotate:
        i, j = np.triu_indices(len(points), 1)
        u = points[i] - points[j]
        v = targets[i] - targets[j]
        angles = np.arctan2(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0], np.sum(u*v, axis=1))
        angle = float(np.degrees(np.median(angles)))
        if fit_scale:
            lengths = np.linalg.norm(u, axis=1)
            ratios = np.linalg.norm(v, axis=1) / lengths
            estimate = float(np.median(ratios))
            # Avoid interpreting small noisy offsets as a change of magnification.
            fit_scale = (abs(estimate-1) <= .02 and
                         abs(estimate-1) * float(lengths.max()) > .5*spacing and
                         abs(estimate-1) > float(np.median(np.abs(ratios-estimate))))
            if fit_scale:
                scale = estimate
    shift = np.median(targets - scale * (points @ _rotation(angle).T), axis=0)
    keep = np.ones(len(points), dtype=bool)
    for _ in range(3):
        errors = np.linalg.norm(scale * (points @ _rotation(angle).T) + shift - targets, axis=1)
        median = float(np.median(errors))
        mad = float(np.median(np.abs(errors - median)))
        keep = errors <= median + max(.35*spacing, 3.5*1.4826*mad)
        p, q = points[keep], targets[keep]
        if len(p) < 3:
            raise ValueError('配准内点不足 3 块，请检查两轮组织。')
        if rotate:
            u, v = p - p.mean(axis=0), q - q.mean(axis=0)
            angle = float(np.degrees(np.arctan2(np.sum(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]), np.sum(u*v))))
            if fit_scale:
                scale = float(np.sum(v * (u @ _rotation(angle).T)) / np.sum(u*u))
                if not .98 <= scale <= 1.02:
                    raise ValueError('多轮采样尺度不一致，请检查像素标定。')
        shift = np.mean(q - scale * (p @ _rotation(angle).T), axis=0)
    return angle, scale, shift, np.asarray(targets[keep] - (scale * (points[keep] @ _rotation(angle).T) + shift))


def _offset(anchor: Array, patch: Array, spacing: float) -> tuple[float, float] | None:
    if min(anchor.std(), patch.std()) < 1e-5:
        return None
    dx, dy = phase_shift(anchor, patch, taper=True, upsample=20 if spacing == 1 else 5)
    if max(abs(dx), abs(dy)) > len(anchor)*.36:
        return None
    moved = np.asarray(ndimage.shift(patch, (dy, dx), order=1, prefilter=False))
    if _match(anchor, moved) < .18:
        return None
    return dx*spacing, dy*spacing


def register_slides(fixed: SlideReader, moving: SlideReader, *, fixed_channel: int | None = None,
                    moving_channel: int | None = None, angle_search: bool = True,
                    ratio: tuple[float,float] | None = None, pixel_um: tuple[float,float] | None = None,
                    cancel: Event | None = None, progress: Progress | None = None) -> Registration:
    """Estimate moving -> fixed; residuals measure local consistency, not accuracy everywhere."""
    cancel = cancel or Event()
    report = progress or (lambda _n, _s: None)
    fixed_channel = common_channel(fixed) if fixed_channel is None else fixed_channel
    moving_channel = common_channel(moving) if moving_channel is None else moving_channel
    rx, ry = ratio or physical_ratio(fixed, moving)
    fx, fy = fixed.info.sizes[0]
    mx, my = moving.info.sizes[0]
    if min(fx, fy, mx, my, mx*rx, my*ry) < 96 or not np.isfinite([rx, ry]).all() or min(rx, ry) <= 0:
        raise ValueError('切片过小或缺少有效的共同采样尺度。')
    report(5, '正在读取有界低倍率配准预览')
    gx, gy, step = _preview_grid(fixed, moving, rx, ry)
    a = _contrast(_patch(fixed, fixed_channel, gx, gy, step, cancel))
    b = _contrast(_patch(moving, moving_channel, gx/rx, gy/ry, step/max(rx, ry), cancel))
    angle, delta, aligned = _coarse(a, b, angle_search, cancel, report)
    origin = np.array([gx[0, 0], gy[0, 0]])
    center = origin + (np.array(a.shape[::-1])-1) * step/2
    shift = center - _rotation(angle) @ center + delta*step
    scale = 1.
    shortest = min(fx, fy, mx*rx, my*ry, min(a.shape)*step)
    stages = [s for s in (16, 4) if step > s and shortest >= s*192] + [1]
    for stage, spacing in enumerate(stages):
        if stage:
            inv = _rotation(angle).T / scale
            offset = (inv @ (origin - shift) - origin) / step
            aligned = ndimage.affine_transform(b, inv[::-1, ::-1], offset[::-1], order=1, prefilter=False)
        size = min(512, int(shortest//(3*spacing)))
        count = (5 if size < 512 else 9) if spacing == 1 else 12
        points = _windows(a, aligned, step, origin, size, spacing, count)
        offsets = (np.arange(size) - size//2) * spacing
        lx, ly = np.meshgrid(offsets, offsets)
        anchors = [(x, y, _contrast(_patch(fixed, fixed_channel, lx+x, ly+y, spacing, cancel), local=True))
                   for x, y in points]
        # Repeat after correction to measure a fresh residual at the new pose.
        passes = 2
        for iteration in range(passes):
            rows = []
            rot = _rotation(angle)
            for i, (x, y, anchor) in enumerate(anchors):
                fraction = stage + (iteration + i/len(anchors))/passes
                report(30 + int(68*fraction/len(stages)), f'共同组织精修 · {spacing} px 采样 · {i+1}/{len(anchors)}')
                px, py = lx+x-shift[0], ly+y-shift[1]
                bx = (rot[0, 0]*px + rot[1, 0]*py)/(rx*scale)
                by = (rot[0, 1]*px + rot[1, 1]*py)/(ry*scale)
                patch = _patch(moving, moving_channel, bx, by, spacing/(scale*max(rx, ry)), cancel)
                movement = _offset(anchor, _contrast(patch, local=True), spacing)
                if movement is not None:
                    rows.append((x, y, *movement))
            adjustment, factor, translation, errors = _fit(np.asarray(rows), angle_search, spacing)
            angle += adjustment
            scale *= factor
            shift = factor * (_rotation(adjustment) @ shift) + translation
    if cancel.is_set():
        raise InterruptedError('配准已取消。')
    residual = float(np.median(np.linalg.norm(errors, axis=1)))
    coords = fixed.info.coordinates
    units = pixel_um or ((coords.x_um, coords.y_um) if coords.calibrated else None)
    residual_um = float(np.median(np.linalg.norm(errors*units, axis=1))) if units else None
    report(100, '已完成；精度为采样块残差，不是整张切片误差保证')
    return Registration(float(shift[0]), float(shift[1]), angle, scale, residual, residual_um, len(errors))
