"""Lazy InstanSeg inference, one CPU-backed tile at a time, with CUDA fallback."""

from __future__ import annotations

import gc
import json
import os
from collections.abc import Callable
from hashlib import sha256
from importlib import import_module
from importlib.resources import files
from io import BytesIO
from math import floor
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Any
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy import ndimage as ndi

from .models import Array, Progress, SampledROI, SegmentationConfig
from .traditional import expand_cells, nuclear_channel

_MODEL_LOCK = RLock()
_CACHED_KEY: tuple[Path, int, str] | None = None
_CACHED_MODEL: Any = None
MAX_WEIGHTS = 96 * 1024**2
ARCHIVE_SHA256 = {
    ("brightfield_nuclei","0.1.1"): "427aa9cfe961b6d0012e2abf6befc6a9f76398db5d28dc2302ad911327d1c448",
    ("fluorescence_nuclei_and_cells","0.1.1"): "d5289ce1c74bc33e72b60551782210a3842d23c820dee86103c9a4fae5f0526e",
}


def cache_dir() -> Path:
    override = os.environ.get("SPATIAL_INSTANSEG_MODELS") or os.environ.get("INSTANSEG_BIOIMAGEIO_PATH")
    return Path(override).expanduser() if override else Path.home()/".cache"/"SpatialProteinCellAnalysis"/"instanseg"


def _torch() -> Any:
    try:
        return import_module("torch")
    except (ImportError,OSError) as exc:
        raise RuntimeError("PyTorch 未安装或无法加载。请安装匹配驱动的 PyTorch，或切换传统分水岭。") from exc


def device_status() -> str:
    try:
        torch = _torch()
        if torch.cuda.is_available():
            prop = torch.cuda.get_device_properties(0)
            return f"GPU 加速就绪：{prop.name} ({prop.total_memory/1024**3:.1f} GB)"
        return "CPU 模式 · PyTorch CUDA 不可用"
    except (RuntimeError,OSError) as exc:
        return str(exc)


def _weight_path(name: str, directory: Path, stop: Callable[[],None]) -> Path:
    for candidate in (directory/name/"instanseg.pt",directory/f"{name}.pt"):
        if candidate.is_file():
            return candidate
    try:
        catalog = json.loads(files("instanseg").joinpath("bioimageio_models","model-index.json").read_text(encoding="utf-8"))
        entry = next(x for x in catalog if x["name"] == name)
        destination = directory/name/str(entry["version"])/"instanseg.pt"
        if destination.is_file():
            return destination
        if not entry["url"].startswith("https://github.com/instanseg/instanseg/releases/download/"):
            raise ValueError("模型 URL 不属于 InstanSeg 官方发布。")
        data = BytesIO()
        with urlopen(entry["url"],timeout=10) as response:
            while chunk := response.read(256*1024):
                stop()
                data.write(chunk)
                if data.tell() > MAX_WEIGHTS:
                    raise ValueError("模型压缩包超过缓存预算。")
        expected = ARCHIVE_SHA256.get((name,str(entry["version"])))
        if expected is None or sha256(data.getbuffer()).hexdigest() != expected:
            raise ValueError("官方模型包 SHA-256 校验失败。")
        with ZipFile(data) as archive:
            artifact = next(f for f in archive.infolist() if Path(f.filename).name=="instanseg.pt")
            if artifact.file_size > MAX_WEIGHTS:
                raise ValueError("模型文件超过缓存预算。")
            weights = archive.read(artifact)
        stop()
        destination.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent,suffix=".part",delete=False) as temp:
            pending = Path(temp.name)
            temp.write(weights)
        try:
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)
        return destination
    except InterruptedError:
        raise
    except Exception as exc:
        raise RuntimeError(f"无法下载 {name}。可将可信官方权重放到 {directory/name/'instanseg.pt'} 后离线重试：{exc}") from exc


def _flush_cuda(torch: Any) -> None:
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except (RuntimeError, OSError, AssertionError):
        pass


def release_model_cache() -> None:
    global _CACHED_KEY, _CACHED_MODEL
    with _MODEL_LOCK:
        if _CACHED_KEY is None:
            return
        _CACHED_KEY = _CACHED_MODEL = None
        gc.collect()
        _flush_cuda(_torch())


def _load_model(path: Path, revision: int, device: str) -> Any:
    global _CACHED_KEY, _CACHED_MODEL
    key = path, revision, device
    with _MODEL_LOCK:
        if _CACHED_KEY != key:
            release_model_cache()
            _CACHED_MODEL = _build_model(path, device)
            _CACHED_KEY = key
        return _CACHED_MODEL


def _build_model(path: Path, device: str) -> Any:
    torch = _torch()
    try:
        instanseg = import_module("instanseg")
    except (ImportError,OSError) as exc:
        raise RuntimeError("InstanSeg 未安装或依赖不完整，请安装 instanseg-torch 后重试。") from exc
    module = torch.jit.load(str(path),map_location="cpu").eval()
    return instanseg.InstanSeg(module,device=device,verbosity=0,channels_last=False)


def paired_ids(n: Array, c: Array) -> tuple[Array,Array]:
    """Assign each cell mask its largest-overlap nuclear ID, one-to-one."""
    n_ids = np.unique(n)
    if n_ids[0] != 0:
        n_ids = np.r_[0,n_ids]
    n = np.searchsorted(n_ids,n).astype(np.int32)
    mask = (n > 0)&(c > 0)
    lab = np.zeros_like(n)
    if mask.any():
        coords,counts = np.unique(np.stack([n[mask],c[mask]],axis=1),axis=0,return_counts=True)
        used_n,used_c = set(),set()
        mapping = np.zeros(int(c.max())+1,dtype=np.int32)
        for i in np.argsort(-counts,kind="stable"):
            a,b = map(int,coords[i])
            if a not in used_n and b not in used_c:
                used_n.add(a)
                used_c.add(b)
                mapping[b] = a
        lab = mapping[c]
    lab[n > 0] = n[n > 0]
    return n,lab


def _starts(length: int, tile: int, overlap: int) -> list[int]:
    return list(range(0,max(1,length-overlap),tile-overlap))


def stitch(
    shape: tuple[int,int], tile: int, overlap: int, predict: Callable[[slice,slice],tuple[Array,Array]],
    stop: Callable[[],None], progress: Progress,
) -> tuple[Array,Array]:
    """Match nuclear instances in the shared strip; merge tiles without ID collisions."""
    n,c = np.zeros(shape,np.int32),np.zeros(shape,np.int32)
    seen = np.zeros(shape,bool)
    h,w = shape
    starts = [(y,x) for y in _starts(h,tile,overlap) for x in _starts(w,tile,overlap)]
    next_id = 1
    for idx,(y,x) in enumerate(starts,1):
        stop()
        ry,rx = slice(y,min(h,y+tile)),slice(x,min(w,x+tile))
        a,b = predict(ry,rx)
        dest_n,dest_c,covered = n[ry,rx],c[ry,rx],seen[ry,rx]
        if a.shape != dest_n.shape or b.shape != dest_c.shape:
            raise ValueError("InstanSeg 标签尺寸与输入瓦片不一致。")
        mapping = np.zeros(int(a.max())+1,np.int32)
        both = (dest_n>0)&(a>0)
        if both.any():
            pairs,counts = np.unique(np.stack([a[both],dest_n[both]],axis=1),axis=0,return_counts=True)
            new_area = np.bincount(a[covered],minlength=len(mapping))
            prev_ids,prev_areas = np.unique(dest_n[covered],return_counts=True)
            claimed: set[int] = set()
            for k in np.argsort(-counts,kind="stable"):
                local,prior = map(int,pairs[k])
                threshold = max(2,.5*min(new_area[local],prev_areas[np.searchsorted(prev_ids,prior)]))
                if not mapping[local] and prior not in claimed and counts[k] >= threshold:
                    mapping[local] = prior
                    claimed.add(prior)
        missing = np.flatnonzero(mapping[1:] == 0)+1
        if len(missing):
            cyx = np.asarray(ndi.center_of_mass(a>0,a,missing))
            finite = np.isfinite(cyx).all(axis=1)
            iy,ix = np.floor(cyx[finite]+.5).astype(int).T
            local_ids = missing[finite]
            overlap_counts = np.bincount(a[both], minlength=len(mapping))
            fresh = local_ids[(~covered[iy,ix]) | (overlap_counts[local_ids] == 0)]
            mapping[fresh] = np.arange(next_id,next_id+len(fresh))
            next_id += len(fresh)
        aa,bb = mapping[a],mapping[b]
        dest_n[dest_n == 0] = aa[dest_n == 0]
        dest_c[dest_c == 0] = bb[dest_c == 0]
        covered[:] = True
        progress(18+int(52*idx/len(starts)),f"InstanSeg 瓦片 {idx}/{len(starts)}")
    c[n>0] = n[n>0]
    return n,c


def _is_oom(torch: Any, exc: RuntimeError) -> bool:
    return isinstance(exc,torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _infer(
    torch: Any, sample: SampledROI, weights: Path, device: str, tile: int, model_name: str,
    stop: Callable[[],None], progress: Progress, selected: tuple[int, ...] | None = None,
) -> tuple[Array,Array,int]:
    wrapper = _load_model(weights,weights.stat().st_mtime_ns,device)
    px = sample.pixel_size_um
    native_px = float(wrapper.instanseg.pixel_size)
    tile = min(tile,floor(tile*native_px/px)) if px > native_px else tile
    if tile <= 64:
        raise ValueError("推理像素尺度与模型训练尺度差距过大，请减小像素尺度。")
    fluorescence = model_name=="fluorescence_nuclei_and_cells"
    raw = sample.image if fluorescence else sample.image[...,:3]
    if not fluorescence and raw.shape[-1] == 1:
        raw = np.repeat(raw,3,axis=2)
    if not fluorescence and raw.shape[-1] != 3:
        raise ValueError("明场核模型需要 RGB 或单通道灰度输入。")
    limits = []
    for i in range(raw.shape[-1]) if selected is None else selected:
        stop()
        values = raw[...,i][sample.mask]
        limits.append(np.percentile(values[::max(1,len(values)//200_000)],(.1,99.9)))

    def predict(y: slice,x: slice) -> tuple[Array,Array]:
        # Pick channels per tile so the full ROI is never duplicated for inference.
        patch = raw[y,x] if selected is None else raw[y,x,selected]
        img = patch.astype(np.float32)
        for i,(lo,hi) in enumerate(limits):
            img[...,i] = np.clip((img[...,i]-lo)/max(float(hi-lo),1e-6),0,1)
        tensor = torch.from_numpy(np.ascontiguousarray(np.moveaxis(img,2,0))).unsqueeze(0)
        with torch.inference_mode():
            result = wrapper.eval_small_image(tensor,pixel_size=px,resolve_cell_and_nucleus=True,target="all_outputs",
                                              normalise=False,return_image_tensor=False)
            result = result.detach().cpu().numpy()
        if result.ndim != 4 or result.shape[:2] != (1,2 if fluorescence else 1):
            raise ValueError(f"InstanSeg 模型输出头与选择的模态不匹配：{result.shape}")
        if not np.isfinite(result).all() or result.min() < 0 or result.max() > result.shape[-2]*result.shape[-1]:
            raise ValueError("InstanSeg 返回无效实例标签。")
        n = result[0,0].astype(np.int32)
        return paired_ids(n,result[0,1].astype(np.int32)) if fluorescence else paired_ids(n,n)

    nuclei,cells = stitch(sample.mask.shape,tile,min(64, tile // 4),predict,stop,progress)
    return nuclei,cells,tile


def instanseg_labels(
    sample: SampledROI, config: SegmentationConfig, stop: Callable[[],None], progress: Progress,
    model_dir: Path | None = None,
) -> tuple[Array,Array,dict[str,Any]]:
    model = config.model_name
    if model == "auto":
        model = "brightfield_nuclei" if sample.modality=="brightfield" else "fluorescence_nuclei_and_cells"
    if (model=="brightfield_nuclei") != (sample.modality=="brightfield"):
        raise ValueError("请为所选荧光/明场模态使用相应的 InstanSeg 模型。")
    selected = None
    channels = sample.names[:3] if model == "brightfield_nuclei" else sample.names
    if model == "fluorescence_nuclei_and_cells" and config.membrane_channel_indices is not None:
        nuc_idx = nuclear_channel(sample, config)
        if any(i >= sample.image.shape[-1] for i in config.membrane_channel_indices):
            raise ValueError("膜通道索引超出原通道范围。")
        selected = tuple(dict.fromkeys((nuc_idx, *config.membrane_channel_indices)))
        channels = tuple(sample.names[i] for i in selected)
    torch = _torch()
    cuda = torch.cuda.is_available() and config.device!="cpu"
    trials = [("cuda",config.tile_size)] if cuda else []
    if cuda and config.tile_size>256:
        trials.append(("cuda",256))
    trials.append(("cpu",config.tile_size))
    warnings = ["CUDA 不可用，已切换到 CPU。"] if config.device=="cuda" and not cuda else []
    progress(12,"加载 InstanSeg 权重…")
    while not _MODEL_LOCK.acquire(timeout=.2):
        stop()
    try:
        stop()
        weights = _weight_path(model,model_dir or cache_dir(),stop)
        for device,tile in trials:
            if warnings:
                progress(15,warnings[-1]+f" 正在尝试 {device.upper()}，滑窗 {tile}。")
            try:
                stop()
                if device=="cuda":
                    torch.cuda.reset_peak_memory_stats()
                n,c,actual_tile = _infer(torch,sample,weights,device,tile,model,stop,progress,selected)
                peak = int(torch.cuda.max_memory_allocated()) if device=="cuda" else None
                if model=="brightfield_nuclei":
                    c = expand_cells(n,sample.mask,config.brightfield_cell_expansion_um,sample.pixel_size_um,stop)
                elif config.extra_cell_expansion_um > 0:
                    c = expand_cells(c, sample.mask, config.extra_cell_expansion_um, sample.pixel_size_um, stop)
                    c[n > 0] = n[n > 0]
                return n,c,{"device":device,"model":model,"tile_size":actual_tile,"batch_size":1,
                            "inference_channels":list(channels),
                            "overlap":min(config.overlap, actual_tile // 4),
                            "cuda_peak_allocated_bytes":peak,"warnings":warnings}
            except RuntimeError as exc:
                if device!="cuda" or not _is_oom(torch,exc):
                    raise
                warnings.append(f"CUDA 显存不足（{tile} px），已释放缓存并降级。")
            except ValueError as exc:
                if device != "cuda" or tile >= config.tile_size:
                    raise RuntimeError(f"InstanSeg 推理失败：{exc}") from exc
                warnings.append(f"CUDA 降级滑窗无效（{tile} px），切换 CPU：{exc}")
            except InterruptedError:
                raise
            except (OSError,ImportError,KeyError) as exc:
                raise RuntimeError(f"InstanSeg 推理失败；请核对模型、依赖和通道，或切换传统分水岭：{exc}") from exc
            if device=="cuda":
                if _CACHED_KEY is None:
                    _flush_cuda(torch)
                else:
                    release_model_cache()
    finally:
        try:
            _flush_cuda(torch)
        finally:
            _MODEL_LOCK.release()
    raise RuntimeError("InstanSeg 在 GPU 与 CPU 上均未成功返回结果。")
