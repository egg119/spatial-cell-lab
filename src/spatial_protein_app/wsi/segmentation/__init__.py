"""Phase 3 service; no model or scikit-image imports at application startup."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from time import perf_counter
from typing import Any

from shapely.geometry import box

from spatial_protein_app.wsi.drawing_tools import polygonal
from spatial_protein_app.wsi.extensions import AnnotationRecord, CellLayerOutput
from spatial_protein_app.wsi.readers import SlideCoordinateSystem, SlideReader

from .ecm import sample_ecm
from .features import assemble, filter_pairs
from .instanseg_engine import instanseg_labels
from .instanseg_engine import release_model_cache as release_model_cache
from .models import Progress, SegmentationConfig, SegmentationResult, sample_roi
from .traditional import nuclear_channel, watershed_labels


def segment_roi(
    slide: SlideReader, coordinates: SlideCoordinateSystem, roi: AnnotationRecord, config: SegmentationConfig,
    annotations: Sequence[AnnotationRecord] = (), *, cancel: Event | None = None, progress: Progress | None = None,
    model_dir: Path | None = None,
) -> SegmentationResult:
    start = perf_counter()

    def stop() -> None:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("分割已取消。")

    def step(percent: int, message: str) -> None:
        stop()
        if progress is not None:
            progress(percent,message)

    step(1,"读取 ROI 原始多通道像素…")
    if find_spec("skimage") is None:
        raise RuntimeError("分割组件缺少 scikit-image，请安装 wsi-segmentation 可选依赖。")
    width,height = slide.info.sizes[0]
    geometry = polygonal(roi.geometry.intersection(box(0,0,width*coordinates.x_um,height*coordinates.y_um)))
    if geometry is None:
        raise ValueError("当前分析区域没有与切片重叠的面。")
    roi = replace(roi,geometry=geometry)
    sample = sample_roi(slide,coordinates,roi.geometry,config,stop)
    if config.engine=="traditional":
        step(17,"分水岭拆分细胞核…")
        n,c = watershed_labels(sample,config,stop)
        engine: dict[str,Any] = {"device":"cpu","warnings":[]}
    else:
        n,c,engine = instanseg_labels(sample,config,stop,step,model_dir)
    step(73,"裁剪并校验核/胞配对…")
    summary = {"ecm_mode":config.ecm_mode,"engine":config.engine,"modality":sample.modality,"level":sample.level,
               "pixel_size_um":sample.pixel_size_um,"raw_channels":list(sample.names),
               "min_cell_area_um2":config.min_cell_area_um2,"max_cell_area_um2":config.max_cell_area_um2,
               "extra_cell_expansion_um":config.extra_cell_expansion_um,**engine}
    n, c = filter_pairs(n, c, sample, roi.geometry, min_cell_area_um2=config.min_cell_area_um2,
                        max_cell_area_um2=config.max_cell_area_um2, summary=summary)
    summary["cell_count"] = int(n.max())
    step(78,"估算有效组织间隙与骨架宽度…")
    ecm = sample_ecm(sample,c,config,stop) if config.enable_ecm else None
    step(88,"生成轮廓及核/胞/细胞质强度表…")
    data,dataset = assemble(slide.path,roi,annotations,sample,n,c,ecm,summary,nuclear_channel(sample,config),stop)
    summary["elapsed_ms"] = (perf_counter()-start)*1000
    dataset.metadata["elapsed_ms"] = summary["elapsed_ms"]
    step(100,"细胞分割完成。")
    return SegmentationResult(data,dataset,ecm,summary)


class Module3Provider:
    """Implement the original plugin protocol without changing its callers."""

    def __init__(self, config: SegmentationConfig | None = None) -> None:
        self.config = config or SegmentationConfig()

    def segment(self, slide: SlideReader, roi: AnnotationRecord, channels: Sequence[str],
                *, cancel: Event) -> CellLayerOutput:
        if channels and not set(channels).issubset(slide.info.channels):
            raise ValueError("分割请求包含无效切片通道。")
        result = segment_roi(slide,slide.info.coordinates,roi,self.config,cancel=cancel)
        points = tuple((float(x),float(y)) for x,y in result.layer_data.centroids_um)
        return CellLayerOutput(tuple(result.layer_data.cell_polygons_um or ()),points,result.dataset)
