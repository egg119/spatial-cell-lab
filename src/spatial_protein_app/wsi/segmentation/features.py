"""Compact label IDs, companion contours and raw intensity table assembly."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from hashlib import blake2b
from math import pi
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from shapely import intersects_xy
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.io.schema_detector import build_column_roles
from spatial_protein_app.io.validation import IssueSeverity, ValidationReport
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.regions import RegionAnnotation, RegionRole
from spatial_protein_app.wsi.drawing_tools import polygonal
from spatial_protein_app.wsi.extensions import AnnotationRecord, CellSegmentationLayerData
from spatial_protein_app.wsi.roi_cell_extractor import FIELDS, _population_names, _regions

from .ecm import mask_geometry
from .models import Array, ECMAnalysisResult, SampledROI

MORPHOLOGY = ["NucleusArea_um2","CellArea_um2","Circularity","Eccentricity"]


def filter_pairs(
    nuclei: Array, cells: Array, sample: SampledROI, geometry: BaseGeometry, *,
    min_cell_area_um2: float | None = None, max_cell_area_um2: float | None = None,
    summary: dict[str, Any] | None = None,
) -> tuple[Array, Array]:
    """Filter by original nuclear center, then by the clipped, paired cell area."""
    if summary is not None:
        summary["filtered_by_area_count"] = 0
    ids = np.unique(nuclei)
    ids = ids[ids > 0]
    if not len(ids):
        return np.zeros_like(nuclei),np.zeros_like(cells)
    yx = np.asarray(ndi.center_of_mass(nuclei != 0,nuclei,ids))
    px = sample.pixel_size_um
    x0,y0 = sample.origin_um
    keep = intersects_xy(geometry,x0+(yx[:,1]+.5)*px,y0+(yx[:,0]+.5)*px)
    # Also honor alpha validity and the analysis rasterization.
    iy,ix = np.floor(yx+.5).astype(int).T
    keep &= sample.mask[iy,ix] & np.isin(ids,np.unique(nuclei[sample.mask]))
    ids = ids[keep]
    if len(ids) > 150_000:
        raise ValueError("分割超过 150,000 个细胞；请缩小 ROI，不会静默抽样。")
    lut = np.zeros(max(int(nuclei.max()),int(cells.max()))+1,dtype=np.int32)
    lut[ids] = np.arange(1,len(ids)+1,dtype=np.int32)
    n,c = lut[nuclei],lut[cells]
    n[~sample.mask] = c[~sample.mask] = 0
    c[n > 0] = n[n > 0]
    if min_cell_area_um2 is not None or max_cell_area_um2 is not None:
        areas = np.bincount(c.ravel(), minlength=len(ids)+1)[1:] * px**2
        valid = np.ones(len(ids), dtype=bool)
        if min_cell_area_um2 is not None:
            valid &= areas >= min_cell_area_um2
        if max_cell_area_um2 is not None:
            valid &= areas <= max_cell_area_um2
        if not valid.all():
            kept = np.flatnonzero(valid) + 1
            if summary is not None:
                summary["filtered_by_area_count"] = len(ids) - len(kept)
            remap = np.zeros(len(ids)+1, dtype=np.int32)
            remap[kept] = np.arange(1, len(kept)+1, dtype=np.int32)
            n, c = remap[n], remap[c]
    return n,c


def _contours(labels: Array, sample: SampledROI, stop: Callable[[],None]) -> tuple[BaseGeometry,...]:
    ox,oy = sample.origin_um
    px = sample.pixel_size_um
    contours = []
    for i,slices in enumerate(ndi.find_objects(labels),1):
        if i % 64 == 1:
            stop()
        if slices is None:
            raise ValueError("分割标签缺少有效的核或胞体。")
        y,x = slices
        contours.append(mask_geometry(labels[slices] == i,(ox+x.start*px,oy+y.start*px),px))
    return tuple(contours)


def _sums(image: Array, labels: Array, count: int, stop: Callable[[],None]) -> Array:
    sums = np.empty((count,image.shape[2]))
    for i in range(image.shape[2]):
        stop()
        sums[:,i] = np.bincount(labels.ravel(),weights=image[...,i].ravel(),minlength=count+1)[1:]
    return sums


def _means(sums: Array, weights: Array) -> Array:
    means = np.full_like(sums, np.nan)
    np.divide(sums, weights[:,None], out=means, where=weights[:,None] > 0)
    return means


def assemble(
    path: Path, annotation: AnnotationRecord, annotations: Sequence[AnnotationRecord], sample: SampledROI,
    nuclei: Array, cells: Array, ecm: ECMAnalysisResult | None,
    summary: dict[str,Any], nucleus_index: int, stop: Callable[[],None],
) -> tuple[CellSegmentationLayerData,SpatialDataset]:
    from skimage.measure import regionprops_table

    px = sample.pixel_size_um
    n = int(nuclei.max())
    indices = np.arange(1,n+1)
    xy = np.empty((0,2))
    if n:
        yx = np.asarray(ndi.center_of_mass(nuclei != 0,nuclei,indices))
        ix,iy = sample.origin_um
        xy = np.column_stack((ix+(yx[:,1]+.5)*px,iy+(yx[:,0]+.5)*px))
        # A concave/clipped object can have a centroid outside the polygon.
        # Use its in-ROI pixel nearest the centroid so no exported point escapes.
        wrong = np.flatnonzero(~intersects_xy(annotation.geometry,xy[:,0],xy[:,1]))
        if len(wrong):
            bounds = ndi.find_objects(nuclei)
            for k in wrong:
                window = bounds[k]
                yy,xx = np.nonzero(nuclei[window] == k+1)
                yy,xx = yy+window[0].start,xx+window[1].start
                q = np.argmin((yy-yx[k,0])**2+(xx-yx[k,1])**2)
                xy[k] = ix+(xx[q]+.5)*px,iy+(yy[q]+.5)*px
    nucleus_polygons = _contours(nuclei,sample,stop)
    cell_polygons = _contours(cells,sample,stop)
    nuc_count = np.bincount(nuclei.ravel(),minlength=n+1)[1:]
    cell_count = np.bincount(cells.ravel(),minlength=n+1)[1:]
    nucleus_area = nuc_count*px**2
    cell_area = cell_count*px**2
    perimeters = np.array([g.length for g in cell_polygons])
    circularity = np.clip(np.divide(4*pi*cell_area,perimeters**2,out=np.zeros(n),where=perimeters > 0),0,1)
    eccentricity = regionprops_table(cells,properties=("eccentricity",))["eccentricity"]  # type: ignore[no-untyped-call]
    raw = sample.image
    # filter_pairs ensures every nuclear pixel belongs to the same cell ID.
    # Integer sums stay exact in float64 under MAX_PIXELS even at uint16.
    cell_sum = _sums(raw,cells,n,stop)
    nuc_sum = _sums(raw,nuclei,n,stop)
    means = _means(cell_sum,cell_count)
    nmean = _means(nuc_sum,nuc_count)
    cytoplasm = _means(cell_sum-nuc_sum,cell_count-nuc_count)
    if sample.modality == "brightfield":
        lum = means[:,0] if means.shape[1] < 3 else means[:,:3] @ np.array([.299,.587,.114])
        intensity = 1 - lum / (float(raw.max()) or 1.)
        types,gates = _population_names(intensity[:,None],sample.names,nucleus_index,sample.black,True)
    else:
        types,gates = _population_names(means,sample.names,nucleus_index,sample.black,False)
    sample_id = "slide_"+blake2b(path.name.encode(),digest_size=5).hexdigest()
    frame = pd.DataFrame({"CellID":[f"{annotation.annotation_id}:{i:06d}" for i in indices],
                          "SampleID":np.repeat(sample_id,n),"ROI":np.repeat(annotation.name,n),
                          "X_um":xy[:,0],"Y_um":xy[:,1],"CellType":types,
                          "NucleusArea_um2":nucleus_area,"CellArea_um2":cell_area,
                          "Circularity":circularity,"Eccentricity":eccentricity})
    expression: dict[str,str] = {}
    for i,name in enumerate(sample.names):
        label = name
        while label in expression:
            label += f" ({i+1})"
        for prefix,values in (("CellMean",means),("NucleusMean",nmean),("CytoplasmMean",cytoplasm)):
            frame[f"{prefix}_{label}"] = values[:,i]
        expression[label] = f"CellMean_{label}"
    report = ValidationReport(n,n)
    if n:
        report.sample_counts[sample_id] = n
        for col in ("X_um","Y_um"):
            report.coordinate_ranges[col] = (float(frame[col].min()),float(frame[col].max()))
    report.add(IssueSeverity.INFO,"module3_proxy","强度门槛表型和间隙 ECM 均为研究用估计；空胞质均值留空，不以零填充。")
    regions = _regions(annotation,annotations,n)
    if ecm is not None and not ecm.ecm_geometry.is_empty:
        geom = polygonal(ecm.ecm_geometry.intersection(annotation.geometry))
        if geom is not None and geom.area > 0:
            regions["ecm"] = RegionAnnotation(RegionRole.ECM,geom,(),len(getattr(geom,"geoms",(geom,))),geom.bounds,
                                               {"method":summary.get("ecm_mode","intercellular_gap"),"overlaps_cell_bounds":bool(n)})
    dataset = SpatialDataset(frame,dict(FIELDS),expression,"µm",path,None,report,
                             morphology_columns=list(MORPHOLOGY),
                             column_roles=build_column_roles(list(frame.columns),FIELDS,expression,MORPHOLOGY),
                             metadata={**summary,"active_roi_id":annotation.annotation_id,"source_format":"MODULE3_SEGMENTATION",
                                       "auto_extracted_from_slide":True,
                                       "active_roi_name":annotation.name,"roi_cell_count":n,"phenotype_gates":gates},
                             regions=regions)
    data = CellSegmentationLayerData(xy,types,{},cell_polygons,nucleus_polygons,"module3_segmentation")
    return data,dataset
