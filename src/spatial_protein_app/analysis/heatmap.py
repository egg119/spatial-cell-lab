"""Reproducible protein-expression point and grid visualisation preparation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
from scipy.ndimage import gaussian_filter

from spatial_protein_app.analysis.common import SpatialInput, filter_frame
from spatial_protein_app.visualization.cytomap_style import (
    get_cytomap_continuous_cmap,
    get_cytomap_norm,
)

matplotlib.use("Agg")

GridAggregation = Literal["mean", "median", "sum", "max"]


@dataclass(slots=True)
class PointExpressionData:
    """Filtered, finite point data and provenance needed for expression plotting."""

    frame: pd.DataFrame
    x_column: str
    y_column: str
    expression_column: str
    missing_count: int
    parameters: dict[str, object] = field(default_factory=dict)

    @property
    def expression_range(self) -> tuple[float, float]:
        """Return finite expression bounds, or NaNs when no values remain."""

        values = self.frame["_expression_value"].to_numpy(dtype=float)
        if not len(values):
            return (float("nan"), float("nan"))
        return (float(values.min()), float(values.max()))


@dataclass(slots=True)
class GridAggregationResult:
    """Regular expression grid where empty cells remain NaN, never imputed zero."""

    values: np.ndarray
    counts: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray
    table: pd.DataFrame
    aggregation: GridAggregation
    parameters: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class ExpressionPlotResult:
    """Figure plus display-only sampling and colour-range metadata."""

    figure: Figure
    axes: Axes
    color_range: tuple[float, float]
    display_point_count: int
    parameters: dict[str, object]


def create_point_expression_data(
    data: SpatialInput,
    *,
    x_column: str,
    y_column: str,
    expression_column: str,
    sample_ids: list[str] | None = None,
    cell_types: list[str] | None = None,
    roi_ids: list[str] | None = None,
    log1p: bool = False,
) -> PointExpressionData:
    """Filter and validate point expression values without modifying the input dataset."""

    frame = filter_frame(data, sample_ids=sample_ids, cell_types=cell_types, roi_ids=roi_ids)
    required = [x_column, y_column, expression_column]
    missing_columns = [column for column in required if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Selected column(s) do not exist: {', '.join(missing_columns)}")
    numeric = frame.loc[:, required].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1)
    missing_count = int((~finite).sum())
    valid = frame.loc[finite].copy()
    valid["_plot_x"] = numeric.loc[finite, x_column].to_numpy()
    valid["_plot_y"] = numeric.loc[finite, y_column].to_numpy()
    values = numeric.loc[finite, expression_column].to_numpy(dtype=float)
    if log1p and np.any(values < 0):
        raise ValueError("log1p cannot be applied because selected expression values include negatives.")
    valid["_expression_value"] = np.log1p(values) if log1p else values
    parameters: dict[str, object] = {
        "x_column": x_column,
        "y_column": y_column,
        "expression_column": expression_column,
        "sample_ids": sample_ids or [],
        "cell_types": cell_types or [],
        "roi_ids": roi_ids or [],
        "log1p": log1p,
        "input_rows": len(frame),
        "valid_rows": len(valid),
        "missing_or_invalid_rows": missing_count,
    }
    return PointExpressionData(valid, x_column, y_column, expression_column, missing_count, parameters)


def aggregate_expression_grid(
    point_data: PointExpressionData,
    *,
    aggregation: GridAggregation = "mean",
    bin_size: float | None = None,
    grid_shape: tuple[int, int] | None = None,
) -> GridAggregationResult:
    """Aggregate valid points into a regular grid using bin size or requested bin count."""

    if aggregation not in {"mean", "median", "sum", "max"}:
        raise ValueError("Aggregation must be one of: mean, median, sum, max.")
    if point_data.frame.empty:
        raise ValueError("No valid points are available for grid aggregation.")
    if (bin_size is None) == (grid_shape is None):
        raise ValueError("Specify exactly one of bin_size or grid_shape.")
    x = point_data.frame["_plot_x"].to_numpy(dtype=float)
    y = point_data.frame["_plot_y"].to_numpy(dtype=float)
    values = point_data.frame["_expression_value"].to_numpy(dtype=float)
    x_edges, y_edges = _grid_edges(x, y, bin_size, grid_shape)
    x_bin = np.clip(np.digitize(x, x_edges, right=False) - 1, 0, len(x_edges) - 2)
    y_bin = np.clip(np.digitize(y, y_edges, right=False) - 1, 0, len(y_edges) - 2)
    binned = pd.DataFrame({"x_bin": x_bin, "y_bin": y_bin, "value": values})
    grouped = binned.groupby(["y_bin", "x_bin"], observed=True)["value"]
    aggregated = getattr(grouped, aggregation)()
    counts = grouped.size()
    grid = np.full((len(y_edges) - 1, len(x_edges) - 1), np.nan, dtype=float)
    count_grid = np.zeros_like(grid, dtype=int)
    for (y_index, x_index), value in aggregated.items():
        grid[int(y_index), int(x_index)] = float(value)
        count_grid[int(y_index), int(x_index)] = int(counts.loc[(y_index, x_index)])
    table = _grid_table(grid, count_grid, x_edges, y_edges)
    parameters = dict(point_data.parameters)
    parameters.update(
        {
            "aggregation": aggregation,
            "bin_size": bin_size,
            "grid_shape": list(grid_shape) if grid_shape else None,
            "empty_cells_are_nan": True,
        }
    )
    return GridAggregationResult(grid, count_grid, x_edges, y_edges, table, aggregation, parameters)


def smooth_expression_grid(grid: GridAggregationResult, sigma: float) -> GridAggregationResult:
    """Gaussian-smooth populated cells while retaining NaNs where no local support exists."""

    if sigma <= 0:
        raise ValueError("Gaussian sigma must be greater than zero.")
    populated = np.isfinite(grid.values)
    numerator = gaussian_filter(np.where(populated, grid.values, 0.0), sigma=sigma)
    denominator = gaussian_filter(populated.astype(float), sigma=sigma)
    smoothed = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > np.finfo(float).eps,
    )
    table = _grid_table(smoothed, grid.counts, grid.x_edges, grid.y_edges)
    parameters = dict(grid.parameters)
    parameters.update({"gaussian_sigma": sigma, "smoothed": True})
    return GridAggregationResult(
        smoothed, grid.counts.copy(), grid.x_edges.copy(), grid.y_edges.copy(), table, grid.aggregation, parameters
    )


def build_expression_plot(
    data: PointExpressionData | GridAggregationResult,
    *,
    mode: Literal["points", "grid"],
    cmap: str | Colormap | None = None,
    percentile_clip: tuple[float, float] | None = None,
    color_range: tuple[float, float] | None = None,
    point_size: float = 4.0,
    alpha: float = 0.75,
    invert_y: bool = False,
    equal_aspect: bool = True,
    max_display_points: int = 500_000,
    random_state: int = 42,
    coordinate_unit: str | None = None,
) -> ExpressionPlotResult:
    """Build a static scientific plot and retain display-only downsampling metadata."""

    resolved_cmap = get_cytomap_continuous_cmap() if cmap is None or cmap == "cytomap_jet" else cmap
    figure = Figure(figsize=(7.5, 6.0), constrained_layout=True)
    axes = figure.add_subplot(111)
    if mode == "points":
        if not isinstance(data, PointExpressionData):
            raise TypeError("Point mode requires PointExpressionData.")
        full_values = data.frame["_expression_value"].to_numpy(dtype=float)
        displayed = _display_sample(data.frame, max_display_points, random_state)
        values = displayed["_expression_value"].to_numpy(dtype=float)
        if not len(values):
            raise ValueError("No valid points are available to plot.")
        limits = _color_limits(full_values, color_range, percentile_clip)
        artist: Any = axes.scatter(
            displayed["_plot_x"],
            displayed["_plot_y"],
            c=values,
            s=point_size,
            alpha=alpha,
            cmap=resolved_cmap,
            vmin=limits[0],
            vmax=limits[1],
            linewidths=0,
            rasterized=len(displayed) > 50_000,
        )
        display_count = len(displayed)
        title = f"Point expression: {data.expression_column}"
    elif mode == "grid":
        if not isinstance(data, GridAggregationResult):
            raise TypeError("Grid mode requires GridAggregationResult.")
        finite = data.values[np.isfinite(data.values)]
        if not len(finite):
            raise ValueError("No populated grid cells are available to plot.")
        limits = _color_limits(finite, color_range, percentile_clip)
        artist = axes.pcolormesh(
            data.x_edges,
            data.y_edges,
            data.values,
            shading="auto",
            cmap=resolved_cmap,
            vmin=limits[0],
            vmax=limits[1],
        )
        display_count = int(np.isfinite(data.values).sum())
        title = f"Grid expression ({data.aggregation})"
    else:
        raise ValueError("Mode must be 'points' or 'grid'.")
    figure.colorbar(artist, ax=axes, label="Expression value")
    axes.set_title(title)
    unit_label = "coordinate units" if not coordinate_unit or coordinate_unit.casefold() == "unknown" else coordinate_unit
    axes.set_xlabel(f"X ({unit_label})")
    axes.set_ylabel(f"Y ({unit_label})")
    if equal_aspect:
        axes.set_aspect("equal", adjustable="box")
    if invert_y:
        axes.invert_yaxis()
    parameters: dict[str, object] = {
        "mode": mode,
        "visualization_style": "cytomap_compatible",
        "colormap": getattr(resolved_cmap, "name", str(resolved_cmap)),
        "cmap": getattr(resolved_cmap, "name", str(resolved_cmap)),
        "color_vmin": limits[0],
        "color_vmax": limits[1],
        "percentile_clip": list(percentile_clip) if percentile_clip else None,
        "color_range": list(limits),
        "point_size": point_size,
        "alpha": alpha,
        "invert_y": invert_y,
        "equal_aspect": equal_aspect,
        "max_display_points": max_display_points,
        "random_state": random_state,
        "coordinate_unit": coordinate_unit or "unknown",
    }
    return ExpressionPlotResult(figure, axes, limits, display_count, parameters)


def parameters_as_dict(result: PointExpressionData | GridAggregationResult) -> dict[str, object]:
    """Return a defensive parameter snapshot for JSON exports and analysis records."""

    return dict(result.parameters)


def _grid_edges(
    x: np.ndarray,
    y: np.ndarray,
    bin_size: float | None,
    grid_shape: tuple[int, int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute inclusive, non-degenerate grid edges."""

    if bin_size is not None:
        if not np.isfinite(bin_size) or bin_size <= 0:
            raise ValueError("Bin size must be a finite value greater than zero.")
        return _edges_from_size(x, bin_size), _edges_from_size(y, bin_size)
    assert grid_shape is not None
    if len(grid_shape) != 2 or any(value <= 0 for value in grid_shape):
        raise ValueError("grid_shape must contain two positive integers.")
    return _edges_from_count(x, grid_shape[0]), _edges_from_count(y, grid_shape[1])


def _edges_from_size(values: np.ndarray, bin_size: float) -> np.ndarray:
    lower = float(values.min())
    upper = float(values.max())
    if np.isclose(lower, upper):
        upper = lower + bin_size
    return np.arange(lower, upper + bin_size * 1.000001, bin_size)


def _edges_from_count(values: np.ndarray, count: int) -> np.ndarray:
    lower = float(values.min())
    upper = float(values.max())
    if np.isclose(lower, upper):
        upper = lower + 1.0
    return np.linspace(lower, upper, count + 1)


def _grid_table(values: np.ndarray, counts: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray) -> pd.DataFrame:
    """Return a long-form grid table suitable for interoperable CSV export."""

    y_index, x_index = np.indices(values.shape)
    return pd.DataFrame(
        {
            "x_bin": x_index.ravel(),
            "y_bin": y_index.ravel(),
            "x_min": x_edges[x_index.ravel()],
            "x_max": x_edges[x_index.ravel() + 1],
            "y_min": y_edges[y_index.ravel()],
            "y_max": y_edges[y_index.ravel() + 1],
            "value": values.ravel(),
            "point_count": counts.ravel(),
        }
    )


def _display_sample(frame: pd.DataFrame, maximum: int, random_state: int) -> pd.DataFrame:
    """Deterministically downsample only the rendered point layer."""

    if maximum <= 0:
        raise ValueError("max_display_points must be greater than zero.")
    if len(frame) <= maximum:
        return frame
    return frame.sample(n=maximum, random_state=random_state).sort_index()


def _color_limits(
    values: np.ndarray,
    manual: tuple[float, float] | None,
    percentile: tuple[float, float] | None,
) -> tuple[float, float]:
    """Compute stable display limits without changing underlying expression values."""

    if manual is not None:
        lower, upper = manual
    elif percentile is not None:
        lower, upper = np.percentile(values, percentile)
    else:
        norm = get_cytomap_norm(values)
        assert norm.vmin is not None and norm.vmax is not None
        return float(norm.vmin), float(norm.vmax)
    norm = get_cytomap_norm(values, vmin=float(lower), vmax=float(upper))
    assert norm.vmin is not None and norm.vmax is not None
    return float(norm.vmin), float(norm.vmax)
