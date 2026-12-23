"""UI-only registry of completed spatial Results; no analysis entry points."""
from __future__ import annotations

from dataclasses import dataclass

from matplotlib.figure import Figure
from PySide6.QtCore import QObject, Signal

TITLES = {"connections": "细胞连接分析图", "nearest_neighbor": "细胞最小距离计算",
          "local_pair_mixing": "细胞间的拓扑相关性分析图", "protein_expression": "蛋白表达可视化",
          "cell_density": "细胞密度热图", "grid_cooccurrence": "样方相关性分析", "ripley": "计算Ripley's K 函数",
          "kmeans": "邻域聚类", "tumor_immune_boundary": "肿瘤-免疫边界分析", "spatial_colocalization": "空间共定位指数"}


def dataset_token(dataset):
    if dataset is None:
        return None
    from spatial_protein_app.ui.neighborhood_interaction_panel import input_token
    return input_token(dataset), repr(dataset.metadata), repr(dataset.expression_columns)


@dataclass
class OverlayLayer:
    key: str
    title: str
    result: object
    figure: Figure
    axes_index: int = 0
    owner: object = None
    result_attribute: str = "result"
    related_results: tuple = ()
    numeric_grid: object = None


def _figure(plot):
    return plot.canvas.figure


def completed_layers(key, panel):
    """Snapshot handles only after completion, never build a scientific Result.

    Nearest per-A figures are a pure projection of captured endpoint tables;
    there is no nearest-neighbor search or new statistic here.
    """
    def layer(name, title, result, figure, axes=0, owner=panel, attribute="result"):
        return OverlayLayer(name, title, result, figure, axes, owner, attribute)
    result = getattr(panel, "result", None)
    if key == "connections":
        result = panel.connection_result
        return [layer("map", "细胞连接空间图", result, _figure(panel.connection_plots["cell_connections"]),
                      attribute="connection_result")] if result is not None else []
    if key == "protein_expression":
        results = getattr(panel, "expression_results", {})
        if panel.plot is None:
            return []
        if results:
            layers = []
            for column,value in results.items():
                item = layer(column, column, value[2], value[2].figure, attribute="expression_results")
                item.numeric_grid = value[1] if value[1] is not None else value[0]
                layers.append(item)
            return layers
        item = layer("protein", "已完成的蛋白表达", panel.plot, panel.plot.figure, attribute="plot")
        item.numeric_grid = panel.smoothed_grid if panel.smoothed_grid is not None else panel.grid
        return [item]
    if key == "nearest_neighbor":
        if result is None:
            return []
        from spatial_protein_app.ui.selection_figures import nearest_selection_map
        from spatial_protein_app.visualization.spatial_proximity_plots import build_nearest_connections_plot
        pairs = getattr(panel, "pair_results", ()) or (result,)
        combined = layer("all", "全部已选 A 汇总连线", result, nearest_selection_map(pairs))
        combined.related_results = pairs
        return [combined] + [
            layer(f"A_{i}", str(part.parameters["source_population"]), part,
                  build_nearest_connections_plot(part), attribute="pair_results" if getattr(panel, "pair_results", ()) else "result")
            for i, part in enumerate(pairs)]
    if key == "spatial_colocalization":
        layers = []
        if result is not None:
            layers.append(layer("cell", "细胞 ECM Voronoi 邻域图", result, _figure(panel.neighborhood_map)))
        protein = panel.protein_panel
        if protein.result is not None and protein.result.spatial_score is not None:
            layers.append(layer("protein", "多蛋白共同富集空间图（0–1）", protein.result, _figure(protein.spatial_plot), owner=protein))
        return layers
    if result is None:
        return []
    if key == "ripley" and not hasattr(result, "window_cells"):
        return []  # Compatibility forwarded Method results are not Ripley.
    if key == "cell_density":
        figure = _figure(panel.density_plot)
        axes = [i for i, ax in enumerate(figure.axes) if ax.get_label() != "<colorbar>"]
        return [layer(f"type_{i}", label, result, figure, axes[i]) for i, label in enumerate(result.types)]
    if key == "kmeans":
        return [layer(name, title, result, _figure(panel.plots[name])) for name, title in
                (("neighborhood_spatial", "邻域聚类散点图"), ("neighborhood_voronoi", "邻域 Voronoi 分区图"))]
    plot = {"local_pair_mixing": lambda: panel.plots["local_association_map"],
            "grid_cooccurrence": lambda: panel.plots["grid_cooccurrence_map"],
            "ripley": lambda: panel.spatial_plot,
            "tumor_immune_boundary": lambda: panel.spatial_plot}[key]()
    return [layer("map", "空间分布图", result, _figure(plot))]


class OverlaySourceRegistry(QObject):
    changed = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.panels = {}
        self.entries = {}
        self.dataset = None
        self.tokens = {}

    def connect_panels(self, panels):
        for key in TITLES:
            panel = panels[key]
            self.panels[key] = panel
            panel.result_ready.connect(lambda _value, key=key: self.refresh(key))
            panel.result_invalidated.connect(lambda key=key: self.refresh(key))
            if key == "kmeans":
                panel.display_changed.connect(lambda _value, key=key: self.refresh(key))
            if key == "spatial_colocalization":
                panel.protein_panel.result_ready.connect(lambda _value, key=key: self.refresh(key))
                panel.protein_panel.result_invalidated.connect(lambda key=key: self.refresh(key))

    def set_dataset(self, dataset):
        self.dataset = dataset
        self.entries.clear()
        self.tokens.clear()
        self.changed.emit("")

    def refresh(self, key):
        if getattr(self, "_ui_disposed", False):
            return
        panel = self.panels[key]
        layers = completed_layers(key, panel) if panel.dataset is self.dataset and self.dataset is not None else []
        # A stale controller's former visible artists are never validity evidence.
        layers = [item for item in layers if item.figure.axes and self._same_result(item)
                  and item.figure.axes[item.axes_index].name != "3d"]
        if layers:
            self.entries[key] = layers
            self.tokens[key] = dataset_token(self.dataset)
        else:
            self.entries.pop(key, None)
            self.tokens.pop(key, None)
        self.changed.emit(key)

    @staticmethod
    def _same_result(layer):
        if layer.related_results:
            current = getattr(layer.owner, "pair_results", ()) or (layer.owner.result,)
            return len(current) == len(layer.related_results) and all(
                actual is captured for actual, captured in zip(current, layer.related_results, strict=True))
        value = getattr(layer.owner, layer.result_attribute, None)
        if layer.result_attribute == "pair_results":
            return any(item is layer.result for item in value)
        if layer.result_attribute == "expression_results":
            return any(item[2] is layer.result for item in value.values())
        if getattr(layer.owner, "spatial_plot", None) is not None and layer.key == "protein":
            return value is layer.result and value.spatial_score is not None
        return value is layer.result

    def is_current(self, key, layer):
        return (self.dataset is not None and any(item is layer for item in self.entries.get(key, ())) and self._same_result(layer)
                and self.tokens.get(key) == dataset_token(self.dataset))

    def valid(self, key, layer):
        valid = self.is_current(key, layer)
        # Looking at an older layer must not discard a newer valid result
        # published for the same card.
        if not valid and any(item is layer for item in self.entries.get(key, ())):
            self.entries.pop(key, None)
            self.tokens.pop(key, None)
            self.changed.emit(key)
        return valid
