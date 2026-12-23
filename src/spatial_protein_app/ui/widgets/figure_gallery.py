"""Independent existing figures arranged in a readable two/three-column grid."""

from __future__ import annotations

from textwrap import fill

from PySide6.QtWidgets import QGridLayout, QSizePolicy, QWidget

from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget


class FigureGallery(QWidget):
    def __init__(self, parent: QWidget | None = None, *, columns: int | None = None, plot_height: int = 450) -> None:
        super().__init__(parent)
        self.plots: list[ResponsiveFigureWidget] = []
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(12)
        self._count = 0
        self.columns = columns
        self.plot_height = plot_height

    def first_plot(self) -> ResponsiveFigureWidget:
        if not self.plots:
            self.plots.append(ResponsiveFigureWidget(self))
        return self.plots[0]

    def set_figures(self, figures) -> None:
        from spatial_protein_app.ui.widgets.trspa_layout import hover_figures
        while len(self.plots) < len(figures):
            self.plots.append(ResponsiveFigureWidget(self))
        columns = self.columns or (3 if len(figures) >= 5 else min(2, max(1, len(figures))))
        for index, plot in enumerate(self.plots):
            self.grid.removeWidget(plot)
            plot.setVisible(index < len(figures))
            if index < len(figures):
                self.grid.addWidget(plot, index // columns, index % columns)
                plot.setMinimumHeight(self.plot_height)
                figure = figures[index]
                if columns > 1:
                    # Long full-size provenance notes must not force a small
                    # embedded axes into a sliver. Text/values are retained.
                    for axes in figure.axes:
                        axes.set_title(fill(axes.get_title().replace("\n", " "), 42 if columns == 2 else 32), fontsize=9)
                        axes.tick_params(labelsize=8)
                        axes.xaxis.label.set_size(9)
                        axes.yaxis.label.set_size(9)
                        for text in axes.texts:
                            text.set_text(fill(text.get_text().replace("\n", " "), 48 if columns == 2 else 34))
                            text.set_fontsize(6.5)
                            text.set_in_layout(False)
                plot.set_figure(figure)
                hover_figures(plot)
                plot.toolbar.hide()
                if not hasattr(plot.open_figure_button, "hover_action"):
                    from spatial_protein_app.ui.widgets.trspa_layout import HoverFigureAction
                    plot.open_figure_button.hover_action = HoverFigureAction(plot.open_figure_button)
        self._count = len(figures)

    def clear(self) -> None:
        for plot in self.plots:
            # Independent Viewer snapshots remain readable after parameter or
            # dataset invalidation (the accepted nearest-neighbor contract).
            # Their owning window, not the embedded gallery, retires them.
            plot.canvas.figure.clear()
            plot.canvas._draw_pending = False
            plot.open_figure_button.set_figure_available(False)
            plot.hide()
        self._count = 0
