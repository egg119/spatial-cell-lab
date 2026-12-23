"""Lazy non-modal host for the unchanged 14-card analysis workspace."""

from spatial_protein_app.ui.main_window import MainWindow


class AnalysisWindow(MainWindow):
    """User close hides it; closing the WSI shell retires it."""

    def __init__(self):
        super().__init__(lazy=True)
        self.shutdown = False
        self.setWindowTitle('空间蛋白与细胞邻域分析工作台')

    def __getattr__(self,name):
        if name in {'heatmap_panel','kmeans_panel','hop_panel','spatial_analysis_panel','batch_analysis_panel'}:
            self.ensure_cards()
            if name in vars(self):
                return vars(self)[name]
        raise AttributeError(name)

    def closeEvent(self, event):
        if not self.shutdown:
            self.hide()
            event.ignore()
        else:
            super().closeEvent(event)
