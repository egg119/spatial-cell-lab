"""Desktop application entry point."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from spatial_protein_app.ui.wsi_window import WsiWindow as MainWindow
from spatial_protein_app.utils.logging import configure_logging


def main() -> int:
    """Start the Qt application with a user-accessible local log file."""

    # Only the development launcher sets this; packaged/runtime defaults remain intact.
    log_directory = Path(os.environ.get("SPATIAL_DEV_LOG_DIR", str(Path.cwd() / "logs")))
    log_directory.mkdir(parents=True, exist_ok=True)
    configure_logging(log_directory / "application.log")
    application = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
