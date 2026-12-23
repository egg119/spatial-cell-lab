"""Run the development GUI under pythonw and persist otherwise invisible startup errors."""

from __future__ import annotations

import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def record_startup_error(error: BaseException, project_root: Path = PROJECT_ROOT) -> Path:
    """Append a timestamped traceback to the project startup-error log."""

    log_directory = (Path(os.environ.get("SPATIAL_DEV_LOG_DIR", str(project_root.parent / "codex__run" / project_root.name / "logs")))
                     if project_root == PROJECT_ROOT else project_root / "logs")
    log_directory.mkdir(parents=True, exist_ok=True)
    log_path = log_directory / "startup_error.log"
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(f"[{datetime.now().astimezone().isoformat()}] GUI startup failed\n")
        traceback.print_exception(type(error), error, error.__traceback__, file=stream)
        stream.write("\n")
    return log_path


def run_gui(project_root: Path = PROJECT_ROOT) -> int:
    """Import and run the existing GUI entry point from the local source tree."""

    source_directory = project_root / "src"
    source_path = str(source_directory)
    if source_path not in sys.path:
        sys.path.insert(0, source_path)

    from spatial_protein_app.app import main as application_main

    return application_main()


def main() -> int:
    """Run the GUI and convert invisible pythonw failures into a diagnostic log."""

    try:
        sys.path.insert(0, str(PROJECT_ROOT))
        from dev_tools.run_paths import configure_process, new_run

        configure_process(new_run("scratch", "gui"))
        return run_gui()
    except BaseException as error:
        try:
            record_startup_error(error)
        except OSError:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
