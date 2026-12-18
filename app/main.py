"""Entry point for RVM Studio desktop application."""

from __future__ import annotations

import logging
import os
import sys
import traceback
from logging.handlers import RotatingFileHandler

# Keep all cache/temp paths off C: when possible and ensure strict offline operation.
os.environ.setdefault("TORCH_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from PySide6.QtWidgets import QApplication, QMessageBox

from .config import LOGS_DIR, ensure_project_dirs


def _configure_logging() -> None:
    ensure_project_dirs()
    log_file = LOGS_DIR / "app.log"
    handler = RotatingFileHandler(log_file, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
    console = logging.StreamHandler(sys.stdout)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    handler.setFormatter(fmt)
    console.setFormatter(fmt)

    root = logging.getLogger("rvm_app")
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    root.addHandler(console)


def main() -> int:
    _configure_logging()
    logging.getLogger("rvm_app").info("Launching RVM Studio desktop application")
    app = QApplication(sys.argv)
    app.setApplicationName("RVM Studio")
    app.setOrganizationName("LocalAI")
    try:
        from .main_window import RVMStudioWindow

        window = RVMStudioWindow()
        window.show()
        return app.exec()
    except Exception:
        tb = traceback.format_exc()
        logging.getLogger("rvm_app").critical("Fatal startup error:\n%s", tb)
        QMessageBox.critical(None, "RVM Studio Startup Error", tb)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
