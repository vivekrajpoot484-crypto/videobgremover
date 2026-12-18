"""Background QThread workers for non-blocking video processing and live AI preview."""

from __future__ import annotations

import logging
import threading
import traceback
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import numpy as np
from PySide6.QtCore import QThread, Signal

from .config import ProcessingConfig

if TYPE_CHECKING:
    from .rvm_engine import JobResult, ProgressUpdate, RVMEngine

LOGGER = logging.getLogger("rvm_app.worker")


@dataclass
class BatchSummary:
    """Result summary after completing or stopping a batch queue."""

    completed: List[JobResult]
    stopped: bool
    failed_count: int


class VideoProcessingWorker(QThread):
    """Runs single or batch RVM jobs on a dedicated worker thread."""

    job_started = Signal(int, int, str)  # index, total_jobs, input_path
    progress_updated = Signal(object)  # ProgressUpdate
    preview_ready = Signal(object)  # np.ndarray RGB uint8
    job_finished = Signal(int, object)  # index, JobResult
    job_failed = Signal(int, str, str)  # index, input_path, error_message
    batch_finished = Signal(object)  # BatchSummary

    def __init__(
        self,
        engine: RVMEngine,
        input_paths: List[str],
        cfg: ProcessingConfig,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self.input_paths = list(input_paths)
        self.cfg = cfg
        self._cancel_event = threading.Event()

    def request_stop(self) -> None:
        """Signal the active job and batch loop to stop cleanly."""
        self._cancel_event.set()

    def run(self) -> None:
        completed: List[JobResult] = []
        failed_count = 0
        total_jobs = len(self.input_paths)

        for idx, input_path in enumerate(self.input_paths):
            if self._cancel_event.is_set():
                break

            self.job_started.emit(idx, total_jobs, input_path)
            try:
                result = self.engine.process_video(
                    input_path=input_path,
                    cfg=self.cfg,
                    cancel_event=self._cancel_event,
                    progress_cb=self.progress_updated.emit,
                    preview_cb=self.preview_ready.emit,
                )
                completed.append(result)
                self.job_finished.emit(idx, result)
                if result.stopped_early:
                    break
            except Exception as exc:
                failed_count += 1
                LOGGER.exception("Failed processing %s", input_path)
                err_msg = f"{exc}\n{traceback.format_exc(limit=2)}"
                self.job_failed.emit(idx, input_path, str(exc))
                LOGGER.debug("Worker traceback: %s", err_msg)

        self.batch_finished.emit(
            BatchSummary(
                completed=completed,
                stopped=self._cancel_event.is_set(),
                failed_count=failed_count,
            )
        )


class SingleFramePreviewWorker(QThread):
    """Generates a single-frame RVM matte preview asynchronously without freezing the GUI."""

    preview_ready = Signal(object)  # np.ndarray RGB uint8
    preview_failed = Signal(str)

    def __init__(
        self,
        engine: RVMEngine,
        frame_rgb: np.ndarray,
        cfg: ProcessingConfig,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self.frame_rgb = frame_rgb.copy()
        self.cfg = cfg

    def run(self) -> None:
        try:
            preview_rgb = self.engine.preview_single_frame(self.frame_rgb, self.cfg)
            self.preview_ready.emit(preview_rgb)
        except Exception as exc:
            LOGGER.exception("Preview generation failed")
            self.preview_failed.emit(str(exc))
