"""Custom PySide6 widgets for video preview, drag-and-drop, and queue management."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".m4v",
    ".wmv",
    ".flv",
    ".mpg",
    ".mpeg",
    ".ts",
}


def extract_video_paths_from_urls(urls) -> List[str]:
    """Filter dropped QUrl items down to supported local video files."""
    valid: List[str] = []
    for url in urls:
        if not url.isLocalFile():
            continue
        p = Path(url.toLocalFile())
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
            valid.append(str(p))
    return valid


def numpy_rgb_to_qpixmap(rgb_uint8: np.ndarray) -> QPixmap:
    """Convert contiguous RGB uint8 numpy array to QPixmap safely."""
    arr = np.ascontiguousarray(rgb_uint8)
    h, w, ch = arr.shape
    bytes_per_line = ch * w
    qimg = QImage(arr.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class VideoPreviewCanvas(QFrame):
    """Drag-and-drop enabled video preview canvas with empty state and aspect-ratio scaling."""

    files_dropped = Signal(list)
    select_clicked = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("PreviewCanvas")
        self.setAcceptDrops(True)
        self.setMinimumHeight(340)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._current_pixmap: QPixmap | None = None

        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(12, 12, 12, 12)

        # Page 0: Empty Drop Zone
        self._empty_widget = QWidget()
        empty_layout = QVBoxLayout(self._empty_widget)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.setSpacing(10)

        icon_badge = QLabel("AI VIDEO MATTING")
        icon_badge.setObjectName("DropBadge")
        icon_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title = QLabel("Drag & Drop Video Files Here")
        title.setObjectName("DropTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        subtitle = QLabel("Supports MP4, MOV, MKV, AVI, WebM  •  Single video or batch queue")
        subtitle.setObjectName("DropSubtitle")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)

        browse_btn = QPushButton("Browse Video Files")
        browse_btn.setObjectName("PrimaryButton")
        browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        browse_btn.setFixedWidth(180)
        browse_btn.clicked.connect(self.select_clicked.emit)

        empty_layout.addWidget(icon_badge, 0, Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(title)
        empty_layout.addWidget(subtitle)
        empty_layout.addSpacing(6)
        empty_layout.addWidget(browse_btn, 0, Qt.AlignmentFlag.AlignCenter)

        # Page 1: Active Video Frame Display
        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._image_label.setStyleSheet("background: transparent;")

        self._stack.addWidget(self._empty_widget)
        self._stack.addWidget(self._image_label)
        self._stack.setCurrentIndex(0)

    def clear_preview(self) -> None:
        self._current_pixmap = None
        self._image_label.clear()
        self._stack.setCurrentIndex(0)

    def set_frame_rgb(self, rgb_uint8: np.ndarray) -> None:
        self._current_pixmap = numpy_rgb_to_qpixmap(rgb_uint8)
        self._stack.setCurrentIndex(1)
        self._update_scaled_pixmap()

    def _update_scaled_pixmap(self) -> None:
        if self._current_pixmap is None or self._current_pixmap.isNull():
            return
        target = self._image_label.size()
        if target.width() <= 2 or target.height() <= 2:
            return
        scaled = self._current_pixmap.scaled(
            target,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._image_label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_scaled_pixmap()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls() and extract_video_paths_from_urls(event.mimeData().urls()):
            self.setProperty("dragActive", True)
            self.style().unpolish(self)
            self.style().polish(self)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self.setProperty("dragActive", False)
        self.style().unpolish(self)
        self.style().polish(self)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.setProperty("dragActive", False)
        self.style().unpolish(self)
        self.style().polish(self)
        paths = extract_video_paths_from_urls(event.mimeData().urls())
        if paths:
            self.files_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            event.ignore()


class BatchQueueWidget(QFrame):
    """Compact batch video queue showing pending, active, and completed jobs."""

    selection_changed = Signal(str)
    add_requested = Signal()
    queue_changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("CardPanel")
        self._items_by_path: dict[str, QListWidgetItem] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("Video Queue")
        title.setObjectName("SectionTitle")
        self._count_label = QLabel("0 videos")
        self._count_label.setObjectName("MutedLabel")

        self._btn_add = QPushButton("+ Add")
        self._btn_add.setObjectName("SecondaryButton")
        self._btn_add.setFixedHeight(26)
        self._btn_add.clicked.connect(self.add_requested.emit)

        self._btn_remove = QPushButton("Remove")
        self._btn_remove.setObjectName("SecondaryButton")
        self._btn_remove.setFixedHeight(26)
        self._btn_remove.clicked.connect(self.remove_selected)

        self._btn_clear = QPushButton("Clear")
        self._btn_clear.setObjectName("SecondaryButton")
        self._btn_clear.setFixedHeight(26)
        self._btn_clear.clicked.connect(self.clear_all)

        header.addWidget(title)
        header.addSpacing(8)
        header.addWidget(self._count_label)
        header.addStretch()
        header.addWidget(self._btn_add)
        header.addWidget(self._btn_remove)
        header.addWidget(self._btn_clear)

        self.list_widget = QListWidget()
        self.list_widget.setObjectName("QueueList")
        self.list_widget.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list_widget.setMinimumHeight(88)
        self.list_widget.setMaximumHeight(130)
        self.list_widget.currentItemChanged.connect(self._on_current_changed)

        layout.addLayout(header)
        layout.addWidget(self.list_widget)

    def _on_current_changed(self, current: QListWidgetItem | None, _prev) -> None:
        if current is not None:
            path = current.data(Qt.ItemDataRole.UserRole)
            if path:
                self.selection_changed.emit(path)

    def add_videos(self, paths: List[str], metadata_lookup: dict[str, str] | None = None) -> List[str]:
        added: List[str] = []
        for path in paths:
            norm = str(Path(path))
            if norm in self._items_by_path:
                continue
            meta = (metadata_lookup or {}).get(norm, "Ready")
            item = QListWidgetItem(f"{Path(norm).name}   —   {meta}")
            item.setData(Qt.ItemDataRole.UserRole, norm)
            item.setData(Qt.ItemDataRole.UserRole + 1, meta)
            self.list_widget.addItem(item)
            self._items_by_path[norm] = item
            added.append(norm)

        if added and self.list_widget.currentRow() < 0:
            self.list_widget.setCurrentRow(0)
        elif added:
            self.list_widget.setCurrentItem(self._items_by_path[added[0]])

        self._update_count()
        if added:
            self.queue_changed.emit()
        return added

    def set_status(self, path: str, status_text: str) -> None:
        norm = str(Path(path))
        item = self._items_by_path.get(norm)
        if item is not None:
            item.setText(f"{Path(norm).name}   —   {status_text}")

    def all_paths(self) -> List[str]:
        return [
            self.list_widget.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.list_widget.count())
        ]

    def set_controls_enabled(self, enabled: bool) -> None:
        self._btn_add.setEnabled(enabled)
        self._btn_remove.setEnabled(enabled)
        self._btn_clear.setEnabled(enabled)

    def remove_selected(self) -> None:
        row = self.list_widget.currentRow()
        if row < 0:
            return
        item = self.list_widget.takeItem(row)
        if item is not None:
            path = item.data(Qt.ItemDataRole.UserRole)
            self._items_by_path.pop(path, None)
        self._update_count()
        self.queue_changed.emit()

    def clear_all(self) -> None:
        self.list_widget.clear()
        self._items_by_path.clear()
        self._update_count()
        self.queue_changed.emit()

    def _update_count(self) -> None:
        n = self.list_widget.count()
        self._count_label.setText(f"{n} video" if n == 1 else f"{n} videos")
