"""Main dark-themed desktop application window for RVM Video Background Remover."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .config import (
    INPUT_DIR,
    OUTPUT_DIR,
    PRESET_LABELS,
    BackgroundMode,
    ProcessingConfig,
    load_settings,
    resolve_ffmpeg_binaries,
    save_settings,
)
from .ffmpeg_utils import VideoInfo, probe_video
from .widgets import BatchQueueWidget, VideoPreviewCanvas, extract_video_paths_from_urls
from .worker import BatchSummary, SingleFramePreviewWorker, VideoProcessingWorker

if TYPE_CHECKING:
    from .rvm_engine import DeviceStatus, ProgressUpdate, RVMEngine

LOGGER = logging.getLogger("rvm_app.gui")

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0F1117;
    color: #E2E8F0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}
QFrame#HeaderBar {
    background-color: #141821;
    border-bottom: 1px solid #232938;
}
QFrame#CardPanel, QFrame#PreviewCanvas {
    background-color: #161A24;
    border: 1px solid #242B3D;
    border-radius: 10px;
}
QFrame#PreviewCanvas[dragActive="true"] {
    border: 2px dashed #3B82F6;
    background-color: #182032;
}
QFrame#SidebarCard {
    background-color: #161A24;
    border: 1px solid #242B3D;
    border-radius: 8px;
}
QLabel#AppTitle {
    font-size: 16px;
    font-weight: 700;
    color: #F8FAFC;
}
QLabel#AppSubtitle {
    font-size: 12px;
    color: #94A3B8;
}
QLabel#SectionTitle {
    font-size: 13px;
    font-weight: 700;
    color: #F1F5F9;
}
QLabel#GroupTitle {
    font-size: 12px;
    font-weight: 700;
    color: #93C5FD;
    text-transform: uppercase;
    letter-spacing: 0.6px;
}
QLabel#MutedLabel {
    color: #94A3B8;
    font-size: 12px;
}
QLabel#DropBadge {
    background-color: #1E293B;
    color: #60A5FA;
    border: 1px solid #2B3A55;
    border-radius: 12px;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.8px;
}
QLabel#DropTitle {
    font-size: 17px;
    font-weight: 600;
    color: #F1F5F9;
}
QLabel#DropSubtitle {
    font-size: 12px;
    color: #94A3B8;
}
QLabel#StatusPillGpu {
    background-color: #0D2922;
    color: #34D399;
    border: 1px solid #164E3E;
    border-radius: 13px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 600;
}
QLabel#StatusPillCpu {
    background-color: #2B2110;
    color: #FBBF24;
    border: 1px solid #4E3916;
    border-radius: 13px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 600;
}
QLabel#MetricValue {
    font-size: 14px;
    font-weight: 700;
    color: #F8FAFC;
}
QPushButton {
    background-color: #1F2533;
    color: #E2E8F0;
    border: 1px solid #2E374B;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #272F40;
    border-color: #3E4B66;
}
QPushButton:pressed {
    background-color: #191E29;
}
QPushButton:disabled {
    background-color: #161A24;
    color: #525E75;
    border-color: #202636;
}
QPushButton#PrimaryButton {
    background-color: #3B82F6;
    color: #FFFFFF;
    border: 1px solid #2563EB;
    font-weight: 700;
    padding: 7px 16px;
}
QPushButton#PrimaryButton:hover {
    background-color: #2563EB;
}
QPushButton#PrimaryButton:disabled {
    background-color: #1E293B;
    color: #64748B;
    border-color: #273244;
}
QPushButton#DangerButton {
    background-color: #991B1B;
    color: #FEE2E2;
    border: 1px solid #DC2626;
    font-weight: 700;
    padding: 7px 16px;
}
QPushButton#DangerButton:hover {
    background-color: #B91C1C;
}
QPushButton#DangerButton:disabled {
    background-color: #1F171A;
    color: #5F4248;
    border-color: #302026;
}
QPushButton#SecondaryButton {
    background-color: #1C212E;
    border: 1px solid #2A3346;
    padding: 4px 10px;
    font-size: 12px;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #10141C;
    color: #F1F5F9;
    border: 1px solid #2A3244;
    border-radius: 6px;
    padding: 5px 8px;
    min-height: 22px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #3B82F6;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 22px;
    border: none;
}
QComboBox::down-arrow {
    width: 0px;
    height: 0px;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid #94A3B8;
}
QComboBox QAbstractItemView {
    background-color: #161A24;
    color: #F1F5F9;
    border: 1px solid #2F384C;
    selection-background-color: #2563EB;
}
QListWidget#QueueList {
    background-color: #10141C;
    border: 1px solid #242B3D;
    border-radius: 6px;
    padding: 4px;
}
QListWidget#QueueList::item {
    padding: 6px 8px;
    border-radius: 4px;
}
QListWidget#QueueList::item:selected {
    background-color: #1E3A5F;
    color: #FFFFFF;
}
QProgressBar {
    background-color: #10141C;
    border: 1px solid #262E40;
    border-radius: 6px;
    height: 14px;
    text-align: center;
    font-size: 11px;
    color: #E2E8F0;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3B82F6, stop:1 #6366F1);
    border-radius: 5px;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #232A3B;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #3B82F6;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #F8FAFC;
    border: 2px solid #3B82F6;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}
QCheckBox {
    spacing: 8px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #3B465E;
    background-color: #10141C;
}
QCheckBox::indicator:checked {
    background-color: #3B82F6;
    border-color: #3B82F6;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
QScrollBar:vertical {
    background: #10141C;
    width: 8px;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #2D364A;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
"""


def _format_seconds(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{rem:02d}"
    return f"{mins:02d}:{rem:02d}"


class RVMStudioWindow(QMainWindow):
    """Desktop GUI for local Robust Video Matting background removal."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("RVM Studio — Local AI Video Background Remover")
        self.resize(1360, 860)
        self.setMinimumSize(1120, 720)
        self.setAcceptDrops(True)
        self.setStyleSheet(DARK_STYLESHEET)

        self.cfg: ProcessingConfig = load_settings()
        self.engine: Optional[RVMEngine] = None
        self.device_status: Optional[DeviceStatus] = None

        self._video_meta_cache: Dict[str, VideoInfo] = {}
        self._active_preview_path: Optional[str] = None
        self._preview_cap: Optional[cv2.VideoCapture] = None
        self._current_frame_rgb: Optional[np.ndarray] = None
        self._last_ai_preview_rgb: Optional[np.ndarray] = None
        self._showing_ai_preview: bool = False
        self._is_playing: bool = False
        self._total_preview_frames: int = 0
        self._preview_fps: float = 30.0

        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._advance_playback_frame)

        self._worker: Optional[VideoProcessingWorker] = None
        self._preview_worker: Optional[SingleFramePreviewWorker] = None

        self._build_ui()
        self._apply_config_to_ui()
        self._update_hardware_pill()
        self._update_controls_state()
        self.lbl_status.setText("Initializing AI engine & detecting CUDA GPU...")
        QTimer.singleShot(80, self._initialize_ai_engine)

    def _initialize_ai_engine(self) -> None:
        """Load PyTorch CUDA and RVM engine after window appears for instant startup."""
        if self.engine is not None:
            return
        QApplication.processEvents()
        try:
            from .rvm_engine import RVMEngine, get_device_status

            self.device_status = get_device_status()
            self.engine = RVMEngine()
            LOGGER.info(
                "AI engine initialized: cuda=%s device=%s vram_mb=%d fp16=%s",
                self.device_status.cuda_available,
                self.device_status.device_name,
                self.device_status.vram_total_mb,
                self.device_status.fp16_supported,
            )
            self._apply_config_to_ui()
            self._update_hardware_pill()
            self._update_controls_state()
            self.lbl_status.setText("Ready — Select or drop a video to begin.")
        except Exception as exc:
            LOGGER.exception("Failed initializing AI engine")
            self.hardware_pill.setObjectName("StatusPillCpu")
            self.hardware_pill.setText("Engine Initialization Error")
            self.hardware_pill.style().unpolish(self.hardware_pill)
            self.hardware_pill.style().polish(self.hardware_pill)
            self.lbl_status.setText(f"Engine error: {exc}")
            QMessageBox.critical(self, "AI Engine Error", str(exc))

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top Header Bar
        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(58)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 8, 16, 8)
        header_layout.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        app_title = QLabel("RVM Studio")
        app_title.setObjectName("AppTitle")
        app_sub = QLabel("Robust Video Matting • Offline Local GPU Video Background Remover")
        app_sub.setObjectName("AppSubtitle")
        title_col.addWidget(app_title)
        title_col.addWidget(app_sub)

        self.hardware_pill = QLabel("Detecting compute device...")
        self.btn_select_video = QPushButton("Select Video")
        self.btn_select_video.setObjectName("PrimaryButton")
        self.btn_select_video.clicked.connect(self.on_select_videos)

        self.btn_open_output = QPushButton("Open Output Folder")
        self.btn_open_output.clicked.connect(self.on_open_output_folder)

        header_layout.addLayout(title_col)
        header_layout.addSpacing(12)
        header_layout.addWidget(self.hardware_pill)
        header_layout.addStretch()
        header_layout.addWidget(self.btn_select_video)
        header_layout.addWidget(self.btn_open_output)
        root.addWidget(header)

        # Main Workspace Split (Left Preview/Queue/Progress + Right Settings Sidebar)
        workspace = QWidget()
        ws_layout = QHBoxLayout(workspace)
        ws_layout.setContentsMargins(14, 14, 14, 14)
        ws_layout.setSpacing(14)

        # Left Stage
        left_col = QVBoxLayout()
        left_col.setSpacing(12)

        self.preview_canvas = VideoPreviewCanvas()
        self.preview_canvas.select_clicked.connect(self.on_select_videos)
        self.preview_canvas.files_dropped.connect(self.on_files_added)
        left_col.addWidget(self.preview_canvas, 1)

        # Video Transport & AI Preview Controls
        transport_card = QFrame()
        transport_card.setObjectName("CardPanel")
        transport_layout = QHBoxLayout(transport_card)
        transport_layout.setContentsMargins(12, 8, 12, 8)
        transport_layout.setSpacing(10)

        self.btn_play_pause = QPushButton("Play")
        self.btn_play_pause.setFixedWidth(72)
        self.btn_play_pause.clicked.connect(self.on_toggle_play)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.sliderMoved.connect(self.on_seek_slider)
        self.seek_slider.valueChanged.connect(self.on_seek_changed)

        self.video_info_label = QLabel("No video loaded")
        self.video_info_label.setObjectName("MutedLabel")

        self.btn_ai_preview = QPushButton("Preview AI Frame")
        self.btn_ai_preview.clicked.connect(self.on_preview_ai_frame)

        self.btn_toggle_compare = QPushButton("Show Original")
        self.btn_toggle_compare.setCheckable(True)
        self.btn_toggle_compare.toggled.connect(self.on_toggle_original_compare)

        transport_layout.addWidget(self.btn_play_pause)
        transport_layout.addWidget(self.seek_slider, 1)
        transport_layout.addWidget(self.video_info_label)
        transport_layout.addWidget(self.btn_ai_preview)
        transport_layout.addWidget(self.btn_toggle_compare)
        left_col.addWidget(transport_card)

        # Batch Queue
        self.queue_widget = BatchQueueWidget()
        self.queue_widget.add_requested.connect(self.on_select_videos)
        self.queue_widget.selection_changed.connect(self.on_queue_selection_changed)
        self.queue_widget.queue_changed.connect(self._update_controls_state)
        left_col.addWidget(self.queue_widget)

        # Processing Progress & Output Card
        progress_card = QFrame()
        progress_card.setObjectName("CardPanel")
        prog_layout = QVBoxLayout(progress_card)
        prog_layout.setContentsMargins(14, 12, 14, 12)
        prog_layout.setSpacing(10)

        out_row = QHBoxLayout()
        out_lbl = QLabel("Output Folder:")
        out_lbl.setObjectName("MutedLabel")
        self.edit_output_dir = QLineEdit()
        self.edit_output_dir.setReadOnly(True)
        self.btn_browse_output = QPushButton("Browse...")
        self.btn_browse_output.clicked.connect(self.on_choose_output_folder)
        self.btn_open_output_2 = QPushButton("Open")
        self.btn_open_output_2.clicked.connect(self.on_open_output_folder)

        out_row.addWidget(out_lbl)
        out_row.addWidget(self.edit_output_dir, 1)
        out_row.addWidget(self.btn_browse_output)
        out_row.addWidget(self.btn_open_output_2)
        prog_layout.addLayout(out_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        self.btn_start = QPushButton("Start Processing")
        self.btn_start.setObjectName("PrimaryButton")
        self.btn_start.setMinimumHeight(36)
        self.btn_start.clicked.connect(self.on_start_processing)

        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setObjectName("DangerButton")
        self.btn_stop.setMinimumHeight(36)
        self.btn_stop.setFixedWidth(96)
        self.btn_stop.clicked.connect(self.on_stop_processing)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setMinimumHeight(14)

        action_row.addWidget(self.btn_start)
        action_row.addWidget(self.btn_stop)
        action_row.addWidget(self.progress_bar, 1)
        prog_layout.addLayout(action_row)

        metrics_row = QHBoxLayout()
        self.lbl_status = QLabel("Ready — Select or drop a video to begin.")
        self.lbl_status.setObjectName("MutedLabel")
        self.lbl_percent = QLabel("0.0%")
        self.lbl_percent.setObjectName("MetricValue")
        self.lbl_fps = QLabel("0.0 FPS")
        self.lbl_fps.setObjectName("MetricValue")
        self.lbl_eta = QLabel("ETA --:--")
        self.lbl_eta.setObjectName("MetricValue")
        self.lbl_compute_mode = QLabel("Idle")
        self.lbl_compute_mode.setObjectName("MutedLabel")

        metrics_row.addWidget(self.lbl_status, 1)
        metrics_row.addWidget(QLabel("Progress:"))
        metrics_row.addWidget(self.lbl_percent)
        metrics_row.addSpacing(14)
        metrics_row.addWidget(QLabel("Speed:"))
        metrics_row.addWidget(self.lbl_fps)
        metrics_row.addSpacing(14)
        metrics_row.addWidget(QLabel("Remaining:"))
        metrics_row.addWidget(self.lbl_eta)
        metrics_row.addSpacing(14)
        metrics_row.addWidget(self.lbl_compute_mode)
        prog_layout.addLayout(metrics_row)

        left_col.addWidget(progress_card)
        ws_layout.addLayout(left_col, 1)

        # Right Settings Sidebar
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFixedWidth(372)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        sidebar_inner = QWidget()
        sidebar_layout = QVBoxLayout(sidebar_inner)
        sidebar_layout.setContentsMargins(0, 0, 6, 0)
        sidebar_layout.setSpacing(10)

        sidebar_layout.addWidget(self._build_background_group())
        sidebar_layout.addWidget(self._build_quality_group())
        sidebar_layout.addWidget(self._build_resolution_group())
        sidebar_layout.addWidget(self._build_performance_group())

        btn_reset = QPushButton("Reset Recommended Defaults")
        btn_reset.clicked.connect(self.on_reset_defaults)
        sidebar_layout.addWidget(btn_reset)
        sidebar_layout.addStretch()

        sidebar_scroll.setWidget(sidebar_inner)
        ws_layout.addWidget(sidebar_scroll)
        root.addWidget(workspace, 1)

    def _make_card(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("SidebarCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)
        lbl = QLabel(title)
        lbl.setObjectName("GroupTitle")
        layout.addWidget(lbl)
        return card, layout

    def _build_background_group(self) -> QFrame:
        card, layout = self._make_card("Background & Export")

        self.combo_bg_mode = QComboBox()
        for mode in BackgroundMode.ALL_MODES:
            self.combo_bg_mode.addItem(BackgroundMode.LABELS[mode], mode)
        self.combo_bg_mode.currentIndexChanged.connect(self._on_bg_mode_changed)
        layout.addWidget(self.combo_bg_mode)

        self.lbl_alpha_hint = QLabel(
            "Exports true alpha transparency (verified via FFprobe). Never strips alpha silently."
        )
        self.lbl_alpha_hint.setWordWrap(True)
        self.lbl_alpha_hint.setObjectName("MutedLabel")
        layout.addWidget(self.lbl_alpha_hint)

        # Solid color controls
        self.solid_color_panel = QWidget()
        sc_layout = QVBoxLayout(self.solid_color_panel)
        sc_layout.setContentsMargins(0, 2, 0, 2)
        sc_layout.setSpacing(6)
        sc_row = QHBoxLayout()
        self.color_swatch = QFrame()
        self.color_swatch.setFixedSize(28, 24)
        self.color_swatch.setStyleSheet("border: 1px solid #475569; border-radius: 4px;")
        self.btn_pick_color = QPushButton("Pick Color...")
        self.btn_pick_color.clicked.connect(self.on_pick_solid_color)
        sc_row.addWidget(self.color_swatch)
        sc_row.addWidget(self.btn_pick_color, 1)
        sc_layout.addLayout(sc_row)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(4)
        for label, rgb in (
            ("Green", (0, 177, 64)),
            ("Blue", (0, 71, 187)),
            ("White", (255, 255, 255)),
            ("Black", (0, 0, 0)),
        ):
            b = QPushButton(label)
            b.setObjectName("SecondaryButton")
            b.clicked.connect(lambda _=False, c=rgb: self._set_solid_color(c))
            preset_row.addWidget(b)
        sc_layout.addLayout(preset_row)
        layout.addWidget(self.solid_color_panel)

        # Custom image controls
        self.bg_image_panel = QWidget()
        img_layout = QHBoxLayout(self.bg_image_panel)
        img_layout.setContentsMargins(0, 2, 0, 2)
        self.edit_bg_image = QLineEdit()
        self.edit_bg_image.setPlaceholderText("Select background image...")
        self.edit_bg_image.setReadOnly(True)
        btn_img = QPushButton("Browse")
        btn_img.clicked.connect(self.on_browse_bg_image)
        img_layout.addWidget(self.edit_bg_image, 1)
        img_layout.addWidget(btn_img)
        layout.addWidget(self.bg_image_panel)

        # Custom video controls
        self.bg_video_panel = QWidget()
        vid_layout = QVBoxLayout(self.bg_video_panel)
        vid_layout.setContentsMargins(0, 2, 0, 2)
        vid_layout.setSpacing(4)
        vid_row = QHBoxLayout()
        self.edit_bg_video = QLineEdit()
        self.edit_bg_video.setPlaceholderText("Select background video...")
        self.edit_bg_video.setReadOnly(True)
        btn_vid = QPushButton("Browse")
        btn_vid.clicked.connect(self.on_browse_bg_video)
        vid_row.addWidget(self.edit_bg_video, 1)
        vid_row.addWidget(btn_vid)
        vid_note = QLabel("Shorter background videos loop automatically.")
        vid_note.setObjectName("MutedLabel")
        vid_layout.addLayout(vid_row)
        vid_layout.addWidget(vid_note)
        layout.addWidget(self.bg_video_panel)

        # Fit mode for image/video replacement
        self.bg_fit_panel = QWidget()
        fit_form = QFormLayout(self.bg_fit_panel)
        fit_form.setContentsMargins(0, 0, 0, 0)
        self.combo_bg_fit = QComboBox()
        self.combo_bg_fit.addItem("Cover (Fill Frame)", "cover")
        self.combo_bg_fit.addItem("Contain (Fit Inside)", "contain")
        self.combo_bg_fit.currentIndexChanged.connect(self._sync_config_from_ui)
        fit_form.addRow("Background Fit:", self.combo_bg_fit)
        layout.addWidget(self.bg_fit_panel)

        # Blur controls
        self.blur_panel = QWidget()
        blur_layout = QVBoxLayout(self.blur_panel)
        blur_layout.setContentsMargins(0, 2, 0, 2)
        blur_hdr = QHBoxLayout()
        blur_hdr.addWidget(QLabel("Blur Strength:"))
        self.lbl_blur_val = QLabel("35")
        self.lbl_blur_val.setObjectName("MutedLabel")
        blur_hdr.addStretch()
        blur_hdr.addWidget(self.lbl_blur_val)
        self.slider_blur = QSlider(Qt.Orientation.Horizontal)
        self.slider_blur.setRange(5, 95)
        self.slider_blur.setSingleStep(2)
        self.slider_blur.valueChanged.connect(self._on_blur_changed)
        blur_layout.addLayout(blur_hdr)
        blur_layout.addWidget(self.slider_blur)
        layout.addWidget(self.blur_panel)

        self.chk_preserve_audio = QCheckBox("Preserve Original Audio")
        self.chk_preserve_audio.toggled.connect(self._sync_config_from_ui)
        layout.addWidget(self.chk_preserve_audio)

        self.lbl_audio_note = QLabel("Audio is preserved for video exports (WebM/MOV/MP4).")
        self.lbl_audio_note.setWordWrap(True)
        self.lbl_audio_note.setObjectName("MutedLabel")
        layout.addWidget(self.lbl_audio_note)
        return card

    def _build_quality_group(self) -> QFrame:
        card, layout = self._make_card("AI Model & Matting")
        form = QFormLayout()
        form.setSpacing(8)

        self.combo_model = QComboBox()
        self.combo_model.addItem("MobileNetV3 (Official RVM)", "mobilenetv3")
        form.addRow("AI Model:", self.combo_model)

        self.combo_downsample_mode = QComboBox()
        self.combo_downsample_mode.addItem("Auto (Recommended)", "auto")
        self.combo_downsample_mode.addItem("Manual Ratio", "manual")
        self.combo_downsample_mode.currentIndexChanged.connect(self._on_downsample_mode_changed)
        form.addRow("Downsample:", self.combo_downsample_mode)
        layout.addLayout(form)

        self.manual_ds_panel = QWidget()
        ds_layout = QVBoxLayout(self.manual_ds_panel)
        ds_layout.setContentsMargins(0, 0, 0, 0)
        ds_hdr = QHBoxLayout()
        ds_hdr.addWidget(QLabel("Downsample Ratio:"))
        self.lbl_ds_val = QLabel("0.375")
        self.lbl_ds_val.setObjectName("MutedLabel")
        ds_hdr.addStretch()
        ds_hdr.addWidget(self.lbl_ds_val)
        self.slider_downsample = QSlider(Qt.Orientation.Horizontal)
        self.slider_downsample.setRange(10, 100)  # 0.10 to 1.00
        self.slider_downsample.valueChanged.connect(self._on_downsample_slider_changed)
        ds_tip = QLabel("0.25–0.375 keeps 1080p/720p fast and light on 4GB VRAM.")
        ds_tip.setWordWrap(True)
        ds_tip.setObjectName("MutedLabel")
        ds_layout.addLayout(ds_hdr)
        ds_layout.addWidget(self.slider_downsample)
        ds_layout.addWidget(ds_tip)
        layout.addWidget(self.manual_ds_panel)
        return card

    def _build_resolution_group(self) -> QFrame:
        card, layout = self._make_card("Resolution & Frame Rate")
        self._res_form = QFormLayout()
        form = self._res_form
        form.setSpacing(8)

        self.combo_proc_res = QComboBox()
        for key in ("original", "1080p", "720p", "540p", "480p", "custom"):
            self.combo_proc_res.addItem(PRESET_LABELS[key], key)
        self.combo_proc_res.currentIndexChanged.connect(self._on_res_preset_changed)
        form.addRow("Process Res:", self.combo_proc_res)

        self.proc_custom_row = QWidget()
        pc_l = QHBoxLayout(self.proc_custom_row)
        pc_l.setContentsMargins(0, 0, 0, 0)
        self.spin_proc_w = QSpinBox()
        self.spin_proc_w.setRange(64, 4096)
        self.spin_proc_w.setSingleStep(2)
        self.spin_proc_h = QSpinBox()
        self.spin_proc_h.setRange(64, 4096)
        self.spin_proc_h.setSingleStep(2)
        self.spin_proc_w.valueChanged.connect(self._sync_config_from_ui)
        self.spin_proc_h.valueChanged.connect(self._sync_config_from_ui)
        pc_l.addWidget(self.spin_proc_w)
        pc_l.addWidget(QLabel("×"))
        pc_l.addWidget(self.spin_proc_h)
        form.addRow("Custom Proc:", self.proc_custom_row)

        self.combo_out_res = QComboBox()
        for key in ("match_processing", "original", "1080p", "720p", "480p", "custom"):
            self.combo_out_res.addItem(PRESET_LABELS[key], key)
        self.combo_out_res.currentIndexChanged.connect(self._on_res_preset_changed)
        form.addRow("Output Res:", self.combo_out_res)

        self.out_custom_row = QWidget()
        oc_l = QHBoxLayout(self.out_custom_row)
        oc_l.setContentsMargins(0, 0, 0, 0)
        self.spin_out_w = QSpinBox()
        self.spin_out_w.setRange(64, 4096)
        self.spin_out_w.setSingleStep(2)
        self.spin_out_h = QSpinBox()
        self.spin_out_h.setRange(64, 4096)
        self.spin_out_h.setSingleStep(2)
        self.spin_out_w.valueChanged.connect(self._sync_config_from_ui)
        self.spin_out_h.valueChanged.connect(self._sync_config_from_ui)
        oc_l.addWidget(self.spin_out_w)
        oc_l.addWidget(QLabel("×"))
        oc_l.addWidget(self.spin_out_h)
        form.addRow("Custom Out:", self.out_custom_row)

        self.combo_fps_mode = QComboBox()
        self.combo_fps_mode.addItem("Original FPS", "original")
        self.combo_fps_mode.addItem("Custom FPS", "custom")
        self.combo_fps_mode.currentIndexChanged.connect(self._on_fps_mode_changed)
        form.addRow("Video FPS:", self.combo_fps_mode)

        self.spin_target_fps = QDoubleSpinBox()
        self.spin_target_fps.setRange(1.0, 120.0)
        self.spin_target_fps.setDecimals(2)
        self.spin_target_fps.setSingleStep(1.0)
        self.spin_target_fps.valueChanged.connect(self._sync_config_from_ui)
        form.addRow("Target FPS:", self.spin_target_fps)

        self.spin_bitrate = QDoubleSpinBox()
        self.spin_bitrate.setRange(1.0, 50.0)
        self.spin_bitrate.setDecimals(1)
        self.spin_bitrate.setSuffix(" Mbps")
        self.spin_bitrate.valueChanged.connect(self._sync_config_from_ui)
        form.addRow("Video Bitrate:", self.spin_bitrate)

        layout.addLayout(form)

        self.chk_maintain_aspect = QCheckBox("Maintain Original Aspect Ratio")
        self.chk_maintain_aspect.toggled.connect(self._sync_config_from_ui)
        layout.addWidget(self.chk_maintain_aspect)
        return card

    def _build_performance_group(self) -> QFrame:
        card, layout = self._make_card("GPU & Performance (4GB VRAM)")

        self.chk_use_gpu = QCheckBox("Enable GPU Acceleration (CUDA)")
        self.chk_use_gpu.toggled.connect(self._on_gpu_toggled)
        layout.addWidget(self.chk_use_gpu)

        self.chk_use_fp16 = QCheckBox("Enable FP16 Half Precision")
        self.chk_use_fp16.toggled.connect(self._sync_config_from_ui)
        layout.addWidget(self.chk_use_fp16)

        perf_note = QLabel(
            "Frame-by-frame recurrent inference preserves temporal memory while keeping RTX 3050 VRAM low."
        )
        perf_note.setWordWrap(True)
        perf_note.setObjectName("MutedLabel")
        layout.addWidget(perf_note)
        return card

    def _set_combo_by_data(self, combo: QComboBox, value: str) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _apply_config_to_ui(self) -> None:
        widgets = (
            self.combo_bg_mode,
            self.combo_bg_fit,
            self.slider_blur,
            self.chk_preserve_audio,
            self.combo_downsample_mode,
            self.slider_downsample,
            self.combo_proc_res,
            self.spin_proc_w,
            self.spin_proc_h,
            self.combo_out_res,
            self.spin_out_w,
            self.spin_out_h,
            self.chk_maintain_aspect,
            self.combo_fps_mode,
            self.spin_target_fps,
            self.spin_bitrate,
            self.chk_use_gpu,
            self.chk_use_fp16,
        )
        for w in widgets:
            w.blockSignals(True)

        self._set_combo_by_data(self.combo_bg_mode, self.cfg.background_mode)
        self._set_combo_by_data(self.combo_bg_fit, self.cfg.bg_fit_mode)
        self.edit_bg_image.setText(self.cfg.bg_image_path)
        self.edit_bg_video.setText(self.cfg.bg_video_path)
        self.slider_blur.setValue(int(self.cfg.blur_strength))
        self.lbl_blur_val.setText(str(int(self.cfg.blur_strength)))
        self.chk_preserve_audio.setChecked(self.cfg.preserve_audio)

        self._set_combo_by_data(self.combo_downsample_mode, self.cfg.downsample_mode)
        self.slider_downsample.setValue(int(round(self.cfg.downsample_ratio * 100)))
        self.lbl_ds_val.setText(f"{self.cfg.downsample_ratio:.2f}")

        self._set_combo_by_data(self.combo_proc_res, self.cfg.processing_res_preset)
        self.spin_proc_w.setValue(self.cfg.processing_width)
        self.spin_proc_h.setValue(self.cfg.processing_height)
        self._set_combo_by_data(self.combo_out_res, self.cfg.output_res_preset)
        self.spin_out_w.setValue(self.cfg.output_width)
        self.spin_out_h.setValue(self.cfg.output_height)
        self.chk_maintain_aspect.setChecked(self.cfg.maintain_aspect_ratio)

        self._set_combo_by_data(self.combo_fps_mode, self.cfg.fps_mode)
        self.spin_target_fps.setValue(self.cfg.target_fps)
        self.spin_bitrate.setValue(self.cfg.video_bitrate_mbps)

        cuda_ok = bool(self.device_status and self.device_status.cuda_available)
        fp16_ok = bool(self.device_status and self.device_status.fp16_supported)
        self.chk_use_gpu.setEnabled(cuda_ok)
        self.chk_use_gpu.setChecked(self.cfg.use_gpu and cuda_ok)
        self.chk_use_fp16.setChecked(self.cfg.use_fp16 and fp16_ok)

        self.edit_output_dir.setText(self.cfg.output_dir)

        for w in widgets:
            w.blockSignals(False)

        self._update_color_swatch()
        self._refresh_dynamic_panels()
        self._update_hardware_pill()

    def _refresh_dynamic_panels(self) -> None:
        mode = self.combo_bg_mode.currentData()
        self.lbl_alpha_hint.setVisible(mode in BackgroundMode.TRANSPARENT_MODES)
        self.solid_color_panel.setVisible(mode == BackgroundMode.SOLID_COLOR)
        self.bg_image_panel.setVisible(mode == BackgroundMode.CUSTOM_IMAGE)
        self.bg_video_panel.setVisible(mode == BackgroundMode.CUSTOM_VIDEO)
        self.bg_fit_panel.setVisible(mode in (BackgroundMode.CUSTOM_IMAGE, BackgroundMode.CUSTOM_VIDEO))
        self.blur_panel.setVisible(mode == BackgroundMode.BLUR)

        if mode == BackgroundMode.PNG_SEQUENCE:
            self.lbl_audio_note.setText("Audio does not apply to PNG image sequences.")
        else:
            self.lbl_audio_note.setText("Preserves source audio stream automatically when present.")

        self.manual_ds_panel.setVisible(self.combo_downsample_mode.currentData() == "manual")
        self._res_form.setRowVisible(self.proc_custom_row, self.combo_proc_res.currentData() == "custom")
        self._res_form.setRowVisible(self.out_custom_row, self.combo_out_res.currentData() == "custom")
        self._res_form.setRowVisible(self.spin_target_fps, self.combo_fps_mode.currentData() == "custom")

        cuda_ok = bool(self.device_status and self.device_status.cuda_available)
        fp16_ok = bool(self.device_status and self.device_status.fp16_supported)
        gpu_on = self.chk_use_gpu.isChecked() and cuda_ok
        self.chk_use_fp16.setEnabled(gpu_on and fp16_ok)
        if not gpu_on:
            self.chk_use_fp16.setToolTip("FP16 requires CUDA GPU acceleration.")
        else:
            self.chk_use_fp16.setToolTip("Uses RTX Tensor Cores for faster inference and lower VRAM usage.")

    def _sync_config_from_ui(self) -> None:
        self.cfg.background_mode = str(self.combo_bg_mode.currentData())
        self.cfg.bg_fit_mode = str(self.combo_bg_fit.currentData())
        self.cfg.blur_strength = int(self.slider_blur.value())
        self.cfg.preserve_audio = self.chk_preserve_audio.isChecked()
        self.cfg.downsample_mode = str(self.combo_downsample_mode.currentData())
        self.cfg.downsample_ratio = round(self.slider_downsample.value() / 100.0, 2)
        self.cfg.processing_res_preset = str(self.combo_proc_res.currentData())
        self.cfg.processing_width = int(self.spin_proc_w.value())
        self.cfg.processing_height = int(self.spin_proc_h.value())
        self.cfg.output_res_preset = str(self.combo_out_res.currentData())
        self.cfg.output_width = int(self.spin_out_w.value())
        self.cfg.output_height = int(self.spin_out_h.value())
        self.cfg.maintain_aspect_ratio = self.chk_maintain_aspect.isChecked()
        self.cfg.fps_mode = str(self.combo_fps_mode.currentData())
        self.cfg.target_fps = float(self.spin_target_fps.value())
        self.cfg.video_bitrate_mbps = float(self.spin_bitrate.value())
        self.cfg.use_gpu = self.chk_use_gpu.isChecked()
        self.cfg.use_fp16 = self.chk_use_fp16.isChecked()
        save_settings(self.cfg)
        self._update_hardware_pill()

    def _update_hardware_pill(self) -> None:
        if self.device_status is None:
            self.hardware_pill.setObjectName("StatusPillCpu")
            self.hardware_pill.setText("Initializing CUDA GPU...")
            self.lbl_compute_mode.setText("Loading...")
        elif self.cfg.use_gpu and self.device_status.cuda_available:
            prec = "FP16" if (self.cfg.use_fp16 and self.device_status.fp16_supported) else "FP32"
            vram_gb = self.device_status.vram_total_mb / 1024.0
            self.hardware_pill.setObjectName("StatusPillGpu")
            self.hardware_pill.setText(
                f"GPU Active: {self.device_status.device_name} ({vram_gb:.1f} GB • {prec})"
            )
            self.lbl_compute_mode.setText(f"GPU ({prec})")
        else:
            self.hardware_pill.setObjectName("StatusPillCpu")
            self.hardware_pill.setText("CPU Mode (FP32)")
            self.lbl_compute_mode.setText("CPU (FP32)")
        self.hardware_pill.style().unpolish(self.hardware_pill)
        self.hardware_pill.style().polish(self.hardware_pill)

    def _update_color_swatch(self) -> None:
        r, g, b = self.cfg.solid_color
        self.color_swatch.setStyleSheet(
            f"background-color: rgb({r}, {g}, {b}); border: 1px solid #475569; border-radius: 4px;"
        )

    def _set_solid_color(self, rgb: tuple[int, int, int]) -> None:
        self.cfg.solid_color = rgb
        self._update_color_swatch()
        save_settings(self.cfg)

    def _on_bg_mode_changed(self) -> None:
        self._refresh_dynamic_panels()
        self._sync_config_from_ui()

    def _on_blur_changed(self, value: int) -> None:
        self.lbl_blur_val.setText(str(value))
        self._sync_config_from_ui()

    def _on_downsample_mode_changed(self) -> None:
        self._refresh_dynamic_panels()
        self._sync_config_from_ui()

    def _on_downsample_slider_changed(self, value: int) -> None:
        self.lbl_ds_val.setText(f"{value / 100.0:.2f}")
        self._sync_config_from_ui()

    def _on_res_preset_changed(self) -> None:
        self._refresh_dynamic_panels()
        self._sync_config_from_ui()

    def _on_fps_mode_changed(self) -> None:
        self._refresh_dynamic_panels()
        self._sync_config_from_ui()

    def _on_gpu_toggled(self) -> None:
        self._refresh_dynamic_panels()
        self._sync_config_from_ui()

    def on_pick_solid_color(self) -> None:
        r, g, b = self.cfg.solid_color
        chosen = QColorDialog.getColor(QColor(r, g, b), self, "Select Solid Background Color")
        if chosen.isValid():
            self._set_solid_color((chosen.red(), chosen.green(), chosen.blue()))

    def on_browse_bg_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Background Image",
            str(INPUT_DIR),
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if path:
            self.cfg.bg_image_path = path
            self.edit_bg_image.setText(path)
            save_settings(self.cfg)

    def on_browse_bg_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Background Video",
            str(INPUT_DIR),
            "Videos (*.mp4 *.mov *.mkv *.avi *.webm *.m4v)",
        )
        if path:
            self.cfg.bg_video_path = path
            self.edit_bg_video.setText(path)
            save_settings(self.cfg)

    def on_select_videos(self) -> None:
        start_dir = str(INPUT_DIR if INPUT_DIR.exists() else Path.home())
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Video Files",
            start_dir,
            "Video Files (*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.wmv *.flv *.mpg *.mpeg)",
        )
        if files:
            self.on_files_added(files)

    def on_files_added(self, paths: List[str]) -> None:
        meta_labels: Dict[str, str] = {}
        try:
            _, ffprobe_path = resolve_ffmpeg_binaries()
        except Exception as exc:
            QMessageBox.critical(self, "FFmpeg Configuration Error", str(exc))
            return

        for p in paths:
            try:
                info = probe_video(ffprobe_path, p)
                self._video_meta_cache[str(Path(p))] = info
                audio_tag = f"Audio: {info.audio_codec}" if info.has_audio else "No Audio"
                meta_labels[str(Path(p))] = (
                    f"{info.width}×{info.height} • {info.fps:.2f} fps • {_format_seconds(info.duration_sec)} • {audio_tag}"
                )
            except Exception as exc:
                QMessageBox.warning(self, "Invalid Video", f"Could not read '{Path(p).name}':\n{exc}")

        valid_paths = [p for p in paths if str(Path(p)) in meta_labels]
        if valid_paths:
            self.queue_widget.add_videos(valid_paths, meta_labels)
            self.lbl_status.setText(f"Loaded {len(valid_paths)} video(s) into queue.")

    def on_queue_selection_changed(self, path: str) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._load_video_preview(path)

    def _close_preview_capture(self) -> None:
        self._is_playing = False
        self._play_timer.stop()
        self.btn_play_pause.setText("Play")
        if self._preview_cap is not None:
            self._preview_cap.release()
            self._preview_cap = None

    def _load_video_preview(self, path: str) -> None:
        self._close_preview_capture()
        self._active_preview_path = path
        self._last_ai_preview_rgb = None
        self._showing_ai_preview = False
        self.btn_toggle_compare.setChecked(False)

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            self.preview_canvas.clear_preview()
            self.video_info_label.setText("Preview unavailable")
            return

        self._preview_cap = cap
        info = self._video_meta_cache.get(str(Path(path)))
        cap_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._total_preview_frames = max(1, info.frame_count if info and info.frame_count > 0 else cap_frames)
        self._preview_fps = info.fps if info and info.fps > 0 else (cap.get(cv2.CAP_PROP_FPS) or 30.0)

        self.seek_slider.blockSignals(True)
        self.seek_slider.setRange(0, max(0, self._total_preview_frames - 1))
        self.seek_slider.setValue(0)
        self.seek_slider.blockSignals(False)

        self._read_and_show_frame(0)
        self._update_controls_state()

    def _read_and_show_frame(self, frame_idx: int) -> None:
        if self._preview_cap is None:
            return
        current_pos = int(self._preview_cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
        if abs(current_pos - frame_idx) > 1 or frame_idx == 0:
            self._preview_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = self._preview_cap.read()
        if not ok or bgr is None:
            self._is_playing = False
            self._play_timer.stop()
            self.btn_play_pause.setText("Play")
            return
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._current_frame_rgb = rgb
        self._last_ai_preview_rgb = None
        if not self.btn_toggle_compare.isChecked():
            self._showing_ai_preview = False
        self.preview_canvas.set_frame_rgb(rgb)

        cur_t = frame_idx / max(self._preview_fps, 1.0)
        tot_t = self._total_preview_frames / max(self._preview_fps, 1.0)
        info = self._video_meta_cache.get(str(Path(self._active_preview_path or "")))
        dims = f"{info.width}×{info.height}" if info else f"{rgb.shape[1]}×{rgb.shape[0]}"
        self.video_info_label.setText(
            f"{_format_seconds(cur_t)} / {_format_seconds(tot_t)}  •  {dims}  •  {self._preview_fps:.1f} fps"
        )

    def on_toggle_play(self) -> None:
        if self._preview_cap is None:
            return
        if self._is_playing:
            self._is_playing = False
            self._play_timer.stop()
            self.btn_play_pause.setText("Play")
        else:
            self._is_playing = True
            self.btn_play_pause.setText("Pause")
            interval_ms = max(25, int(round(1000.0 / min(self._preview_fps, 30.0))))
            self._play_timer.start(interval_ms)

    def _advance_playback_frame(self) -> None:
        nxt = self.seek_slider.value() + 1
        if nxt >= self._total_preview_frames:
            nxt = 0
        self.seek_slider.blockSignals(True)
        self.seek_slider.setValue(nxt)
        self.seek_slider.blockSignals(False)
        self._read_and_show_frame(nxt)

    def on_seek_slider(self, value: int) -> None:
        self._read_and_show_frame(value)

    def on_seek_changed(self, value: int) -> None:
        if not self._is_playing:
            self._read_and_show_frame(value)

    def on_preview_ai_frame(self) -> None:
        if self._current_frame_rgb is None or self.engine is None:
            return
        if self._preview_worker is not None and self._preview_worker.isRunning():
            return
        self._is_playing = False
        self._play_timer.stop()
        self.btn_play_pause.setText("Play")
        self.btn_ai_preview.setEnabled(False)
        self.btn_ai_preview.setText("Rendering...")
        self.lbl_status.setText("Generating AI matte preview for current frame...")

        self._sync_config_from_ui()
        self._preview_worker = SingleFramePreviewWorker(self.engine, self._current_frame_rgb, self.cfg, self)
        self._preview_worker.preview_ready.connect(self._on_single_preview_ready)
        self._preview_worker.preview_failed.connect(self._on_single_preview_failed)
        self._preview_worker.start()

    def _on_single_preview_ready(self, preview_rgb: np.ndarray) -> None:
        self._last_ai_preview_rgb = preview_rgb
        self._showing_ai_preview = True
        self.btn_toggle_compare.setChecked(False)
        self.preview_canvas.set_frame_rgb(preview_rgb)
        self.btn_ai_preview.setText("Preview AI Frame")
        self.btn_ai_preview.setEnabled(True)
        self.lbl_status.setText("AI matte preview ready (checkerboard indicates transparency).")

    def _on_single_preview_failed(self, err: str) -> None:
        self.btn_ai_preview.setText("Preview AI Frame")
        self.btn_ai_preview.setEnabled(True)
        self.lbl_status.setText("AI preview failed.")
        QMessageBox.warning(self, "Preview Error", err)

    def on_toggle_original_compare(self, show_original: bool) -> None:
        if show_original and self._current_frame_rgb is not None:
            self.preview_canvas.set_frame_rgb(self._current_frame_rgb)
        elif not show_original and self._last_ai_preview_rgb is not None:
            self.preview_canvas.set_frame_rgb(self._last_ai_preview_rgb)

    def on_choose_output_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder", self.cfg.output_dir)
        if folder:
            self.cfg.output_dir = folder
            self.edit_output_dir.setText(folder)
            save_settings(self.cfg)

    def on_open_output_folder(self) -> None:
        target = Path(self.cfg.output_dir or OUTPUT_DIR)
        target.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target))

    def on_reset_defaults(self) -> None:
        current_out = self.cfg.output_dir
        self.cfg = ProcessingConfig(output_dir=current_out)
        save_settings(self.cfg)
        self._apply_config_to_ui()
        self.lbl_status.setText("Restored recommended RTX 3050 settings.")

    def on_start_processing(self) -> None:
        if self.engine is None:
            QMessageBox.information(self, "Initializing", "AI engine is still loading. Please wait a moment.")
            return
        paths = self.queue_widget.all_paths()
        if not paths:
            QMessageBox.information(self, "No Videos Selected", "Please select or drop at least one video.")
            return

        self._sync_config_from_ui()
        if self.cfg.background_mode == BackgroundMode.CUSTOM_IMAGE and not os.path.isfile(self.cfg.bg_image_path):
            QMessageBox.warning(self, "Missing Image", "Please select a custom background image.")
            return
        if self.cfg.background_mode == BackgroundMode.CUSTOM_VIDEO and not os.path.isfile(self.cfg.bg_video_path):
            QMessageBox.warning(self, "Missing Video", "Please select a custom background video.")
            return

        self._close_preview_capture()
        self.progress_bar.setValue(0)
        self.lbl_percent.setText("0.0%")
        self.lbl_fps.setText("0.0 FPS")
        self.lbl_eta.setText("ETA --:--")

        for p in paths:
            self.queue_widget.set_status(p, "Queued")

        self._worker = VideoProcessingWorker(self.engine, paths, self.cfg, self)
        self._worker.job_started.connect(self._on_job_started)
        self._worker.progress_updated.connect(self._on_progress_updated)
        self._worker.preview_ready.connect(self.preview_canvas.set_frame_rgb)
        self._worker.job_finished.connect(self._on_job_finished)
        self._worker.job_failed.connect(self._on_job_failed)
        self._worker.batch_finished.connect(self._on_batch_finished)
        self._worker.start()
        self._update_controls_state()

    def on_stop_processing(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.btn_stop.setEnabled(False)
            self.lbl_status.setText("Stopping cleanly after current frame...")
            self._worker.request_stop()

    def _on_job_started(self, idx: int, total: int, input_path: str) -> None:
        name = Path(input_path).name
        self.queue_widget.set_status(input_path, f"Processing ({idx + 1}/{total})")
        self.lbl_status.setText(f"[{idx + 1}/{total}] Loading RVM & processing {name}...")

    def _on_progress_updated(self, upd: ProgressUpdate) -> None:
        self.progress_bar.setValue(int(round(upd.percent * 10.0)))
        self.lbl_percent.setText(f"{upd.percent:.1f}%")
        self.lbl_fps.setText(f"{upd.fps:.1f} FPS")
        self.lbl_eta.setText(f"ETA {_format_seconds(upd.eta_seconds)}")
        self.lbl_compute_mode.setText(upd.device_label)
        self.lbl_status.setText(upd.status_text)

    def _on_job_finished(self, _idx: int, res) -> None:
        if res.stopped_early:
            self.queue_widget.set_status(res.input_path, f"Stopped ({res.frames_processed} frames)")
        else:
            alpha_note = " • Alpha Verified" if res.alpha_verified else ""
            audio_note = " • Audio Kept" if res.audio_preserved else ""
            self.queue_widget.set_status(
                res.input_path,
                f"Done ({res.average_fps:.1f} FPS{alpha_note}{audio_note})",
            )

    def _on_job_failed(self, _idx: int, input_path: str, err: str) -> None:
        self.queue_widget.set_status(input_path, "Failed")
        QMessageBox.critical(self, "Processing Error", f"Failed processing '{Path(input_path).name}':\n\n{err}")

    def _on_batch_finished(self, summary: BatchSummary) -> None:
        self._worker = None
        self._update_controls_state()

        if summary.stopped:
            self.lbl_status.setText("Processing stopped by user.")
            return

        if summary.failed_count > 0 and not summary.completed:
            self.lbl_status.setText("Processing failed. Check logs for details.")
            return

        if summary.completed:
            last = summary.completed[-1]
            self.progress_bar.setValue(1000)
            self.lbl_percent.setText("100.0%")
            self.lbl_eta.setText("ETA 00:00")
            self.lbl_status.setText(
                f"Completed {len(summary.completed)} video(s) • Output saved to {Path(last.output_path).parent}"
            )
            QMessageBox.information(
                self,
                "Export Complete",
                f"Processed {len(summary.completed)} video(s) successfully!\n\n"
                f"Latest output:\n{last.output_path}\n"
                f"Average speed: {last.average_fps:.1f} FPS ({last.device_used})",
            )

    def _update_controls_state(self) -> None:
        running = self._worker is not None and self._worker.isRunning()
        engine_ready = self.engine is not None
        has_videos = len(self.queue_widget.all_paths()) > 0
        has_preview = self._preview_cap is not None

        self.btn_start.setEnabled(engine_ready and has_videos and not running)
        self.btn_stop.setEnabled(running)
        self.btn_select_video.setEnabled(not running)
        self.btn_browse_output.setEnabled(not running)
        self.queue_widget.set_controls_enabled(not running)

        self.btn_play_pause.setEnabled(has_preview and not running)
        self.seek_slider.setEnabled(has_preview and not running)
        self.btn_ai_preview.setEnabled(engine_ready and has_preview and not running)
        self.btn_toggle_compare.setEnabled(has_preview and not running)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls() and extract_video_paths_from_urls(event.mimeData().urls()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        if self._worker is not None and self._worker.isRunning():
            event.ignore()
            return
        paths = extract_video_paths_from_urls(event.mimeData().urls())
        if paths:
            self.on_files_added(paths)
            event.acceptProposedAction()

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            reply = QMessageBox.question(
                self,
                "Processing in Progress",
                "Video processing is currently running. Stop processing and exit?",
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._worker.request_stop()
            self._worker.wait(5000)

        self._close_preview_capture()
        self._sync_config_from_ui()
        if self.engine is not None:
            self.engine.unload()
        super().closeEvent(event)
