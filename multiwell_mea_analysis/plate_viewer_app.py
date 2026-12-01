"""Standalone desktop app: pick a recording, see its plate-wide activity.

Thin PyQt6 wrapper around plotting.plot_plate_raster - requires the 'gui'
extra (pip install -e .[gui]). Run with:

    python -m multiwell_mea_analysis.plate_viewer_app
"""

import os
import sys

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.figure import Figure

from .MEA_features import read_ephys
from .plotting import plot_plate_raster


class _LoadWorker(QThread):
    """Reads a recording's spikes/bursts/netbursts CSVs off the UI thread -
    these can be tens of MB (see read_ephys), so this keeps the window
    responsive while a file loads."""

    loaded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, file_path):
        super().__init__()
        self.file_path = file_path

    def run(self):
        try:
            spikes, _bursts, _netbursts = read_ephys(self.file_path)
            self.loaded.emit(spikes)
        except Exception as e:
            self.failed.emit(str(e))


class PlateViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MEA Plate Viewer")
        self.resize(1600, 1000)

        self.open_btn = QPushButton("Open recording…")
        self.open_btn.clicked.connect(self.open_file)
        self.file_label = QLabel("No recording loaded")

        self.figure = Figure()
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        top_bar = QHBoxLayout()
        top_bar.addWidget(self.open_btn)
        top_bar.addWidget(self.file_label)
        top_bar.addStretch()

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addLayout(top_bar)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)
        self.setCentralWidget(central)

        self._worker = None

    def open_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select a recording", "",
            "Spikes CSV (*_spikes.csv);;All files (*)")
        if file_path:
            self.load_recording(file_path)

    def load_recording(self, file_path):
        self.open_btn.setEnabled(False)
        self.file_label.setText(f"Loading {os.path.basename(file_path)}…")

        self._worker = _LoadWorker(file_path)
        self._worker.loaded.connect(lambda spikes: self._on_loaded(file_path, spikes))
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_loaded(self, file_path, spikes):
        self.open_btn.setEnabled(True)
        wells = sorted(spikes['Well Label'].unique())
        self.file_label.setText(f"{os.path.basename(file_path)} — {len(wells)} wells")

        plot_plate_raster(spikes, wells=wells, fig=self.figure)
        self.canvas.draw()

    def _on_failed(self, message):
        self.open_btn.setEnabled(True)
        self.file_label.setText("Failed to load recording")
        QMessageBox.critical(self, "Error loading recording", message)


def main():
    app = QApplication(sys.argv)
    window = PlateViewer()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
