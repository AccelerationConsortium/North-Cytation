#!/usr/bin/env python3
"""
Visual Vial Management GUI - PySide6

A visual interface for managing robot vial status files.
Shows vials as clickable grid arranged by racks, with editing capabilities.

Usage:
    python vial_manager_gui.py [status_file.csv]

Features:
- Visual vial grid organized by location/rack
- Click vials to edit properties (name, volume, location, etc.)
- Color-coded status indicators (volume, capped, etc.)
- Save/load CSV status files
- Backup on save
- Drag & drop vial moving between locations
"""

import sys
import os
import csv
from vial_csv import read_vial_csv, save_vial_csv
import yaml
import re
import glob
import json
import math
from uuid import uuid4
from decimal import Decimal, InvalidOperation
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
    QWidget, QTabWidget, QGridLayout, QPushButton, QLabel,
    QMessageBox, QFileDialog, QDialog, QFormLayout,
    QLineEdit, QDoubleSpinBox, QSpinBox, QCheckBox, QComboBox,
    QStatusBar, QMenuBar, QToolBar, QScrollArea, QFrame,
    QSplitter, QGroupBox, QTextEdit, QDialogButtonBox, QTreeWidget,
    QTreeWidgetItem, QHeaderView, QSizePolicy, QTableWidget, QTableWidgetItem
)
from PySide6.QtCore import Qt, Signal, QSize, QMimeData, QTimer, QObject, QEvent, QRectF
from PySide6.QtGui import (
    QAction, QPalette, QPainter, QFont, QPixmap, 
    QDrag, QColor, QBrush, QPen
)

# Import ConfigManager for workflow config handling
try:
    from workflow_config_manager import ConfigManager
except ImportError:
    ConfigManager = None


def disable_wheel_events(widget):
    """Completely disable mouse wheel events on widget.
    
    This prevents accidental value changes when scrolling through forms.
    """
    widget.wheelEvent = lambda event: None


VIAL_MOVE_MIME = "application/x-north-vial-layout"


class VialDropTarget:
    def _drag_payload(self, event):
        window = self.window()
        if not isinstance(window, VialManagerMainWindow) or window._layout_readonly:
            return None
        if not event.mimeData().hasFormat(VIAL_MOVE_MIME):
            return None
        try:
            payload = json.loads(bytes(event.mimeData().data(VIAL_MOVE_MIME)))
            if payload['owner'] != window._drag_owner:
                return None
            matches = [vial for vial in window.original_vials_data
                       if str(vial['vial_index']) == payload['vial_index']]
            if len(matches) != 1:
                return None
            vial = matches[0]
            if [vial['location'], int(Decimal(str(vial['location_index'])))] != payload['source']:
                return None
            return payload
        except (ValueError, KeyError, TypeError, InvalidOperation, OverflowError):
            return None

    def _drop_address(self):
        if isinstance(self, VialWidget):
            return self.vial_data['location'], self.vial_data['location_index']
        if hasattr(self, 'location_name'):
            return self.location_name, self.position
        return self.location, self.location_index

    def _highlight_drop(self, enabled):
        if enabled and not hasattr(self, '_drop_style'):
            self._drop_style = self.styleSheet()
            self.setStyleSheet(self._drop_style +
                              f"\n{type(self).__name__} {{ border: 3px solid #0078d4; }}")
        elif not enabled and hasattr(self, '_drop_style'):
            self.setStyleSheet(self._drop_style)
            del self._drop_style

    def dragEnterEvent(self, event):
        if self._drag_payload(event) is not None:
            event.setDropAction(Qt.MoveAction)
            event.accept()
            self._highlight_drop(True)
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dragLeaveEvent(self, event):
        self._highlight_drop(False)
        event.accept()

    def dropEvent(self, event):
        payload = self._drag_payload(event)
        self._highlight_drop(False)
        if payload is None:
            event.ignore()
            return
        window = self.window()
        location, index = self._drop_address()
        if window._move_vial(payload['vial_index'], location, index, refresh=False):
            event.setDropAction(Qt.MoveAction)
            event.accept()
            QTimer.singleShot(0, window._refresh_after_drop)
        else:
            event.ignore()


class ClickableLabel(VialDropTarget, QLabel):
    '''Clickable QLabel for empty vial slots.'''
    clicked = Signal()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setAcceptDrops(True)
    
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class VialWidget(VialDropTarget, QFrame):
    """Visual representation of a single vial that can be clicked and edited."""
    
    vial_clicked = Signal(dict)  # Emits vial data when clicked
    vial_moved = Signal(dict, str, int)  # Emits (vial_data, new_location, new_index)
    
    def __init__(self, vial_data: Dict, parent=None, capacity_ml=None):
        super().__init__(parent)
        self.vial_data = vial_data.copy()
        self.capacity_ml = capacity_ml
        self._press_position = None
        self._drag_started = False
        self.setFixedSize(150, 100)  # Even wider vial widget for longer names
        self.setFrameStyle(QFrame.StyledPanel | QFrame.Raised)
        self.setLineWidth(2)
        
        # Enable drag and drop
        self.setAcceptDrops(True)
        
        # Create layout
        layout = QHBoxLayout(self)
        layout.setContentsMargins(7, 8, 7, 8)
        layout.setSpacing(6)

        # Stack the cap and graduated vial body inside the tile.
        symbols = QVBoxLayout()
        symbols.setSpacing(0)
        self.cap_icon = QLabel()
        self.cap_icon.setFixedSize(30, 30)
        cap_policy = self.cap_icon.sizePolicy()
        cap_policy.setRetainSizeWhenHidden(True)
        self.cap_icon.setSizePolicy(cap_policy)
        self.cap_icon.setAttribute(Qt.WA_TransparentForMouseEvents)
        symbols.addWidget(self.cap_icon)
        self.fill_icon = QLabel()
        self.fill_icon.setFixedSize(30, 46)
        self.fill_icon.setAttribute(Qt.WA_TransparentForMouseEvents)
        symbols.addWidget(self.fill_icon)
        layout.addLayout(symbols)
        details = QVBoxLayout()
        details.setSpacing(4)
        layout.addLayout(details, 1)

        # Vial name label
        self.name_label = QLabel(self.vial_data.get('vial_name', 'Unknown'))
        self.name_label.setWordWrap(True)
        self.name_label.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        font = QFont()
        font.setPointSize(8)
        font.setBold(True)
        self.name_label.setFont(font)
        details.addWidget(self.name_label)
        readings = QVBoxLayout()
        readings.setSpacing(4)
        readings.addStretch(1)
        details.addLayout(readings, 1)
        
        # Volume label
        volume = self.vial_data.get('vial_volume', 0)
        try:
            volume_val = float(volume)
            volume_text = f"{volume_val:.1f}mL"
        except (ValueError, TypeError):
            volume_text = "?.?mL"
        
        self.volume_label = QLabel(volume_text)
        self.volume_label.setAlignment(Qt.AlignCenter)
        font.setPointSize(8)
        font.setBold(False)
        self.volume_label.setFont(font)
        readings.addWidget(self.volume_label)
        
        # Status indicator
        self.status_label = QLabel()
        self.status_label.setAlignment(Qt.AlignCenter)
        font.setPointSize(7)
        self.status_label.setFont(font)
        self.status_label.setStyleSheet("color: #46515b;")
        readings.addWidget(self.status_label)
        readings.addStretch(1)
        for label in (self.name_label, self.volume_label, self.status_label):
            label.setAttribute(Qt.WA_TransparentForMouseEvents)
        
        self._update_appearance()
    
    def _update_appearance(self):
        """Update visual appearance based on vial properties."""
        capped = self.vial_data.get('capped', False)
        if isinstance(capped, str):
            capped = capped.lower() in ('true', '1', 'yes')
        
        # Show clear cap status text
        cap_type = self.vial_data.get('cap_type', 'open')
        if capped:
            if cap_type == 'open':
                status = "Open Cap"  # Capped but accessible for pipetting
            elif cap_type and cap_type not in ['closed', 'capped', '']:
                status = f"Closed Cap ({cap_type})"  # Show specific cap type like screw, snap
            else:
                status = "Closed Cap"  # Generic closed cap
        else:
            status = "Uncapped"
        
        self.status_label.setText(status)
        self._update_cap_icon(capped, cap_type)
        self._update_fill_icon()

        # The graduated vial carries volume information; keep the tile neutral.
        self.setStyleSheet("""
            VialWidget {
                background-color: #f5f7f9;
                border: 2px solid #9aa6b2;
                border-radius: 8px;
            }
            VialWidget:hover {
                border-color: #0078d4;
                border-width: 3px;
            }
        """)

    def _update_cap_icon(self, capped, cap_type):
        """Draw a top-view cap: an open centre or a solid closed lid."""
        self.cap_icon.setVisible(bool(capped))
        if not capped:
            self.cap_icon.clear()
            self.setToolTip("Uncapped vial")
            return

        is_open = cap_type == 'open'
        description = "Open cap (centre opening)" if is_open else "Closed cap (solid lid)"
        self.setToolTip(description)
        self.cap_icon.setAccessibleName(description)
        # Render at double resolution to keep the small symbol sharp on HiDPI screens.
        pixmap = QPixmap(60, 60)
        pixmap.setDevicePixelRatio(2)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor('#243746') if is_open else QColor('black'), 2))
        painter.setBrush(QColor('#16816a') if is_open else QColor('black'))
        painter.drawEllipse(3, 3, 24, 24)
        if is_open:
            painter.setBrush(QColor('white'))
            painter.drawEllipse(9, 9, 12, 12)
        painter.end()
        self.cap_icon.setPixmap(pixmap)

    def _update_fill_icon(self):
        """Show recorded volume relative to the configured rack capacity."""
        try:
            capacity = float(self.capacity_ml)
            volume = float(self.vial_data.get('vial_volume'))
            valid = (math.isfinite(capacity) and capacity > 0
                     and math.isfinite(volume) and volume >= 0)
        except (ValueError, TypeError, OverflowError):
            valid = False

        if valid:
            fraction = volume / capacity
            description = f"{volume:g} / {capacity:g} mL"
            if volume > capacity:
                description += " - above rack capacity"
            self.volume_label.setText(f"{volume:g} / {capacity:g} mL")
        else:
            description = "Fullness unavailable: volume or rack capacity is unknown or invalid"
            try:
                volume = float(self.vial_data.get('vial_volume'))
                volume_text = f"{volume:g} mL" if math.isfinite(volume) and volume >= 0 else "Volume unknown"
            except (ValueError, TypeError, OverflowError):
                volume_text = "Volume unknown"
            self.volume_label.setText(volume_text)

        self.fill_icon.setAccessibleName(description)
        self.setToolTip(self.toolTip() + "\n" + description + "\nTick marks divide rack capacity into quarters")
        pixmap = QPixmap(60, 92)
        pixmap.setDevicePixelRatio(2)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(QRectF(6, 3, 18, 40), QColor('white'))
        if valid:
            height = 40 * min(1.0, fraction)
            liquid = QColor('#c44c36') if volume > capacity else QColor('#398dcc')
            painter.fillRect(QRectF(6, 43 - height, 18, height), liquid)
        else:
            painter.setPen(QColor('#666666'))
            painter.drawText(QRectF(6, 3, 18, 40), Qt.AlignCenter, '?')
        painter.setPen(QPen(QColor('#243746'), 1.5))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(QRectF(6, 3, 18, 40))
        for tick in range(5):
            y = 3 + tick * 10
            painter.drawLine(20, y, 28, y)
        painter.end()
        self.fill_icon.setPixmap(pixmap)
    
    def mousePressEvent(self, event):
        """Handle mouse clicks to emit vial data."""
        if event.button() == Qt.LeftButton:
            self._press_position = event.position().toPoint()
            self._drag_started = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        window = self.window()
        if (self._press_position is None or self._drag_started or
                not event.buttons() & Qt.LeftButton or
                not isinstance(window, VialManagerMainWindow) or window._layout_readonly):
            return
        if (event.position().toPoint() - self._press_position).manhattanLength() < QApplication.startDragDistance():
            return
        self._drag_started = True
        try:
            window._validate_vial_positions(window.original_vials_data)
        except (ValueError, KeyError, TypeError) as error:
            self._press_position = None
            QMessageBox.warning(window, "Cannot Move Vial", str(error))
            return
        payload = {
            'owner': window._drag_owner,
            'vial_index': str(self.vial_data['vial_index']),
            'source': [self.vial_data['location'], int(Decimal(str(self.vial_data['location_index'])))],
        }
        mime = QMimeData()
        mime.setData(VIAL_MOVE_MIME, json.dumps(payload).encode('utf-8'))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(self.grab())
        drag.setHotSpot(self._press_position)
        window._active_drag = True
        try:
            drag.exec(Qt.MoveAction)
        finally:
            window._active_drag = False
            window._drag_tab_timer.stop()
            window._drag_tab_index = -1
            self._press_position = None
            window._refresh_after_drop()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            if self._press_position is not None and not self._drag_started:
                window = self.window()
                if not isinstance(window, VialManagerMainWindow) or not window._layout_readonly:
                    self.vial_clicked.emit(self.vial_data.copy())
            self._press_position = None
        super().mouseReleaseEvent(event)
    
    def update_vial_data(self, new_data: Dict):
        """Update vial data and refresh display."""
        self.vial_data.update(new_data)
        
        # Update labels
        self.name_label.setText(self.vial_data.get('vial_name', 'Unknown'))
        
        volume = self.vial_data.get('vial_volume', 0)
        try:
            volume_val = float(volume)
            volume_text = f"{volume_val:.1f}mL"
        except (ValueError, TypeError):
            volume_text = "?.?mL"
        self.volume_label.setText(volume_text)
        
        self._update_appearance()
    
    def get_vial_data(self) -> Dict:
        """Get current vial data."""
        return self.vial_data.copy()


class VialEditDialog(QDialog):
    """Dialog for editing vial properties."""
    
    def __init__(self, vial_data: Dict, parent=None):
        super().__init__(parent)
        self.vial_data = vial_data.copy()
        self.setWindowTitle(f"Edit Vial: {vial_data.get('vial_name', 'Unknown')}")
        self.setModal(True)
        self.resize(500, 625)  # 25% larger than 400x500
        
        self._setup_ui()
        self._populate_fields()
    
    def _setup_ui(self):
        """Set up the dialog UI."""
        layout = QVBoxLayout(self)
        
        # Form layout for vial properties
        form_layout = QFormLayout()
        
        # Basic properties
        self.name_edit = QLineEdit()
        form_layout.addRow("Vial Name:", self.name_edit)
        
        self.location_edit = QLineEdit()
        form_layout.addRow("Location:", self.location_edit)
        
        self.location_index_spin = QSpinBox()
        self.location_index_spin.setRange(0, 99)
        disable_wheel_events(self.location_index_spin)  # Prevent scroll interference
        form_layout.addRow("Location Index:", self.location_index_spin)
        
        self.volume_spin = QDoubleSpinBox()
        self.volume_spin.setRange(0.0, 50.0)
        self.volume_spin.setDecimals(3)
        self.volume_spin.setSuffix(" mL")
        disable_wheel_events(self.volume_spin)  # Prevent scroll interference
        form_layout.addRow("Volume:", self.volume_spin)
        
        self.capped_check = QCheckBox()
        form_layout.addRow("Capped:", self.capped_check)
        
        self.cap_type_edit = QComboBox()
        self.cap_type_edit.addItems(["closed", "open"])
        form_layout.addRow("Cap Type:", self.cap_type_edit)
        
        self.vial_type_combo = QComboBox()
        self.vial_type_combo.addItems(["8_mL", "20_mL", "50_mL", "custom"])
        self.vial_type_combo.setEditable(True)
        disable_wheel_events(self.vial_type_combo)  # Prevent scroll interference
        form_layout.addRow("Vial Type:", self.vial_type_combo)
        
        # Home location
        self.home_location_edit = QLineEdit()
        form_layout.addRow("Home Location:", self.home_location_edit)
        
        self.home_index_spin = QSpinBox()
        self.home_index_spin.setRange(0, 99)
        disable_wheel_events(self.home_index_spin)  # Prevent scroll interference
        form_layout.addRow("Home Index:", self.home_index_spin)
        
        # Sample tracking: which stock this vial holds, and what the log says is in it
        from stock_dialogs import fill_stock_combo, handle_add_new
        self.stock_combo = QComboBox()
        fill_stock_combo(self.stock_combo, self._original_stock())
        self.stock_combo.activated.connect(
            lambda _: handle_add_new(self.stock_combo, self, self._original_stock()))
        self.stock_combo.setToolTip("Changing a vial's stock makes it a new vial (new ID).")
        form_layout.addRow("Stock:", self.stock_combo)
        self.contents_label = QLabel(self._contents_text())
        self.contents_label.setWordWrap(True)
        self.contents_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.contents_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        form_layout.addRow("Contents:", self.contents_label)

        # Notes field (optional - for additional information)
        self.notes_edit = QTextEdit()
        self.notes_edit.setMaximumHeight(60)
        self.notes_edit.setPlaceholderText("Optional notes about this vial...")
        form_layout.addRow("Notes (optional):", self.notes_edit)
        
        layout.addLayout(form_layout)
        
        # Button box with Remove and Empty options
        button_layout = QHBoxLayout()
        
        self.remove_button = QPushButton("Remove Vial")
        self.remove_button.setStyleSheet("QPushButton { background-color: #ffcccc; }")
        button_layout.addWidget(self.remove_button)
        
        self.empty_button = QPushButton("Empty Vial")
        self.empty_button.setStyleSheet("QPushButton { background-color: #fff3cd; color: #856404; }")
        self.empty_button.setToolTip("Quickly set volume to 0 and close dialog")
        button_layout.addWidget(self.empty_button)
        
        button_layout.addStretch()
        
        ok_button = QPushButton("Save Changes")
        cancel_button = QPushButton("Cancel")
        
        ok_button.clicked.connect(self.accept)
        cancel_button.clicked.connect(self.reject)
        self.remove_button.clicked.connect(self.remove_vial)
        self.empty_button.clicked.connect(self.empty_vial)
        
        button_layout.addWidget(ok_button)
        button_layout.addWidget(cancel_button)
        
        layout.addLayout(button_layout)
    
    def remove_vial(self):
        """Mark vial for removal."""
        reply = QMessageBox.question(
            self, "Remove Vial", 
            f"Remove vial '{self.vial_data.get('vial_name', 'Unknown')}'?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            # Set a special flag to indicate removal
            self.vial_data['_remove'] = True
            self.accept()
    
    def empty_vial(self):
        """Quickly set volume to 0 and close dialog."""
        # Set volume to 0
        self.volume_spin.setValue(0.0)
        # Immediately accept the dialog to save and close
        self.accept()
    
    def _populate_fields(self):
        """Populate form fields with vial data."""
        self.name_edit.setText(str(self.vial_data.get('vial_name', '')))
        self.location_edit.setText(str(self.vial_data.get('location', '')))
        
        try:
            loc_index = int(float(self.vial_data.get('location_index', 0)))
        except (ValueError, TypeError):
            loc_index = 0
        self.location_index_spin.setValue(loc_index)
        
        try:
            volume = float(self.vial_data.get('vial_volume', 0))
        except (ValueError, TypeError):
            volume = 0.0
        self.volume_spin.setValue(volume)
        
        capped = self.vial_data.get('capped', False)
        if isinstance(capped, str):
            capped = capped.lower() in ('true', '1', 'yes')
        self.capped_check.setChecked(bool(capped))
        
        cap_type = str(self.vial_data.get('cap_type', 'closed'))
        index = self.cap_type_edit.findText(cap_type)
        if index >= 0:
            self.cap_type_edit.setCurrentIndex(index)
        else:
            self.cap_type_edit.setCurrentIndex(0)  # Default to "closed"
        
        vial_type = str(self.vial_data.get('vial_type', '8_mL'))
        index = self.vial_type_combo.findText(vial_type)
        if index >= 0:
            self.vial_type_combo.setCurrentIndex(index)
        else:
            self.vial_type_combo.setCurrentText(vial_type)
        
        self.home_location_edit.setText(str(self.vial_data.get('home_location', '')))
        
        try:
            home_index = int(float(self.vial_data.get('home_location_index', 0)))
        except (ValueError, TypeError):
            home_index = 0
        self.home_index_spin.setValue(home_index)
        
        self.notes_edit.setPlainText(str(self.vial_data.get('notes', '')))
    
    def _original_stock(self):
        value = self.vial_data.get("stock_id")
        return value.strip() if isinstance(value, str) else ""

    def _contents_text(self):
        try:
            from experiment_tracking import sample_tracking
            return sample_tracking.describe_contents(self.vial_data.get("container_id"), self._original_stock())
        except Exception as error:
            return f"Unavailable ({error})"

    def get_vial_data(self) -> Dict:
        """Get updated vial data from form; a changed stock gives the vial a new ID."""
        from experiment_tracking import sample_tracking
        data = self._form_data()
        choice = self.stock_combo.currentData()
        if choice != self._original_stock() and choice is not None and choice != "__new__":
            data = sample_tracking.vial_after_stock_choice(data, choice)
        return data

    def _form_data(self) -> Dict:
        return {
            'vial_name': self.name_edit.text(),
            'location': self.location_edit.text(),
            'location_index': self.location_index_spin.value(),
            'vial_volume': self.volume_spin.value(),
            'capped': self.capped_check.isChecked(),
            'cap_type': self.cap_type_edit.currentText(),
            'vial_type': self.vial_type_combo.currentText(),
            'home_location': self.home_location_edit.text(),
            'home_location_index': self.home_index_spin.value(),
            'notes': self.notes_edit.toPlainText(),
            # Preserve other fields that might exist
            **{k: v for k, v in self.vial_data.items() 
               if k not in ['vial_name', 'location', 'location_index', 'vial_volume',
                           'capped', 'cap_type', 'vial_type', 'home_location', 
                           'home_location_index', 'notes']}
        }


class LogVialsWidget(QWidget):
    """Widget to display vials found in the latest log file with status indicators."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.log_vials = set()
        self.csv_vials = set()
        self.errors_detected = False
        print("[DEBUG] LogVialsWidget initialized")
        self._setup_ui()
    
    def _setup_ui(self):
        """Setup the log vials display UI."""
        layout = QVBoxLayout(self)
        
        # Header label
        header = QLabel("Log File Vials")
        header.setStyleSheet("font-weight: bold; font-size: 11px; padding: 2px;")
        layout.addWidget(header)
        
        # Manual load button - below the label
        self.load_button = QPushButton("Load Log File")
        self.load_button.setFixedSize(100, 25)
        self.load_button.setToolTip("Load log file manually")
        self.load_button.clicked.connect(self._load_log_file_manually)
        layout.addWidget(self.load_button)
        
        # Scrollable list - much narrower but taller
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(120)  # Much narrower
        scroll.setMaximumHeight(500)  # Taller to use more vertical space
        
        self.vials_list_widget = QWidget()
        self.vials_list_layout = QVBoxLayout(self.vials_list_widget)
        self.vials_list_layout.setAlignment(Qt.AlignTop)
        
        scroll.setWidget(self.vials_list_widget)
        layout.addWidget(scroll)
        
        # Error warning label (hidden by default)
        self.error_warning = QLabel("⚠️ Errors Detected")
        self.error_warning.setStyleSheet("""
            background-color: #fff3cd;
            color: #856404;
            border: 1px solid #ffeaa7;
            border-radius: 3px;
            padding: 3px;
            font-size: 9px;
            font-weight: bold;
        """)
        self.error_warning.hide()
        layout.addWidget(self.error_warning)
    
    def update_log_vials(self):
        """Find and parse the latest log file for vial names."""
        try:
            # Find the most recent log file
            log_pattern = os.path.join("logs", "experiment_log*.log")
            log_files = glob.glob(log_pattern)
            
            if not log_files:
                print("[DEBUG] No log files found")
                return
            
            # Sort by modification time, get the most recent
            latest_log = max(log_files, key=os.path.getmtime)
            log_name = os.path.basename(latest_log)
            
            # Parse the log file for vial names and errors
            vial_names = set()
            errors_found = False
            pattern = r'Pipetting from vial\\s+([^,]+),'
            
            with open(latest_log, 'r', encoding='utf-8') as f:
                for line in f:
                    # Check for errors
                    if '- ERROR -' in line:
                        errors_found = True
                    
                    # Check for vial names
                    matches = re.findall(pattern, line)
                    for match in matches:
                        vial_name = match.strip()
                        if vial_name:
                            vial_names.add(vial_name)
            
            self.log_vials = vial_names
            self.errors_detected = errors_found
            print(f"[DEBUG] Loaded from: {log_name} ({len(vial_names)} vials)")
            self._update_display()
            
        except Exception as e:
            print(f"[DEBUG] Error reading logs: {str(e)}")
    
    def update_csv_vials(self, csv_vials):
        """Update the list of vials from the loaded CSV file."""
        print(f"[DEBUG] Updating CSV vials: {csv_vials}")
        self.csv_vials = set(csv_vials) if csv_vials else set()
        print(f"[DEBUG] CSV vials set: {self.csv_vials}")
        self._update_display()
    
    def _load_log_file_manually(self):
        """Allow user to manually select a log file."""
        print("[DEBUG] Manual log file selection requested")
        from PySide6.QtWidgets import QFileDialog
        
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Log File",
            "logs",
            "Log Files (*.log);;All Files (*)"
        )
        
        if file_path:
            print(f"[DEBUG] User selected log file: {file_path}")
            self._parse_specific_log_file(file_path)
    
    def _parse_specific_log_file(self, log_file_path):
        """Parse a specific log file for vial names."""
        print(f"[DEBUG] Parsing specific log file: {log_file_path}")
        try:
            if not os.path.exists(log_file_path):
                print(f"[DEBUG] ERROR: Log file does not exist: {log_file_path}")
                return
                
            file_size = os.path.getsize(log_file_path)
            print(f"[DEBUG] Log file size: {file_size} bytes")
            
            # Parse the log file for vial names and errors
            vial_names = set()
            errors_found = False
            patterns_to_try = [
                r'Pipetting from vial\s+([^,]+),',
                r'Pipetting from vial ([^,]+),',
                r'from vial\s+([^,]+),',
                r'from vial ([^,]+),'
            ]
            
            line_count = 0
            total_matches_found = 0
            
            with open(log_file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line_count += 1
                    
                    # Show first few lines for debugging
                    if line_num <= 3:
                        print(f"[DEBUG] Line {line_num}: {line.strip()[:80]}...")
                    
                    # Check for errors
                    if '- ERROR -' in line:
                        errors_found = True
                        print(f"[DEBUG] Error detected on line {line_num}")
                    
                    # Try each pattern
                    for i, pattern in enumerate(patterns_to_try):
                        matches = re.findall(pattern, line)
                        if matches:
                            total_matches_found += 1
                            for match in matches:
                                vial_name = match.strip()
                                if vial_name:
                                    vial_names.add(vial_name)
                                    print(f"[DEBUG] Pattern {i+1} found vial: '{vial_name}' (line {line_num})")
            
            print(f"[DEBUG] Processed {line_count} lines, found {total_matches_found} pipetting matches")
            print(f"[DEBUG] Unique vials found: {sorted(vial_names)} (total: {len(vial_names)})")
            
            self.log_vials = vial_names
            self.errors_detected = errors_found
            log_name = os.path.basename(log_file_path)
            if errors_found:
                print(f"[DEBUG] Manual load complete: {log_name} ({len(vial_names)} vials, ERRORS DETECTED)")
            else:
                print(f"[DEBUG] Manual load complete: {log_name} ({len(vial_names)} vials)")
            self._update_display()
            
        except Exception as e:
            import traceback
            error_msg = f"Error parsing log: {str(e)}"
            print(f"[DEBUG] {error_msg}")
            print(f"[DEBUG] Traceback: {traceback.format_exc()}")
    
    def _update_display(self):
        """Update the visual display of log vials with status indicators."""
        print(f"[DEBUG] Updating display with {len(self.log_vials)} log vials and {len(self.csv_vials)} CSV vials")
        
        # Clear existing items
        for i in reversed(range(self.vials_list_layout.count())):
            child = self.vials_list_layout.itemAt(i).widget()
            if child:
                child.deleteLater()
        
        # Add vials with status indicators
        for vial_name in sorted(self.log_vials):
            item_widget = QWidget()
            item_layout = QHBoxLayout(item_widget)
            item_layout.setContentsMargins(1, 1, 1, 1)  # Smaller margins
            
            # Status indicator
            status_label = QLabel()
            if vial_name in self.csv_vials:
                status_label.setText("✅")
                status_label.setToolTip(f"{vial_name} - Found in CSV")
                item_widget.setStyleSheet("background-color: #e8f5e8; border-radius: 2px;")
                print(f"[DEBUG] ✅ {vial_name} - found in CSV")
            else:
                status_label.setText("❌")
                status_label.setToolTip(f"{vial_name} - Missing from CSV")
                item_widget.setStyleSheet("background-color: #ffe8e8; border-radius: 2px;")
                print(f"[DEBUG] ❌ {vial_name} - missing from CSV")
            
            status_label.setFixedWidth(16)  # Smaller icon
            item_layout.addWidget(status_label)
            
            # Vial name - smaller text
            name_label = QLabel(vial_name)
            name_label.setStyleSheet("font-size: 8px; padding: 1px;")  # Smaller font
            name_label.setWordWrap(True)
            item_layout.addWidget(name_label)
            
            self.vials_list_layout.addWidget(item_widget)
        
        # Add stretch to push items to top
        self.vials_list_layout.addStretch()
        
        # Update error warning visibility
        if self.errors_detected:
            self.error_warning.show()
            print(f"[DEBUG] Display update complete - ERRORS DETECTED")
        else:
            self.error_warning.hide()
            print(f"[DEBUG] Display update complete")


class VialRackWidget(QScrollArea):
    """Widget showing vials arranged in a rack grid."""
    
    vial_edited = Signal(dict)  # Emits updated vial data
    vial_added = Signal(dict)   # Emits new vial data
    
    def __init__(self, location_name: str, parent=None, area=None):
        super().__init__(parent)
        self.location_name = location_name
        self.vials = {}  # location_index -> VialWidget
        self.vial_data_list = []
        self.empty_slots = {}  # location_index -> QLabel (for clickable empty slots)
        
        # Create scroll area content
        self.content_widget = QWidget()
        self.setWidget(self.content_widget)
        self.setWidgetResizable(True)
        
        # Grid layout for vials (8x6 = 48 positions for main_8mL_rack)
        self.grid_layout = QGridLayout(self.content_widget)
        self.grid_layout.setSpacing(5)
        
        if area is None:
            with (Path(__file__).resolve().parent / "robot_state" / "vial_positions.yaml").open(
                    encoding="utf-8") as stream:
                area = yaml.safe_load(stream)[location_name]
        self.grid_rows = area['grid_params']['num_rows']
        self.grid_cols = area['grid_params']['num_cols']
        self.rack_size = area['rack_size']
        self.capacity_ml = area.get('vial_volume')
        
        self._setup_grid()
    
    def _setup_grid(self):
        """Set up the empty vial grid."""
        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
        self.vials.clear()
        self.empty_slots.clear()
        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                # Calculate position number to match our column-major right-to-left layout
                column_number = (self.grid_cols - 1) - col  # Rightmost col = 0
                position = column_number * self.grid_rows + row
                if position >= self.rack_size:
                    continue
                
                # Create clickable empty slot placeholder
                placeholder = ClickableLabel(f"{position}")
                placeholder.setAlignment(Qt.AlignCenter)
                placeholder.setStyleSheet("""
                    ClickableLabel {
                        border: 1px dashed #ccc;
                        border-radius: 8px;
                        color: #999;
                        background-color: #f9f9f9;
                    }
                    ClickableLabel:hover {
                        background-color: #e8f4fd;
                        border-color: #0078d4;
                    }
                """)
                placeholder.setFixedSize(80, 100)
                placeholder.position = position
                placeholder.location_name = self.location_name
                placeholder.clicked.connect(self._on_empty_slot_clicked)
                
                self.grid_layout.addWidget(placeholder, row, col)
                self.empty_slots[position] = placeholder
    
    def add_vials(self, vials_data: List[Dict]):
        """Add vials to the rack."""
        self.vial_data_list = [v for v in vials_data if v.get('location') == self.location_name]
        print(f"[DEBUG] VialRackWidget({self.location_name}): Found {len(self.vial_data_list)} vials for this location")
        
        for vial_data in self.vial_data_list:
            try:
                location_index = int(float(vial_data.get('location_index', 0)))  # Convert float string to int
                print(f"[DEBUG] Processing vial: {vial_data.get('vial_name', 'unknown')} at index {location_index}")
            except (ValueError, TypeError):
                print(f"[DEBUG] Failed to parse location_index for vial: {vial_data}")
                continue
                
            if not 0 <= location_index < self.rack_size:
                print(f"[DEBUG] Skipping vial {vial_data.get('vial_name', 'unknown')}: index {location_index} out of bounds ({self.grid_rows}x{self.grid_cols})")
                continue  # Skip if position is out of bounds
            
            # Calculate grid position: 0=top-right, 47=bottom-left
            # Column-major ordering going right-to-left, top-to-bottom
            column_number = location_index // self.grid_rows  # Which column (0 for positions 0-5, 1 for 6-11, etc.)
            row = location_index % self.grid_rows              # Which row within that column
            col = (self.grid_cols - 1) - column_number         # Flip horizontally (rightmost column = 0)
            
            print(f"[DEBUG] Grid position for {vial_data.get('vial_name', 'unknown')}: row={row}, col={col}")
            
            # Remove placeholder and add vial widget
            old_item = self.grid_layout.itemAtPosition(row, col)
            if old_item:
                old_widget = old_item.widget()
                if old_widget:
                    self.grid_layout.removeWidget(old_widget)
                    old_widget.hide()
                    old_widget.deleteLater()
            self.empty_slots.pop(location_index, None)
            
            try:
                # Create vial widget
                vial_widget = VialWidget(vial_data, capacity_ml=self.capacity_ml)
                vial_widget.vial_clicked.connect(self._on_vial_clicked)
                
                self.grid_layout.addWidget(vial_widget, row, col)
                self.vials[location_index] = vial_widget
                print(f"[DEBUG] Successfully added vial widget for {vial_data.get('vial_name', 'unknown')}")
            except Exception as e:
                print(f"[DEBUG] ERROR creating VialWidget for {vial_data.get('vial_name', 'unknown')}: {e}")
                import traceback
                traceback.print_exc()
    
    def _on_vial_clicked(self, vial_data: Dict):
        """Handle vial click to open edit dialog."""
        dialog = VialEditDialog(vial_data, self)
        if dialog.exec() == QDialog.Accepted:
            self.vial_edited.emit(dialog.get_vial_data())
    
    def _on_empty_slot_clicked(self):
        """Handle clicking on empty slot to add new vial."""
        sender = self.sender()
        position = getattr(sender, 'position', 0)
        
        # Create new vial data template
        new_vial_data = {
            'vial_index': self._get_next_vial_index(),
            'vial_name': f'new_vial_{position}',
            'location': self.location_name,
            'location_index': position,
            'vial_volume': 0.0,
            'capped': False,
            'cap_type': 'open',
            'vial_type': '8_mL',
            'home_location': self.location_name,
            'home_location_index': position
        }
        
        dialog = VialEditDialog(new_vial_data, self)
        dialog.setWindowTitle('Add New Vial')
        if dialog.exec() == QDialog.Accepted:
            updated_data = dialog.get_vial_data()
            self.vial_added.emit(updated_data)
    
    def _get_next_vial_index(self) -> int:
        """Get the next available vial index globally across all racks."""
        existing_indices = set()
        
        # Check all vials from all racks via parent window
        parent_window = self.parent()
        while parent_window and not hasattr(parent_window, 'rack_widgets'):
            parent_window = parent_window.parent()
        
        if parent_window and hasattr(parent_window, 'rack_widgets'):
            # Collect indices from all rack widgets
            for widget in parent_window.rack_widgets.values():
                try:
                    widget_vials = widget.get_vials_data()
                    for vial in widget_vials:
                        try:
                            existing_indices.add(int(vial.get('vial_index', 0)))
                        except (ValueError, TypeError):
                            pass
                except Exception:
                    pass
        else:
            # Fallback: only check local vials if parent not found
            for vial in self.vial_data_list:
                try:
                    existing_indices.add(int(vial.get('vial_index', 0)))
                except (ValueError, TypeError):
                    pass
        
        # Find first available index starting from 0
        next_index = 0
        while next_index in existing_indices:
            next_index += 1
        return next_index
    
    def get_vials_data(self) -> List[Dict]:
        """Get current vials data for this rack."""
        return self.vial_data_list.copy()


class CombinedRackWidget(QScrollArea):
    """Widget showing multiple small racks (large_vial_rack, photoreactor, clamp) in one tab."""
    
    vial_edited = Signal(dict)  # Emits updated vial data
    
    def __init__(self, parent=None, areas=None):
        super().__init__(parent)
        if areas is None:
            with (Path(__file__).resolve().parent / "robot_state" / "vial_positions.yaml").open(
                    encoding="utf-8") as stream:
                areas = yaml.safe_load(stream)
        self.areas = areas
        self.vials = {}  # (location, location_index) -> VialWidget
        self.vial_data_list = []
        
        # Create scroll area content
        self.content_widget = QWidget()
        self.setWidget(self.content_widget)
        self.setWidgetResizable(True)
        
        # Main vertical layout
        self.main_layout = QVBoxLayout(self.content_widget)
        
        # Create sections for each rack type
        self._setup_sections()
    
    def _setup_sections(self):
        """Set up sections for different rack types."""
        # Clear any existing widgets from the layout before rebuilding
        while self.main_layout.count():
            item = self.main_layout.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()

        # Large Vial Rack section (2x2 grid)
        large_vial_group = QGroupBox("Large Vial Rack (20mL)")
        large_vial_layout = QGridLayout(large_vial_group)
        self.large_vial_grid = large_vial_layout
        self.large_vial_placeholders = {}
        
        # Column-major right-to-left layout (same as small rack): [2,0][3,1]
        # Moves down the column then to the left, matching physical robot layout
        clockwise_positions = [[2, 0], [3, 1]]
        
        for row in range(2):
            for col in range(2):
                pos = clockwise_positions[row][col]
                placeholder = ClickableLabel(f"LV-{pos}")
                placeholder.setAlignment(Qt.AlignCenter)
                placeholder.setStyleSheet("""
                    ClickableLabel {
                        border: 1px dashed #ccc;
                        border-radius: 8px;
                        color: #999;
                        background-color: #f9f9f9;
                        min-height: 100px;
                        min-width: 80px;
                    }
                    ClickableLabel:hover {
                        background-color: #e8f4fd;
                        border-color: #0078d4;
                    }
                """)
                placeholder.location = 'large_vial_rack'
                placeholder.location_index = pos
                placeholder.clicked.connect(self._on_empty_slot_clicked)
                # Ensure consistent sizing in grid
                placeholder.setFixedSize(150, 100)  # Match new wider size
                placeholder.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
                large_vial_layout.addWidget(placeholder, row, col, Qt.AlignCenter)
                self.large_vial_placeholders[('large_vial_rack', pos)] = (placeholder, row, col)
        
        self.main_layout.addWidget(large_vial_group)
        large_vial_group.setVisible(self.areas['large_vial_rack']['rack_present'])
        
        # Photoreactor Array section (single position)
        photoreactor_group = QGroupBox("Photoreactor Array")
        photoreactor_layout = QGridLayout(photoreactor_group)
        self.photoreactor_grid = photoreactor_layout
        self.photoreactor_placeholders = {}
        
        placeholder = ClickableLabel("PR-0")
        placeholder.setAlignment(Qt.AlignCenter)
        placeholder.setStyleSheet("""
            ClickableLabel {
                border: 1px dashed #ccc;
                border-radius: 8px;
                color: #999;
                background-color: #fff9e6;
                min-height: 60px;
                min-width: 80px;
            }
            ClickableLabel:hover {
                background-color: #e8f4fd;
                border-color: #0078d4;
            }
        """)
        placeholder.location = 'photoreactor_array'
        placeholder.location_index = 0
        placeholder.clicked.connect(self._on_empty_slot_clicked)
        photoreactor_layout.addWidget(placeholder, 0, 0)
        self.photoreactor_placeholders[('photoreactor_array', 0)] = (placeholder, 0, 0)
        
        self.main_layout.addWidget(photoreactor_group)
        photoreactor_group.setVisible(self.areas['photoreactor_array']['rack_present'])
        
        # Clamp section (single position)
        clamp_group = QGroupBox("Clamp Position")
        clamp_layout = QGridLayout(clamp_group)
        self.clamp_grid = clamp_layout
        self.clamp_placeholders = {}
        
        placeholder = ClickableLabel("CL-0")
        placeholder.setAlignment(Qt.AlignCenter)
        placeholder.setStyleSheet("""
            ClickableLabel {
                border: 1px dashed #ccc;
                border-radius: 8px;
                color: #999;
                background-color: #f0f8ff;
                min-height: 60px;
                min-width: 80px;
            }
            ClickableLabel:hover {
                background-color: #e8f4fd;
                border-color: #0078d4;
            }
        """)
        placeholder.location = 'clamp'
        placeholder.location_index = 0
        placeholder.clicked.connect(self._on_empty_slot_clicked)
        clamp_layout.addWidget(placeholder, 0, 0)
        self.clamp_placeholders[('clamp', 0)] = (placeholder, 0, 0)
        
        self.main_layout.addWidget(clamp_group)
        clamp_group.setVisible(self.areas['clamp']['rack_present'])
        
        # Add stretch to push everything to top
        self.main_layout.addStretch()
    
    def add_vials(self, vials_data: List[Dict]):
        """Add vials to the appropriate sections."""
        aux_locations = {'large_vial_rack', 'photoreactor_array', 'clamp'}
        self.vial_data_list = [v for v in vials_data if v.get('location') in aux_locations]
        
        for vial_data in self.vial_data_list:
            location = vial_data.get('location')
            
            try:
                location_index = int(float(vial_data.get('location_index', 0)))
            except (ValueError, TypeError):
                continue
            
            # Determine which grid and position
            grid_info = None
            if location == 'large_vial_rack' and location_index < 4:
                grid_info = self.large_vial_placeholders.get(('large_vial_rack', location_index))
                grid_layout = self.large_vial_grid
            elif location == 'photoreactor_array' and location_index == 0:
                grid_info = self.photoreactor_placeholders.get(('photoreactor_array', 0))
                grid_layout = self.photoreactor_grid
            elif location == 'clamp' and location_index == 0:
                grid_info = self.clamp_placeholders.get(('clamp', 0))
                grid_layout = self.clamp_grid
            
            if grid_info:
                placeholder, row, col = grid_info
                
                # Remove placeholder and add vial widget
                grid_layout.removeWidget(placeholder)
                placeholder.hide()
                placeholder.deleteLater()
                
                # Create vial widget
                vial_widget = VialWidget(vial_data, capacity_ml=self.areas[location].get('vial_volume'))
                vial_widget.vial_clicked.connect(self._on_vial_clicked)
                # Ensure consistent sizing in grid
                vial_widget.setFixedSize(150, 100)  # Match new wider size
                vial_widget.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
                
                grid_layout.addWidget(vial_widget, row, col, Qt.AlignCenter)
                self.vials[(location, location_index)] = vial_widget
    
    def _on_vial_clicked(self, vial_data: Dict):
        """Handle vial click to open edit dialog."""
        dialog = VialEditDialog(vial_data, self)
        if dialog.exec() == QDialog.Accepted:
            self.vial_edited.emit(dialog.get_vial_data())
    
    def _restore_placeholder(self, location: str, location_index: int):
        """Restore empty placeholder after vial removal."""
        if location == 'large_vial_rack' and location_index < 4:
            # Use same clockwise mapping as _setup_sections: [3,0][2,1]
            clockwise_positions = [[3, 0], [2, 1]]
            
            # Find the correct row, col for this location_index
            row, col = None, None
            for r in range(2):
                for c in range(2):
                    if clockwise_positions[r][c] == location_index:
                        row, col = r, c
                        break
                if row is not None:
                    break
            
            if row is not None and col is not None:
                placeholder = ClickableLabel(f"LV-{location_index}")
                placeholder.setAlignment(Qt.AlignCenter)
                placeholder.setStyleSheet("""
                    ClickableLabel {
                        border: 1px dashed #ccc;
                        border-radius: 8px;
                        color: #999;
                        background-color: #f9f9f9;
                        min-height: 100px;
                        min-width: 80px;
                    }
                    ClickableLabel:hover {
                        background-color: #e8f4fd;
                        border-color: #0078d4;
                    }
                """)
                placeholder.location = location
                placeholder.location_index = location_index
                placeholder.clicked.connect(self._on_empty_slot_clicked)
                # Ensure consistent sizing in grid
                placeholder.setFixedSize(150, 100)  # Match new wider size
                placeholder.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
                
                self.large_vial_grid.addWidget(placeholder, row, col, Qt.AlignCenter)
                self.large_vial_placeholders[(location, location_index)] = (placeholder, row, col)
            
        elif location == 'photoreactor_array' and location_index == 0:
            placeholder = ClickableLabel("PR-0")
            placeholder.setAlignment(Qt.AlignCenter)
            placeholder.setStyleSheet("""
                ClickableLabel {
                    border: 1px dashed #ccc;
                    border-radius: 8px;
                    color: #999;
                    background-color: #fff9e6;
                    min-height: 60px;
                    min-width: 80px;
                }
                ClickableLabel:hover {
                    background-color: #e8f4fd;
                    border-color: #0078d4;
                }
            """)
            placeholder.location = location
            placeholder.location_index = location_index
            placeholder.clicked.connect(self._on_empty_slot_clicked)
            
            self.photoreactor_grid.addWidget(placeholder, 0, 0)
            self.photoreactor_placeholders[(location, location_index)] = (placeholder, 0, 0)
            
        elif location == 'clamp' and location_index == 0:
            placeholder = ClickableLabel("CL-0")
            placeholder.setAlignment(Qt.AlignCenter)
            placeholder.setStyleSheet("""
                ClickableLabel {
                    border: 1px dashed #ccc;
                    border-radius: 8px;
                    color: #999;
                    background-color: #f0f8ff;
                    min-height: 60px;
                    min-width: 80px;
                }
                ClickableLabel:hover {
                    background-color: #e8f4fd;
                    border-color: #0078d4;
                }
            """)
            placeholder.location = location
            placeholder.location_index = location_index
            placeholder.clicked.connect(self._on_empty_slot_clicked)
            
            self.clamp_grid.addWidget(placeholder, 0, 0)
            self.clamp_placeholders[(location, location_index)] = (placeholder, 0, 0)
    
    def _on_empty_slot_clicked(self):
        """Handle clicking on empty slot to add new vial."""
        sender = self.sender()
        location = getattr(sender, 'location', '')
        location_index = getattr(sender, 'location_index', 0)
        
        # Create new vial data template
        new_vial_data = {
            'vial_index': self._get_next_vial_index(),
            'vial_name': f'new_vial_{location}_{location_index}',
            'location': location,
            'location_index': location_index,
            'vial_volume': 0.0,
            'capped': False,
            'cap_type': 'open',
            'vial_type': '20_mL' if location == 'large_vial_rack' else '8_mL',
            'home_location': location,
            'home_location_index': location_index
        }
        
        dialog = VialEditDialog(new_vial_data, self)
        dialog.setWindowTitle('Add New Vial')
        if dialog.exec() == QDialog.Accepted:
            updated_data = dialog.get_vial_data()
            self.vial_edited.emit(updated_data)
    
    def _get_next_vial_index(self) -> int:
        """Get the next available vial index globally across all racks."""
        existing_indices = set()
        
        # Check all vials from all racks via parent window
        parent_window = self.parent()
        while parent_window and not hasattr(parent_window, 'rack_widgets'):
            parent_window = parent_window.parent()
        
        if parent_window and hasattr(parent_window, 'rack_widgets'):
            # Collect indices from all rack widgets
            for widget in parent_window.rack_widgets.values():
                try:
                    widget_vials = widget.get_vials_data()
                    for vial in widget_vials:
                        try:
                            existing_indices.add(int(vial.get('vial_index', 0)))
                        except (ValueError, TypeError):
                            pass
                except Exception:
                    pass
        else:
            # Fallback: only check local vials if parent not found
            for vial in self.vial_data_list:
                try:
                    existing_indices.add(int(vial.get('vial_index', 0)))
                except (ValueError, TypeError):
                    pass
        
        # Find first available index starting from 0
        next_index = 0
        while next_index in existing_indices:
            next_index += 1
        return next_index
    
    def get_vials_data(self) -> List[Dict]:
        """Get current vials data for all auxiliary racks."""
        return self.vial_data_list.copy()


from robot_state.plate_inventory_widget import PlateInventoryWidget


class TrackStatusWidget(PlateInventoryWidget):
    """Position inventory editor; preserves parent-window load/save integration."""

    def clear_plates(self):
        """Record that every plate and lid has been taken off the robot (it doesn't move).
        Changes the draft only; the main window's Save writes it."""
        if not self.inventory:
            return
        def clear():
            with self.inventory.edit():
                attached = set(self.inventory.attachments.values())  # lids go with their plates
                for object_id in [o for o in list(self.inventory.objects) if o not in attached]:
                    self.inventory.remove(object_id)
                self.inventory.data["pending_transfer"] = None
        self._guard(clear)

    def selected_plate_id(self):
        """The selected plate (or the plate a selected lid sits on, or the top plate at the
        selected position), or None."""
        if not self.inventory:
            return None
        try:
            object_id = self.selected_object()
        except ValueError:
            contents = self.inventory.contents(self.selected_position())
            object_id = contents[-1] if contents else None
        if object_id is None:
            return None
        if self.inventory.objects.get(object_id, {}).get("kind") == "plate":
            return object_id
        for plate, lid in self.inventory.attachments.items():
            if lid == object_id:
                return plate
        return None

    def show_well_contents(self, contents_file=None):
        """What each well of the selected plate holds, from the stored contents."""
        from experiment_tracking import sample_contents
        plate_id = self.selected_plate_id()
        if plate_id is None:
            QMessageBox.information(self, "Well contents", "Select a plate first.")
            return None
        store = sample_contents.ContentsStore(contents_file or sample_contents.CONTENTS_FILE)
        wells = sorted(((int(cid.rsplit(":", 1)[1]), record) for cid, record in store.records.items()
                        if cid.startswith(plate_id + ":")), key=lambda item: item[0])
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Well contents: {plate_id}")
        dialog.resize(720, 420)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(f"{len(wells)} wells with recorded contents (well numbers as the workflows use them)."))
        table = QTableWidget(len(wells), 3)
        table.setHorizontalHeaderLabels(["Well", "Contents", "Updated"])
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setStretchLastSection(True)
        for row, (index, record) in enumerate(wells):
            for column, value in enumerate([str(index), sample_contents.describe(record), record.get("updated", "")]):
                table.setItem(row, column, QTableWidgetItem(value))
        table.resizeColumnsToContents()
        layout.addWidget(table)
        close = QPushButton("Close")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        self._well_dialog = dialog
        dialog.show()
        return dialog


class RobotStatusWidget(QWidget):
    """Widget for editing robot status YAML file."""
    
    state_saved = Signal()

    def __init__(self, file_path=None, show_load_errors=True):
        super().__init__()
        self.robot_data = {}
        self.robot_file_path = str(file_path) if file_path is not None else os.path.join("robot_state", "robot_status.yaml")
        self.show_load_errors = show_load_errors
        self.state_loaded = False
        self._setup_ui()
        self._load_robot_status()
    
    def _setup_ui(self):
        """Setup the robot status editing UI."""
        layout = QVBoxLayout(self)
        
        # Header
        header_label = QLabel("Robot Status Configuration")
        header_label.setStyleSheet("font-weight: bold; font-size: 14px; padding: 10px;")
        layout.addWidget(header_label)
        
        # Scroll area for the form
        scroll_area = QScrollArea()
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)
        
        # Gripper section
        gripper_group = QGroupBox("Gripper Status")
        gripper_layout = QFormLayout(gripper_group)
        
        self.gripper_status_edit = QLineEdit()
        self.gripper_status_edit.setPlaceholderText("null or status")
        gripper_layout.addRow("Gripper Status:", self.gripper_status_edit)
        
        self.gripper_vial_index_edit = QLineEdit()
        self.gripper_vial_index_edit.setPlaceholderText("null or vial index")
        gripper_layout.addRow("Gripper Vial Index:", self.gripper_vial_index_edit)
        
        scroll_layout.addWidget(gripper_group)
        
        # Pipet section
        pipet_group = QGroupBox("Pipet Status")
        pipet_layout = QFormLayout(pipet_group)
        
        self.held_pipet_type_edit = QLineEdit()
        self.held_pipet_type_edit.setPlaceholderText("null or pipet type")
        pipet_layout.addRow("Held Pipet Type:", self.held_pipet_type_edit)
        
        self.pipet_fluid_vial_index_edit = QLineEdit()
        self.pipet_fluid_vial_index_edit.setPlaceholderText("null or vial index")
        pipet_layout.addRow("Pipet Fluid Vial Index:", self.pipet_fluid_vial_index_edit)
        
        self.pipet_fluid_volume_spin = QDoubleSpinBox()
        self.pipet_fluid_volume_spin.setRange(0.0, 1000.0)
        self.pipet_fluid_volume_spin.setDecimals(1)
        disable_wheel_events(self.pipet_fluid_volume_spin)  # Prevent scroll interference
        pipet_layout.addRow("Pipet Fluid Volume:", self.pipet_fluid_volume_spin)
        
        scroll_layout.addWidget(pipet_group)
        
        # Pipets used section
        pipets_group = QGroupBox("Pipets Used")
        pipets_layout = QFormLayout(pipets_group)
        
        self.large_tip_rack_1_spin = QSpinBox()
        self.large_tip_rack_1_spin.setRange(0, 1000)
        disable_wheel_events(self.large_tip_rack_1_spin)  # Prevent scroll interference
        pipets_layout.addRow("Large Tip Rack 1:", self.large_tip_rack_1_spin)
        
        self.large_tip_rack_2_spin = QSpinBox()
        self.large_tip_rack_2_spin.setRange(0, 1000)
        disable_wheel_events(self.large_tip_rack_2_spin)  # Prevent scroll interference
        pipets_layout.addRow("Large Tip Rack 2:", self.large_tip_rack_2_spin)
        
        self.small_tip_rack_1_spin = QSpinBox()
        self.small_tip_rack_1_spin.setRange(0, 1000)
        disable_wheel_events(self.small_tip_rack_1_spin)  # Prevent scroll interference
        pipets_layout.addRow("Small Tip Rack 1:", self.small_tip_rack_1_spin)
        
        self.small_tip_rack_2_spin = QSpinBox()
        self.small_tip_rack_2_spin.setRange(0, 1000)
        disable_wheel_events(self.small_tip_rack_2_spin)  # Prevent scroll interference
        pipets_layout.addRow("Small Tip Rack 2:", self.small_tip_rack_2_spin)
        
        scroll_layout.addWidget(pipets_group)
        
        scroll_area.setWidget(scroll_widget)
        scroll_area.setWidgetResizable(True)
        layout.addWidget(scroll_area)
        
        # Buttons
        button_layout = QHBoxLayout()
        
        button_layout.addStretch()
        
        layout.addLayout(button_layout)

    # Record-only clears: for after a person has emptied the gripper or tip, or refilled the
    # racks, by hand. They change the form; Save writes them. The robot doesn't move.
    def clear_gripper(self):
        self.gripper_status_edit.setText("")
        self.gripper_vial_index_edit.setText("")

    def clear_pipet_holder(self):
        self.held_pipet_type_edit.setText("")
        self.pipet_fluid_vial_index_edit.setText("")
        self.pipet_fluid_volume_spin.setValue(0.0)
        self.robot_data["pipet_fluid_contents"] = None  # the tip's tracked contents go with it (on Save)

    def refill_pipets(self):
        for spin in (self.large_tip_rack_1_spin, self.large_tip_rack_2_spin,
                     self.small_tip_rack_1_spin, self.small_tip_rack_2_spin):
            spin.setValue(0)

    def _load_robot_status(self):
        """Load robot status from YAML file."""
        self.state_loaded = False
        try:
            with open(self.robot_file_path, 'r') as file:
                self.robot_data = yaml.safe_load(file) or {}
            
            self._populate_form()
            self.state_loaded = True
            return True
            
        except FileNotFoundError:
            if self.show_load_errors:
                QMessageBox.warning(self, "File Not Found",
                              f"Robot status file not found: {self.robot_file_path}")
        except Exception as e:
            if self.show_load_errors:
                QMessageBox.critical(self, "Error", f"Failed to load robot status: {str(e)}")
        return False
    
    def _populate_form(self):
        """Populate form with loaded data."""
        # Gripper status
        gripper_status = self.robot_data.get('gripper_status')
        self.gripper_status_edit.setText(str(gripper_status) if gripper_status is not None else "")
        
        gripper_vial_index = self.robot_data.get('gripper_vial_index')
        self.gripper_vial_index_edit.setText(str(gripper_vial_index) if gripper_vial_index is not None else "")
        
        # Pipet status
        held_pipet_type = self.robot_data.get('held_pipet_type')
        self.held_pipet_type_edit.setText(str(held_pipet_type) if held_pipet_type is not None else "")
        
        pipet_fluid_vial_index = self.robot_data.get('pipet_fluid_vial_index')
        self.pipet_fluid_vial_index_edit.setText(str(pipet_fluid_vial_index) if pipet_fluid_vial_index is not None else "")
        
        self.pipet_fluid_volume_spin.setValue(self.robot_data.get('pipet_fluid_volume', 0.0))
        
        # Pipets used
        pipets_used = self.robot_data.get('pipets_used', {})
        self.large_tip_rack_1_spin.setValue(pipets_used.get('large_tip_rack_1', 0))
        self.large_tip_rack_2_spin.setValue(pipets_used.get('large_tip_rack_2', 0))
        self.small_tip_rack_1_spin.setValue(pipets_used.get('small_tip_rack_1', 0))
        self.small_tip_rack_2_spin.setValue(pipets_used.get('small_tip_rack_2', 0))
    
    def _save_robot_status(self, silent=False):
        """Save robot status to YAML file."""
        try:
            # Helper function to parse nullable fields
            def parse_nullable_field(text):
                text = text.strip()
                if text == "" or text.lower() == "null":
                    return None
                try:
                    return int(text)
                except ValueError:
                    return text
            
            # Update data from form
            self.robot_data.update({
                'gripper_status': parse_nullable_field(self.gripper_status_edit.text()),
                'gripper_vial_index': parse_nullable_field(self.gripper_vial_index_edit.text()),
                'held_pipet_type': parse_nullable_field(self.held_pipet_type_edit.text()),
                'pipet_fluid_vial_index': parse_nullable_field(self.pipet_fluid_vial_index_edit.text()),
                'pipet_fluid_volume': self.pipet_fluid_volume_spin.value(),
                'pipets_used': {
                    'large_tip_rack_1': self.large_tip_rack_1_spin.value(),
                    'large_tip_rack_2': self.large_tip_rack_2_spin.value(),
                    'small_tip_rack_1': self.small_tip_rack_1_spin.value(),
                    'small_tip_rack_2': self.small_tip_rack_2_spin.value()
                }
            })
            
            # Save to file
            with open(self.robot_file_path, 'w') as file:
                yaml.dump(self.robot_data, file, default_flow_style=False)
            self.state_saved.emit()
            
            if not silent:
                QMessageBox.information(self, "Success", "Robot status saved successfully!")
            return True
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save robot status: {str(e)}")
            return False


class ConfigEditor(QWidget):
    """Widget for editing workflow configuration YAML files."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.config_file = None
        self.config_data = {}
        self.config_widgets = {}  # key -> widget mapping
        self.config_source = None
        self.workflow_name = None
        self._setup_ui()
    
    def _setup_ui(self):
        """Set up the configuration editor interface."""
        layout = QVBoxLayout(self)
        
        # Header
        header_layout = QHBoxLayout()
        self.config_info_label = QLabel("No configuration loaded")
        self.config_info_label.setStyleSheet("font-weight: bold; padding: 5px;")
        header_layout.addWidget(self.config_info_label)
        
        header_layout.addStretch()
        self.load_preset_button = QPushButton("Load Preset")
        self.load_preset_button.setToolTip("Replace this Setup draft with a configuration preset")
        self.load_preset_button.clicked.connect(self._load_preset)
        header_layout.addWidget(self.load_preset_button)
        self.save_disk_button = QPushButton("Save to Disk")
        self.save_disk_button.setToolTip("Save workflow configuration only; other queued rows are unchanged")
        self.save_disk_button.clicked.connect(self._save_to_disk)
        header_layout.addWidget(self.save_disk_button)
        self.load_preset_button.hide()
        self.save_disk_button.hide()
        
        layout.addLayout(header_layout)
        
        # Scrollable config area
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        self.config_widget = QWidget()
        self.config_layout = QVBoxLayout(self.config_widget)
        scroll_area.setWidget(self.config_widget)
        
        layout.addWidget(scroll_area)
        
        # Status
        self.config_status_label = QLabel("Ready to load configuration")
        self.config_status_label.setStyleSheet("padding: 5px; background: #f0f0f0;")
        layout.addWidget(self.config_status_label)
    
    def load_workflow_config(self, workflow_name, config_file=None):
        """Load configuration for the specified workflow."""
        if not ConfigManager:
            self.config_status_label.setText("ConfigManager not available")
            return False
        
        try:
            if config_file is None:
                config_file = os.path.join("workflow_configs", f"{workflow_name}.yaml")
            self.config_file = config_file
            
            if os.path.exists(config_file):
                with open(config_file, 'r') as f:
                    self.config_data = yaml.safe_load(f) or {}
                self.config_info_label.setText(f"Config: {workflow_name}.yaml")
                self.config_status_label.setText(f"Loaded {len(self.config_data)} configuration items")
            else:
                self.config_data = {}
                self.config_info_label.setText(f"Config: {workflow_name}.yaml (not found)")
                self.config_status_label.setText("Configuration file not found - will be created on save")
            
            self._populate_config_editor()
            # Config changed - could add visual indicator here if needed
            pass
            return True
            
        except Exception as e:
            self.config_status_label.setText(f"Error loading config: {str(e)}")
            return False
    
    def _populate_config_editor(self):
        """Populate the configuration editor with current config values."""
        # Clear existing widgets
        for i in reversed(range(self.config_layout.count())):
            child = self.config_layout.itemAt(i).widget()
            if child:
                child.setParent(None)
        
        self.config_widgets.clear()
        
        if not self.config_data:
            no_config_label = QLabel("No configuration data available")
            no_config_label.setStyleSheet("color: gray; font-style: italic; padding: 20px;")
            self.config_layout.addWidget(no_config_label)
            return
        
        # Create form for each config item
        for key, value in self.config_data.items():
            if key.startswith('_'):  # Skip internal keys like _USE_FILE_ONLY
                continue
                
            group_box = QGroupBox(key)
            group_layout = QFormLayout(group_box)
            
            # Create appropriate widget based on value type
            widget = self._create_config_widget(key, value)
            if widget:
                self.config_widgets[key] = widget
                group_layout.addRow("Value:", widget)
                
                # Add type info
                type_label = QLabel(f"Type: {type(value).__name__}")
                type_label.setStyleSheet("color: gray; font-size: 10px;")
                group_layout.addRow("Type:", type_label)
            
            self.config_layout.addWidget(group_box)
        
        self.config_layout.addStretch()
    
    def _create_config_widget(self, key, value):
        """Create appropriate widget for config value based on its type."""
        if isinstance(value, bool):
            widget = QCheckBox()
            widget.setChecked(value)
            return widget
        
        elif isinstance(value, int):
            widget = QSpinBox()
            widget.setRange(-999999, 999999)
            disable_wheel_events(widget)  # Prevent scroll interference
            widget.setValue(value)
            return widget
        
        elif isinstance(value, float):
            widget = QDoubleSpinBox()
            widget.setRange(-999999.0, 999999.0)
            widget.setDecimals(6)
            disable_wheel_events(widget)  # Prevent scroll interference
            widget.setValue(value)
            return widget
        
        elif isinstance(value, str):
            widget = QLineEdit()
            widget.setText(value)
            return widget
        
        elif isinstance(value, list):
            # For lists, show as comma-separated text
            widget = QLineEdit()
            if all(isinstance(item, str) for item in value):
                widget.setText(", ".join(value))
            else:
                # YAML flow text (null, not None) so _save_config's yaml.safe_load restores the types.
                widget.setText(yaml.safe_dump(value, default_flow_style=True, sort_keys=False,
                                               width=float("inf")).strip())
            widget.setToolTip("List items (comma-separated for strings)")
            return widget
        
        elif isinstance(value, dict):
            # For complex dicts, show as read-only YAML text
            widget = QTextEdit()
            widget.setPlainText(yaml.dump(value, default_flow_style=False))
            widget.setMaximumHeight(200)
            widget.setToolTip("Complex dictionary - edit as YAML")
            return widget
        
        else:
            # Fallback - show as text
            widget = QLineEdit()
            widget.setText(str(value))
            return widget
    
    def _save_config(self, silent=False):
        """Save current configuration values to file."""
        if not self.config_file:
            return False
        
        try:
            # Update config_data with current widget values
            for key, widget in self.config_widgets.items():
                original_value = self.config_data.get(key)
                
                if isinstance(widget, QCheckBox):
                    self.config_data[key] = widget.isChecked()
                elif isinstance(widget, QSpinBox):
                    self.config_data[key] = widget.value()
                elif isinstance(widget, QDoubleSpinBox):
                    self.config_data[key] = widget.value()
                elif isinstance(widget, QLineEdit):
                    text = widget.text()
                    if isinstance(original_value, list) and isinstance(original_value[0] if original_value else "", str):
                        # Parse comma-separated list
                        self.config_data[key] = [item.strip() for item in text.split(',') if item.strip()]
                    elif isinstance(original_value, str):
                        self.config_data[key] = text
                    elif original_value is None and text.strip() in ("None", "null", "~", ""):
                        self.config_data[key] = None
                    else:
                        # Non-string originals (numeric lists, etc.) were displayed via
                        # str()/repr(); parse back through YAML to restore the real type.
                        try:
                            self.config_data[key] = yaml.safe_load(text)
                        except yaml.YAMLError as e:
                            QMessageBox.warning(self, "YAML Error", f"Invalid value for {key}: {e}")
                            return False
                elif isinstance(widget, QTextEdit):
                    # Parse YAML text for complex structures
                    try:
                        yaml_text = widget.toPlainText()
                        self.config_data[key] = yaml.safe_load(yaml_text)
                    except yaml.YAMLError as e:
                        QMessageBox.warning(self, "YAML Error", f"Invalid YAML for {key}: {e}")
                        return False

            # Ensure directory exists
            os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
            
            # Save to file
            with open(self.config_file, 'w') as f:
                # Write header
                f.write("# Workflow Configuration File\n")
                f.write(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# Workflow: {Path(self.config_file).stem}\n")
                f.write("#\n")
                f.write("# Edit this file to customize workflow behavior.\n")
                f.write("# Changes will be loaded automatically on next run.\n")
                f.write("#\n\n")
                
                # Write config data
                yaml.dump(self.config_data, f, default_flow_style=False, sort_keys=False, indent=2)
            
            self.config_status_label.setText(f"Config saved successfully at {datetime.now().strftime('%H:%M:%S')}")
            if not silent:
                QMessageBox.information(self, "Success", "Configuration saved successfully!")
            return True
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save configuration: {str(e)}")
            self.config_status_label.setText(f"Save failed: {str(e)}")
            return False
    
    def _reload_config(self):
        """Reload configuration from file."""
        if not self.config_file:
            return
        
        reply = QMessageBox.question(
            self, "Reload Config", 
            "Reload configuration from file? Any unsaved changes will be lost.",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            workflow_name = Path(self.config_file).stem
            self.load_workflow_config(workflow_name, self.config_file)

    def enable_row_owned(self, workflow_name, config_source):
        self.workflow_name = workflow_name
        self.config_source = str(config_source) if config_source is not None else None
        self.config_info_label.setText(f"Configuration: {workflow_name}")
        self.load_preset_button.show()
        self.save_disk_button.show()

    def _load_preset(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Preset", self.config_source or str(Path("workflow_configs").resolve()),
            "YAML files (*.yaml *.yml)"
        )
        if not path:
            return
        if QMessageBox.question(
            self, "Replace Configuration?", "Replace the current configuration draft?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return
        draft = self.config_file
        try:
            config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("Workflow config must be a YAML mapping.")
            if not self.load_workflow_config(self.workflow_name, path):
                raise ValueError(f"Could not load preset: {path}")
            self.config_source = str(Path(path).resolve())
            self.config_info_label.setText(f"Configuration: {self.workflow_name}")
        except (OSError, ValueError, yaml.YAMLError) as error:
            QMessageBox.warning(self, "Cannot Load Preset", str(error))
        finally:
            self.config_file = draft

    def _save_to_disk(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Configuration to Disk", self.config_source or str(Path("workflow_configs").resolve()),
            "YAML files (*.yaml *.yml)", options=QFileDialog.DontConfirmOverwrite,
        )
        if not path:
            return
        target = Path(path)
        if not target.suffix:
            target = target.with_suffix(".yaml")
        if target.exists() and QMessageBox.question(
            self, "Overwrite Configuration?", f"Replace {target}?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return
        if not self._save_config(silent=True):
            return
        try:
            target.write_text(yaml.safe_dump(self.config_data, sort_keys=False), encoding="utf-8")
            self.config_source = str(target.resolve())
            self.config_status_label.setText(f"Configuration saved to {target.name}")
        except (OSError, yaml.YAMLError) as error:
            QMessageBox.warning(self, "Cannot Save Configuration", str(error))


class VialManagerMainWindow(QMainWindow):
    """Main window for visual vial management."""

    preparation_finished = Signal(bool)
    
    def __init__(self, preparation_mode=False, include_shared_state=True):
        super().__init__()
        self.include_shared_state = include_shared_state
        self.track_status_widget = None
        self.robot_status_widget = None
        self._preparation_mode = preparation_mode
        self._preparation_saved = False
        self._preparation_baseline = None
        self._row_owned = False
        self.setWindowTitle("Visual Vial Manager")
        self.setGeometry(100, 100, 1500, 1000)  # 25% larger than 1200x800
        
        self.status_file_path = None
        self.original_vials_data = []
        self.rack_widgets = {}  # location_name -> VialRackWidget
        self._layout_readonly = False
        self._drag_owner = uuid4().hex
        self._active_drag = False
        self._layout_refresh_pending = False
        self._drag_tab_index = -1
        self._drag_tab_timer = QTimer(self)
        self._drag_tab_timer.setSingleShot(True)
        self._drag_tab_timer.setInterval(450)
        self._drag_tab_timer.timeout.connect(self._switch_drag_tab)
        with (Path(__file__).resolve().parent / "robot_state" / "vial_positions.yaml").open(
                encoding="utf-8") as stream:
            self.vial_areas = yaml.safe_load(stream)
        if not isinstance(self.vial_areas, dict) or not self.vial_areas:
            raise ValueError("Vial rack definitions are missing or invalid.")
        for location, area in self.vial_areas.items():
            if type(area['rack_present']) is not bool:
                raise ValueError(f"rack_present must be true or false: {location}")
            rows = area['grid_params']['num_rows']
            columns = area['grid_params']['num_cols']
            capacity = area['rack_size']
            if (any(type(value) is not int or value <= 0 for value in (rows, columns, capacity))
                    or capacity > rows * columns):
                raise ValueError(f"Invalid grid dimensions for {location}.")
        
        # Workflow mode attributes
        self._workflow_mode = False
        self._workflow_continue = True
        self._lash_e_instance = None
        
        self._setup_ui()
        self._setup_menu_bar()
        self._setup_status_bar()
        
        # Load default file if provided via command line
        if not self._preparation_mode and len(sys.argv) > 1:
            self.load_status_file(sys.argv[1])
    
    def _setup_ui(self):
        """Set up the user interface."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        layout = QVBoxLayout(central_widget)
        
        # File info label
        self.file_info_label = QLabel("No file loaded")
        self.file_info_label.setStyleSheet("font-weight: bold; padding: 5px;")
        layout.addWidget(self.file_info_label)
        
        # Tab widget for different racks/locations
        self.tab_widget = QTabWidget()
        self.tab_widget.tabBar().setAcceptDrops(True)
        self.tab_widget.tabBar().installEventFilter(self)
        layout.addWidget(self.tab_widget)
        
        # Button bar
        button_layout = QHBoxLayout()
        
        self.load_button = QPushButton("Load Status File")
        self.load_button.clicked.connect(self._load_file_dialog)
        button_layout.addWidget(self.load_button)
        
        self.reload_button = QPushButton("🔄 Reload All")
        self.reload_button.clicked.connect(self._reload_all)
        self.reload_button.setEnabled(False)
        button_layout.addWidget(self.reload_button)
        
        self.save_all_button = QPushButton("💾 Save All")
        self.save_all_button.clicked.connect(self._save_all)
        self.save_all_button.setStyleSheet(
            "QPushButton { background-color: #FF6B35; color: white; font-weight: bold; padding: 8px 16px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #E55A2B; }"
        )
        button_layout.addWidget(self.save_all_button)
        
        self.return_home_button = QPushButton("🏠 Return All Home")
        self.return_home_button.clicked.connect(self._return_all_home)
        self.return_home_button.setStyleSheet(
            "QPushButton { background-color: #2196F3; color: white; font-weight: bold; padding: 8px 16px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #1976D2; }"
        )
        self.return_home_button.setToolTip("Reset all vials' current locations to their home locations (digital only)")
        button_layout.addWidget(self.return_home_button)

        button_layout.addStretch()
        
        # Workflow control buttons (hidden by default)
        self.run_workflow_button = QPushButton("🚀 Run Workflow")
        self.run_workflow_button.clicked.connect(self._run_workflow)
        self.run_workflow_button.setStyleSheet(
            "QPushButton { background-color: #4CAF50; color: white; font-weight: bold; padding: 8px 16px; }"
            "QPushButton:hover { background-color: #45a049; }"
        )
        self.run_workflow_button.hide()  # Hidden by default
        button_layout.addWidget(self.run_workflow_button)
        
        self.abort_workflow_button = QPushButton("❌ Abort Workflow")
        self.abort_workflow_button.clicked.connect(self._abort_workflow)
        self.abort_workflow_button.setStyleSheet(
            "QPushButton { background-color: #f44336; color: white; font-weight: bold; padding: 8px 16px; }"
            "QPushButton:hover { background-color: #da190b; }"
        )
        self.abort_workflow_button.hide()  # Hidden by default
        button_layout.addWidget(self.abort_workflow_button)

        if self._preparation_mode:
            self.load_button.hide()
            self.save_return_button = QPushButton("Save and Return")
            self.save_return_button.clicked.connect(self._save_and_return)
            button_layout.addWidget(self.save_return_button)
            self.close_setup_button = QPushButton("Close")
            self.close_setup_button.clicked.connect(self.close)
            button_layout.addWidget(self.close_setup_button)
        
        # Stats label
        self.stats_label = QLabel("No vials loaded")
        button_layout.addWidget(self.stats_label)
        
        layout.addLayout(button_layout)

    def _setup_menu_bar(self):
        """Set up menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        if not self._workflow_mode and not self._preparation_mode:
            # Standard mode - include Load Status File
            load_action = QAction("&Load Status File...", self)
            load_action.setShortcut("Ctrl+O")
            load_action.triggered.connect(self._load_file_dialog)
            file_menu.addAction(load_action)
        
        save_action = QAction("&Save Changes", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self._save_all if self._preparation_mode else self._save_file)
        file_menu.addAction(save_action)
        
        reload_action = QAction("&Reload from File", self)
        reload_action.setShortcut("Ctrl+R")
        reload_action.triggered.connect(self._reload_file)
        file_menu.addAction(reload_action)
        
        if self._workflow_mode:
            # Workflow mode - add workflow controls
            file_menu.addSeparator()
            
            run_action = QAction("&Run Workflow", self)
            run_action.setShortcut("Ctrl+G")
            run_action.triggered.connect(self._run_workflow)
            file_menu.addAction(run_action)
            
            abort_action = QAction("&Abort Workflow", self)
            abort_action.setShortcut("Ctrl+Q")
            abort_action.triggered.connect(self._abort_workflow)
            file_menu.addAction(abort_action)
        else:
            # Standard mode - include Exit
            file_menu.addSeparator()
            
            exit_action = QAction("E&xit", self)
            exit_action.setShortcut("Ctrl+Q")
            exit_action.triggered.connect(self.close)
            file_menu.addAction(exit_action)
    
    def _setup_status_bar(self):
        """Set up status bar."""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready - Load a vial status file to begin")
    
    def load_status_file(self, file_path: str) -> bool:
        """Load vials from CSV status file."""
        try:
            original_fieldnames, vials_data = read_vial_csv(file_path)
            
            if not vials_data:
                QMessageBox.warning(self, "Empty File", "No vial data found in file.")
                return False
            
            self.original_vials_data = vials_data.copy()
            self.original_fieldnames = original_fieldnames  # Store field order
            self.status_file_path = file_path
            
            self._populate_racks(vials_data)
            self._update_ui_state()
            
            # Update log vials widget if it exists
            if hasattr(self, 'log_vials_widget'):
                current_vial_names = [v.get('vial_name', '') for v in vials_data if v.get('vial_name')]
                self.log_vials_widget.update_csv_vials(current_vial_names)
            
            return True
            
        except Exception as e:
            QMessageBox.critical(self, "Error Loading File", 
                               f"Failed to load {file_path}:\n{str(e)}")
            return False
    
    def _populate_racks(self, vials_data: List[Dict]):
        """Populate rack widgets with vial data."""
        # Preserve config editor if it exists
        config_editor = None
        if hasattr(self, 'config_editor') and self.config_editor:
            config_editor = self.config_editor
        
        # Clear existing tabs
        self.tab_widget.clear()
        self.rack_widgets.clear()
        
        # Group vials by location
        locations = {name for name, area in self.vial_areas.items() if area['rack_present']}
        
        # Create special combined view for auxiliary locations
        aux_locations = {'large_vial_rack', 'photoreactor_array', 'clamp'}
        
        # First add main_8mL_rack tab with log vials display (always show, even if empty)
        main_locations = {loc for loc in locations if '8mL' in loc or 'main' in loc}
        # Always show the main rack tab using a default name if no vials exist yet
        first_main_processed = False
        for location in sorted(main_locations):
            if location and location != 'unknown':
                if not first_main_processed:
                    # Create horizontal layout for rack + log vials (first main tab only)
                    main_tab_widget = QWidget()
                    main_tab_layout = QHBoxLayout(main_tab_widget)
                    
                    # Add the rack widget to the left
                    rack_widget = VialRackWidget(location, area=self.vial_areas[location])
                    rack_widget.vial_edited.connect(self._on_vial_edited)
                    rack_widget.vial_added.connect(self._on_vial_edited)  # Handle new vials
                    rack_widget.add_vials(vials_data)
                    main_tab_layout.addWidget(rack_widget)
                    
                    # Add log vials widget to the right - narrow sidebar
                    self.log_vials_widget = LogVialsWidget()
                    self.log_vials_widget.setMaximumWidth(130)  # Keep it narrow
                    main_tab_layout.addWidget(self.log_vials_widget)
                    
                    # CRITICAL: Actually call the update method!
                    print("[DEBUG] About to call update_log_vials()")
                    self.log_vials_widget.update_log_vials()
                    print("[DEBUG] Called update_log_vials()")
                    
                    # Update with current CSV vials
                    current_vial_names = [v.get('vial_name', '') for v in vials_data if v.get('vial_name')]
                    self.log_vials_widget.update_csv_vials(current_vial_names)
                    print(f"[DEBUG] CSV vials loaded: {current_vial_names}")
                    
                    main_tab_widget.setProperty('vialLayoutTab', True)
                    self.tab_widget.addTab(main_tab_widget, location)
                    self.rack_widgets[location] = rack_widget
                    first_main_processed = True
                else:
                    # Regular rack widget for additional main locations
                    rack_widget = VialRackWidget(location, area=self.vial_areas[location])
                    rack_widget.vial_edited.connect(self._on_vial_edited)
                    rack_widget.vial_added.connect(self._on_vial_edited)  # Handle new vials
                    
                    rack_widget.setProperty('vialLayoutTab', True)
                    self.tab_widget.addTab(rack_widget, location)
                    self.rack_widgets[location] = rack_widget
                    rack_widget.add_vials(vials_data)
        
        # Then add auxiliary racks tab (always show, even if empty)        
        # Create combined auxiliary rack widget
        combined_widget = CombinedRackWidget(areas=self.vial_areas)
        combined_widget.setProperty('vialLayoutTab', True)
        combined_widget.vial_edited.connect(self._on_vial_edited)
        self.tab_widget.addTab(combined_widget, "Auxiliary Racks")
        self.rack_widgets['_combined_aux'] = combined_widget
        combined_widget.add_vials(vials_data)
        
        # Finally add other location tabs (excluding auxiliary and main ones)
        other_locations = {loc for loc in locations if loc and loc != 'unknown' and loc not in aux_locations and '8mL' not in loc and 'main' not in loc}
        for location in sorted(other_locations):
            rack_widget = VialRackWidget(location, area=self.vial_areas[location])
            rack_widget.vial_edited.connect(self._on_vial_edited)
            rack_widget.vial_added.connect(self._on_vial_edited)  # Handle new vials
            
            rack_widget.setProperty('vialLayoutTab', True)
            self.tab_widget.addTab(rack_widget, location)
            self.rack_widgets[location] = rack_widget
            rack_widget.add_vials(vials_data)
        
        # Add YAML editing tabs
        self._add_yaml_tabs()
        
        # Re-add config editor if it was previously present
        if config_editor:
            self.config_editor = config_editor
            self.tab_widget.addTab(self.config_editor, "Workflow Config")
    
    def _on_vial_edited(self, updated_vial_data: Dict):
        """Handle vial edit from any rack."""
        if not updated_vial_data.get('_remove'):
            candidate = [vial.copy() for vial in self.original_vials_data]
            matches = [vial for vial in candidate
                       if str(vial['vial_index']) == str(updated_vial_data['vial_index'])]
            if len(matches) > 1:
                QMessageBox.warning(self, "Invalid Vial Edit", "Vial identity is ambiguous.")
                self._reload_all_widgets()
                return
            if matches:
                matches[0].update(updated_vial_data)
            else:
                candidate.append(updated_vial_data.copy())
            try:
                self._validate_vial_positions(candidate)
            except (ValueError, KeyError, TypeError) as error:
                QMessageBox.warning(self, "Invalid Vial Edit", str(error))
                self._reload_all_widgets()
                return
        # Handle removal or addition/edit
        vial_index = updated_vial_data.get('vial_index')
        
        if updated_vial_data.get('_remove'):
            # PRECISE DELETE - only remove exact matches
            vial_name_to_remove = updated_vial_data.get('vial_name', '')
            vial_index_to_remove = str(updated_vial_data.get('vial_index', ''))
            
            if vial_index_to_remove and vial_name_to_remove:
                print(f"DELETING: '{vial_name_to_remove}' (index: {vial_index_to_remove})")
                
                # Remove from master data list - must match BOTH name AND index
                original_count = len(self.original_vials_data)
                self.original_vials_data = [v for v in self.original_vials_data 
                                          if not (str(v.get('vial_index', '')) == vial_index_to_remove 
                                                 and v.get('vial_name', '') == vial_name_to_remove)]
                print(f"Removed {original_count - len(self.original_vials_data)} from master list")
                
                # CRITICAL: Also remove from ALL widget data lists to prevent ghost copies
                for widget_name, rack_widget in self.rack_widgets.items():
                    if hasattr(rack_widget, 'vial_data_list'):
                        before_count = len(rack_widget.vial_data_list)
                        rack_widget.vial_data_list = [v for v in rack_widget.vial_data_list 
                                                    if not (str(v.get('vial_index', '')) == vial_index_to_remove 
                                                           and v.get('vial_name', '') == vial_name_to_remove)]
                        after_count = len(rack_widget.vial_data_list)
                        if before_count != after_count:
                            print(f"Cleaned {before_count - after_count} ghost vials from {widget_name}")
                
            # Update log vials widget after removal
            if hasattr(self, 'log_vials_widget'):
                current_vial_names = [v.get('vial_name', '') for v in self.original_vials_data if v.get('vial_name')]
                self.log_vials_widget.update_csv_vials(current_vial_names)
                
            self.status_bar.showMessage("Vial removed - remember to save changes")
        else:
            # Handle vial edit or addition
            if vial_index is not None:
                # Check if this is a new vial or existing one
                existing_vial_found = False
                for i, vial in enumerate(self.original_vials_data):
                    if str(vial.get('vial_index', '')) == str(vial_index):
                        # Update existing vial (remove _remove flag)
                        clean_data = {k: v for k, v in updated_vial_data.items() if k != '_remove'}
                        self.original_vials_data[i].update(clean_data)
                        existing_vial_found = True
                        break
                
                if not existing_vial_found:
                    # Add new vial (remove _remove flag)
                    clean_data = {k: v for k, v in updated_vial_data.items() if k != '_remove'}
                    self.original_vials_data.append(clean_data)
            
            # Update log vials widget if it exists
            if hasattr(self, 'log_vials_widget'):
                current_vial_names = [v.get('vial_name', '') for v in self.original_vials_data if v.get('vial_name')]
                self.log_vials_widget.update_csv_vials(current_vial_names)
            
            self.status_bar.showMessage("Vial data modified - remember to save changes")
        
        self._reload_all_widgets()
        self._update_ui_state()

    def _validate_vial_positions(self, records):
        occupied = set()
        identities = set()
        for vial in records:
            identity = str(vial['vial_index'])
            if not identity.strip() or identity in identities:
                raise ValueError(f"Missing or duplicate vial identity: {identity!r}")
            identities.add(identity)
            for location_key, index_key in (("location", "location_index"),
                                            ("home_location", "home_location_index")):
                if location_key == "home_location" and not vial.get(location_key):
                    continue
                location = vial[location_key]
                if location not in self.vial_areas:
                    raise ValueError(f"Unknown location: {location!r}")
                if not self.vial_areas[location]['rack_present']:
                    raise ValueError(f"Rack is not present on the deck: {location}")
                try:
                    number = Decimal(str(vial[index_key]))
                except InvalidOperation as error:
                    raise ValueError(f"Invalid {index_key}: {vial[index_key]!r}") from error
                if not number.is_finite() or number != number.to_integral_value():
                    raise ValueError(f"{index_key} must be an integer.")
                index = int(number)
                if not 0 <= index < self.vial_areas[location]['rack_size']:
                    raise ValueError(f"Slot {index} is outside {location}.")
                if location_key == "location":
                    address = (location, index)
                    if address in occupied:
                        raise ValueError(f"Slot {location}[{index}] is occupied by more than one vial.")
                    occupied.add(address)

    def _move_vial(self, vial_index, location, index, refresh=True):
        if self._layout_readonly or self.status_file_path is None:
            return False
        try:
            self._validate_vial_positions(self.original_vials_data)
            number = Decimal(str(index))
            if not number.is_finite() or number != number.to_integral_value():
                raise ValueError("Destination index must be an integer.")
            index = int(number)
            if (location not in self.vial_areas or not self.vial_areas[location]['rack_present']
                    or not 0 <= index < self.vial_areas[location]['rack_size']):
                raise ValueError(f"Invalid destination: {location}[{index}]")
            candidate = [vial.copy() for vial in self.original_vials_data]
            matches = [vial for vial in candidate if str(vial['vial_index']) == str(vial_index)]
            if len(matches) != 1:
                raise ValueError("The source vial is missing or ambiguous.")
            source = matches[0]
            source_address = (source['location'], int(Decimal(str(source['location_index']))))
            if source_address == (location, index):
                return True
            destinations = [vial for vial in candidate if vial['location'] == location
                            and Decimal(str(vial['location_index'])) == index]
            if len(destinations) > 1:
                raise ValueError("The destination contains multiple vials.")
            if destinations:
                destinations[0].update(location=source_address[0], location_index=source_address[1],
                                       home_location=source_address[0], home_location_index=source_address[1])
            source.update(location=location, location_index=index,
                          home_location=location, home_location_index=index)
            self._validate_vial_positions(candidate)
        except (ValueError, KeyError, TypeError, InvalidOperation) as error:
            QMessageBox.warning(self, "Cannot Move Vial", str(error))
            return False
        self.original_vials_data = candidate
        self._layout_refresh_pending = True
        self._update_ui_state()
        self.status_bar.showMessage("Vials swapped - remember to save changes" if destinations else
                                    "Vial moved - remember to save changes")
        if refresh:
            self._refresh_after_drop()
        return True

    def _refresh_after_drop(self):
        if self._layout_refresh_pending and not self._active_drag:
            self._layout_refresh_pending = False
            self._reload_all_widgets()

    def _switch_drag_tab(self):
        if self._active_drag and self._drag_tab_index >= 0:
            self.tab_widget.setCurrentIndex(self._drag_tab_index)

    def eventFilter(self, watched, event):
        if watched is self.tab_widget.tabBar():
            if event.type() in (QEvent.DragEnter, QEvent.DragMove):
                index = watched.tabAt(event.position().toPoint())
                page = self.tab_widget.widget(index)
                if (self._active_drag and not self._layout_readonly and
                        event.mimeData().hasFormat(VIAL_MOVE_MIME) and page is not None and
                        page.property('vialLayoutTab')):
                    if index != self._drag_tab_index:
                        self._drag_tab_index = index
                        self._drag_tab_timer.start()
                    event.setDropAction(Qt.MoveAction)
                    event.accept()
                else:
                    self._drag_tab_timer.stop()
                    self._drag_tab_index = -1
                    event.ignore()
                return True
            if event.type() in (QEvent.DragLeave, QEvent.Drop):
                self._drag_tab_timer.stop()
                self._drag_tab_index = -1
                event.ignore()
                return True
        return super().eventFilter(watched, event)

    def _add_yaml_tabs(self):
        """Add YAML editing tabs for track and robot status."""
        if not self.include_shared_state:
            return
        # Track status tab
        self.track_status_widget = TrackStatusWidget()
        self.tab_widget.addTab(self.track_status_widget, "Track Status")
        
        # Robot status tab
        self.robot_status_widget = RobotStatusWidget()
        self.tab_widget.addTab(self.robot_status_widget, "Robot Status")
        if self._preparation_mode:
            self._prepare_shared_status_tabs()
    
    def _setup_workflow_mode(self, vial_file_path, lash_e_instance, workflow_name=None):
        """Configure GUI for workflow mode with optional config editing."""
        self._workflow_mode = True
        self._lash_e_instance = lash_e_instance
        
        # Handle vial file loading
        if vial_file_path is None:
            # No vial file - show blank, uneditable interface
            self.status_file_path = None
            self.original_vials_data = []
            self.file_info_label.setText("No vial file specified - interface is read-only")
            self._set_interface_readonly(True)
        else:
            # Vial file specified - try to load or create
            if os.path.exists(vial_file_path):
                # File exists - load it
                self.load_status_file(vial_file_path)
            else:
                # File doesn't exist - create empty file for user to populate
                self.status_file_path = vial_file_path
                self.original_vials_data = []
                self.file_info_label.setText(f"File: {os.path.basename(vial_file_path)} (will be created)")
                
                # Create empty CSV file with headers
                try:
                    with open(vial_file_path, 'w', newline='', encoding='utf-8') as csvfile:
                        writer = csv.writer(csvfile)
                        writer.writerow(['vial_index', 'vial_name', 'location', 'location_index', 
                                       'vial_volume', 'capped', 'cap_type', 'vial_type', 
                                       'home_location', 'home_location_index', 'notes'])
                    self._lash_e_instance.logger.info(f"Created empty vial status file: {vial_file_path}")
                except Exception as e:
                    QMessageBox.warning(self, "File Creation Error", 
                                      f"Could not create vial file: {e}")
        
        # Populate the interface
        self._populate_racks(self.original_vials_data)
        
        # Update button visibility for workflow mode
        self._update_button_visibility()
        
        # Update status message
        if self._workflow_mode:
            self.status_bar.showMessage("Workflow Mode: Review robot status, then Run or Abort workflow")
        
        # Add config editor tab if workflow name is provided
        if workflow_name and ConfigManager:
            self.config_editor = ConfigEditor()
            self.tab_widget.addTab(self.config_editor, "Workflow Config")
            
            # Load the workflow config
            config_loaded = self.config_editor.load_workflow_config(workflow_name)
            if config_loaded:
                self._lash_e_instance.logger.info(f"Config editor loaded for workflow: {workflow_name}")
            else:
                self._lash_e_instance.logger.warning(f"Failed to load config for workflow: {workflow_name}")
        elif workflow_name:
            self._lash_e_instance.logger.warning("ConfigManager not available - config editing disabled")
        else:
            self._lash_e_instance.logger.info("No workflow name provided - config editing not available")

    def setup_preparation(self, vial_file_path, workflow_name, config_file, *, config_source=None, row_owned=False):
        if not self._preparation_mode:
            raise RuntimeError("Preparation mode must be requested when constructing the window.")
        if not Path(config_file).is_file():
            raise FileNotFoundError(config_file)
        self._row_owned = row_owned
        if row_owned:
            self.include_shared_state = False
            for attribute in ("track_status_widget", "robot_status_widget"):
                widget = getattr(self, attribute, None)
                if widget is not None:
                    self.tab_widget.removeTab(self.tab_widget.indexOf(widget))
                    widget.deleteLater()
                    setattr(self, attribute, None)
        if vial_file_path is None:
            self.status_file_path = None
            self.original_vials_data = []
            self._populate_racks([])
            self._update_ui_state()
            self.file_info_label.setText("No vial tracking for this workflow")
        elif not self.load_status_file(str(vial_file_path)):
            raise ValueError(f"Could not load vial file: {vial_file_path}")
        self.config_editor = ConfigEditor()
        if not self.config_editor.load_workflow_config(workflow_name, str(config_file)):
            raise ValueError(f"Could not load workflow config: {config_file}")
        self.tab_widget.addTab(self.config_editor, "Workflow Config")
        if row_owned:
            self.config_editor.enable_row_owned(workflow_name, config_source)
            self.save_all_button.hide()
            self.close_setup_button.setText("Cancel")
            self.close_setup_button.setToolTip("Discard the configuration draft and return")
            self.save_return_button.setToolTip("Apply configuration to this row and save its vial file")
        self.setWindowTitle(f"Workflow Setup - {workflow_name}")
        self._prepare_shared_status_tabs()
        self._preparation_baseline = self._preparation_state()
        self.status_bar.showMessage("Workflow setup")

    def _prepare_shared_status_tabs(self):
        if self.status_file_path is None:
            for widget in self.rack_widgets.values():
                widget.setEnabled(False)
            self.return_home_button.setEnabled(False)
        for attribute in ("track_status_widget", "robot_status_widget"):
            widget = getattr(self, attribute, None)
            if widget is not None:
                widget.setEnabled(True)
                widget.setToolTip("Shared starting state for the whole queue, not a per-workflow reset")

    def _preparation_state(self):
        values = []
        for key, widget in self.config_editor.config_widgets.items():
            if isinstance(widget, QCheckBox):
                value = widget.isChecked()
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                value = widget.value()
            elif isinstance(widget, QTextEdit):
                value = widget.toPlainText()
            else:
                value = widget.text()
            values.append((key, value))
        shared_values = []
        for attribute in ("track_status_widget", "robot_status_widget"):
            widget = getattr(self, attribute, None)
            if widget is None:
                continue
            if hasattr(widget, "state_snapshot"):
                shared_values.append(widget.state_snapshot())
                continue
            for control in widget.findChildren(QWidget):
                if isinstance(control, QLineEdit):
                    value = control.text()
                elif isinstance(control, (QSpinBox, QDoubleSpinBox)):
                    value = control.value()
                elif isinstance(control, QComboBox):
                    value = control.currentText()
                else:
                    continue
                shared_values.append(value)
        return repr(self.original_vials_data), tuple(values), tuple(shared_values)

    def _save_preparation(self):
        self._preparation_saved = False
        if self.status_file_path is not None and not self._save_file():
            return False
        if not self.config_editor._save_config(silent=True):
            return False
        if self.track_status_widget is not None and not self.track_status_widget._save_track_status(silent=True):
            return False
        if self.robot_status_widget is not None and not self.robot_status_widget._save_robot_status(silent=True):
            return False
        self._preparation_baseline = self._preparation_state()
        self._preparation_saved = not self._row_owned
        self.status_bar.showMessage("Configuration draft and vial file saved" if self._row_owned else
                        "Vials, workflow config and shared robot/track status saved")
        return True

    def _save_and_return(self):
        if self._save_preparation():
            self._preparation_saved = True
            self.close()

    def closeEvent(self, event):
        if self._preparation_mode and self._preparation_baseline is not None:
            if self._row_owned and not self._preparation_saved:
                if self._preparation_state() != self._preparation_baseline:
                    reply = QMessageBox.question(
                        self, "Discard Changes?", "Discard this Setup draft?",
                        QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Discard,
                    )
                    if reply != QMessageBox.Discard:
                        event.ignore()
                        return
                self.preparation_finished.emit(False)
                super().closeEvent(event)
                return
            if self._preparation_state() != self._preparation_baseline:
                self._preparation_saved = False
                reply = QMessageBox.question(
                    self, "Unsaved Changes", "Save changes before returning to the scheduler?",
                    QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                    QMessageBox.Save,
                )
                if reply == QMessageBox.Cancel:
                    event.ignore()
                    return
                if reply == QMessageBox.Save and not self._save_preparation():
                    event.ignore()
                    return
            self.preparation_finished.emit(self._preparation_saved)
        super().closeEvent(event)
    
    def _update_button_visibility(self):
        """Update button visibility based on workflow mode."""
        if self._workflow_mode:
            # Workflow mode - hide load button, show workflow buttons
            self.load_button.hide()
            self.run_workflow_button.show()
            self.abort_workflow_button.show()
        else:
            # Standard mode - show load button, hide workflow buttons
            self.load_button.show()
            self.run_workflow_button.hide()
            self.abort_workflow_button.hide()
    
    def _set_interface_readonly(self, readonly=True):
        """Enable or disable interface editing."""
        self._layout_readonly = readonly
        for rack in self.rack_widgets.values():
            rack.setEnabled(not readonly)
        self.save_all_button.setEnabled(not readonly)
        self.reload_button.setEnabled(not readonly and self.status_file_path is not None)
        # Note: Individual vial editing will be handled by the widgets themselves
    
    def _run_workflow(self):
        """Continue with workflow - close GUI and proceed."""
        
        # FIRST: Check for duplicate vial names - block workflow if found
        try:
            all_vials_data = []
            print("=== CURRENT WIDGET DATA ===")
            for widget_name, rack_widget in self.rack_widgets.items():
                widget_data = rack_widget.get_vials_data()
                all_vials_data.extend(widget_data)
                print(f"{widget_name}: {len(widget_data)} vials")
                for vial in widget_data:
                    print(f"  - '{vial.get('vial_name', 'UNNAMED')}' (idx:{vial.get('vial_index', 'NONE')}) loc:{vial.get('location', 'NONE')}")
            
            print(f"\nTotal collected: {len(all_vials_data)} vials")
            
            # Check for duplicates
            seen_names = set()
            duplicate_names = []
            for vial in all_vials_data:
                vial_name = vial.get('vial_name', '').strip()
                if vial_name:
                    if vial_name in seen_names:
                        if vial_name not in duplicate_names:
                            duplicate_names.append(vial_name)
                    else:
                        seen_names.add(vial_name)
            
            if duplicate_names:
                QMessageBox.critical(self, "Cannot Start Workflow", 
                    f"Duplicate vial names found:\\n\\n{chr(10).join(duplicate_names)}\\n\\n"
                    f"Check the console output to see which widgets have the duplicates.")
                return  # STOP - GUI stays open
        except Exception as e:
            QMessageBox.critical(self, "Validation Error", f"Could not validate vial data:\n{str(e)}")
            return
        
        # Check for unsaved changes before running
        if self._has_unsaved_changes():
            reply = QMessageBox.question(
                self, 
                "Unsaved Changes", 
                "You have unsaved changes. Save before running workflow?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                QMessageBox.Save
            )
            
            if reply == QMessageBox.Save:
                # Try to save all - if it fails, don't continue
                try:
                    self._save_all()
                except Exception as e:
                    QMessageBox.critical(self, "Save Error", f"Could not save changes:\n{str(e)}")
                    return  # STOP here - don't continue to close GUI
                # If save succeeded, continue to close GUI
            elif reply == QMessageBox.Cancel:
                return  # Don't run workflow
            elif reply == QMessageBox.Discard:
                pass  # Continue without saving
        
        # Only reach here if validation passed AND save succeeded OR user chose discard OR no unsaved changes
        if self._workflow_mode:
            self._workflow_continue = True
            if self._lash_e_instance:
                self._lash_e_instance.logger.info("User selected: Run Workflow")
        self.close()
    
    def _reload_all(self):
        """Reload all data from files."""
        reply = QMessageBox.question(
            self, "Reload All", 
            "Reload all data from files? Any unsaved changes will be lost.",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            if self.status_file_path:
                self.load_status_file(self.status_file_path)
            
            # Reload other components
            if getattr(self, 'track_status_widget', None) is not None:
                self.track_status_widget._load_track_status()
            if getattr(self, 'robot_status_widget', None) is not None:
                self.robot_status_widget._load_robot_status()
            if hasattr(self, 'config_editor'):
                self.config_editor._reload_config()
            if self._preparation_mode:
                self._prepare_shared_status_tabs()
            
            self.status_bar.showMessage("All data reloaded from files")

    def _save_all(self):
        """Save all modified data (vials, track, robot, config)."""
        if self._preparation_mode:
            return self._save_preparation()
        success_count = 0
        errors = []
        
        # Save vial status file if loaded
        if self.status_file_path:
            try:
                self._save_file()
                success_count += 1
            except Exception as e:
                errors.append(f"Vials: {str(e)}")
        
        # Save track status
        try:
            if getattr(self, 'track_status_widget', None) is not None:
                self.track_status_widget._save_track_status(silent=True)
                success_count += 1
        except Exception as e:
            errors.append(f"Track: {str(e)}")
        
        # Save robot status
        try:
            if getattr(self, 'robot_status_widget', None) is not None:
                self.robot_status_widget._save_robot_status(silent=True)
                success_count += 1
        except Exception as e:
            errors.append(f"Robot: {str(e)}")
            
        # Save config
        try:
            if hasattr(self, 'config_editor'):
                self.config_editor._save_config(silent=True)
                success_count += 1
        except Exception as e:
            errors.append(f"Config: {str(e)}")
        
        # Simple feedback message
        if errors:
            self.status_bar.showMessage(f"Saved {success_count} items with some errors")
        else:
            self.status_bar.showMessage(f"All {success_count} items saved successfully")
    
    def _return_all_home(self):
        """Reset all vials' current locations to their home locations (digital only)."""
        if not hasattr(self, 'original_vials_data') or not self.original_vials_data:
            self.status_bar.showMessage("No vials loaded")
            QMessageBox.warning(self, "No Data", "No vials loaded. Please load a status file first.")
            return
        
        changes_made = 0
        total_vials = len(self.original_vials_data)
        debug_info = []
        
        print(f"[DEBUG] _return_all_home: Starting with {total_vials} vials")
        
        try:
            # Work directly with the master data structure that gets saved
            for i, vial_data in enumerate(self.original_vials_data):
                vial_name = vial_data.get('vial_name', 'Unknown')
                current_location = vial_data.get('location', '')
                home_location = vial_data.get('home_location', '')
                current_index = vial_data.get('location_index', 0)
                home_index = vial_data.get('home_location_index', 0)
                
                debug_info.append(f"{vial_name}: {current_location}[{current_index}] -> {home_location}[{home_index}]")
                
                # If vial is not at home location, move it digitally
                location_changed = current_location and home_location and current_location != home_location
                index_changed = current_index != home_index
                
                if location_changed or index_changed:
                    # Update the master data structure directly
                    self.original_vials_data[i]['location'] = home_location or current_location
                    
                    # Also update location_index if there's a home_location_index
                    if 'home_location_index' in vial_data:
                        self.original_vials_data[i]['location_index'] = vial_data['home_location_index']
                    
                    changes_made += 1
                    debug_info.append(f"  -> MOVED: {vial_name} from {current_location}[{current_index}] to {home_location}[{home_index}]")
            
            # Debug output
            print(f"[DEBUG] Total: {total_vials} vials, Changes: {changes_made}")
            for line in debug_info:
                print(line)
            
            if changes_made > 0:
                # Force reload all widgets with updated data
                print(f"[DEBUG] Calling _reload_all_widgets to refresh display...")
                self._reload_all_widgets()
                
                self.status_bar.showMessage(f"Returned {changes_made} vials home (digitally) out of {total_vials} total")
                
                QMessageBox.information(self, "Success", 
                                      f"Returned {changes_made} vials to their home locations out of {total_vials} total vials.\n\n"
                                      f"Modified master data structure and refreshed display.\n"
                                      f"Click 'Save All' to write changes to file.")
            else:
                self.status_bar.showMessage(f"All {total_vials} vials already at home locations")
                QMessageBox.information(self, "No Changes", "All vials are already at their home locations.")
                
        except Exception as e:
            error_msg = f"Failed to return vials home: {str(e)}"
            QMessageBox.critical(self, "Error", error_msg)
            self.status_bar.showMessage("Failed to return vials home")
            print(f"[ERROR]: {error_msg}")
            import traceback
            traceback.print_exc()
    
    def _reload_all_widgets(self):
        """Force reload all rack widgets with current data."""
        try:
            print(f"[DEBUG] _reload_all_widgets: Reloading {len(self.rack_widgets)} rack widgets...")
            
            # Clear and reload each rack widget type
            for rack_name, rack_widget in self.rack_widgets.items():
                print(f"[DEBUG] Reloading rack: {rack_name}, type: {type(rack_widget).__name__}")
                
                if hasattr(rack_widget, 'add_vials'):
                    print(f"[DEBUG] Calling add_vials for {rack_name} with {len(self.original_vials_data)} vials")
                    # For VialRackWidget - clear existing widgets first
                    if hasattr(rack_widget, 'vials'):
                        # Clear existing vial widgets
                        for location_index, vial_widget in rack_widget.vials.items():
                            vial_widget.deleteLater()
                        rack_widget.vials.clear()
                        rack_widget.vial_data_list.clear()
                        
                        # Reset to empty placeholders (widget-type-aware)
                        if hasattr(rack_widget, '_setup_grid'):
                            rack_widget._setup_grid()
                        elif hasattr(rack_widget, '_setup_sections'):
                            rack_widget._setup_sections()
                    
                    # Reload with current data
                    rack_widget.add_vials(self.original_vials_data)
                    
                elif hasattr(rack_widget, 'vial_data_list'):
                    # For CombinedRackWidget (auxiliary widgets)
                    print(f"[DEBUG] Updating vial_data_list for {rack_name}")
                    location_vials = [v for v in self.original_vials_data 
                                    if v.get('location') in ['large_vial_rack', 'photoreactor_array', 'clamp']]
                    print(f"[DEBUG] Found {len(location_vials)} auxiliary vials")
                    
                    # Clear existing widgets
                    if hasattr(rack_widget, 'vials'):
                        for key, vial_widget in rack_widget.vials.items():
                            vial_widget.deleteLater()
                        rack_widget.vials.clear()
                        rack_widget.vial_data_list.clear()
                        
                        # Reset sections
                        rack_widget._setup_sections()
                    
                    # Reload with current data
                    rack_widget.add_vials(self.original_vials_data)
                    
                else:
                    print(f"[DEBUG] Unknown widget type for {rack_name}, skipping")
            
            print(f"[DEBUG] _reload_all_widgets: Completed successfully")
                        
        except Exception as e:
            print(f"[ERROR] Failed to reload some widgets: {e}")
            import traceback
            traceback.print_exc()
    
    def _has_unsaved_changes(self) -> bool:
        """Check if there are any unsaved changes across all tabs."""
        # For now, assume there might be changes - user can choose to save or not
        # Could add more sophisticated change tracking later if needed
        return True

    def _abort_workflow(self):
        """Abort workflow - close GUI and cancel."""
        if self._workflow_mode:
            self._workflow_continue = False
            if self._lash_e_instance:
                self._lash_e_instance.logger.info("User selected: Abort Workflow")
            # Immediately terminate the workflow
            print("🛑 Workflow aborted by user")
            sys.exit(1)  # Force immediate workflow termination
        self.close()
    
    def _update_ui_state(self):
        """Update UI state based on loaded data."""
        has_file = self.status_file_path is not None
        
        self.reload_button.setEnabled(has_file)
        
        if has_file:
            file_name = Path(self.status_file_path).name
            self.file_info_label.setText(f"File: {file_name}")
            
            # Update stats
            total_vials = len(self.original_vials_data)
            locations = set(vial.get('location', 'unknown') for vial in self.original_vials_data)
            self.stats_label.setText(f"{total_vials} vials in {len(locations)} locations")
        else:
            self.file_info_label.setText("No file loaded")
            self.stats_label.setText("No vials loaded")
    
    def _load_file_dialog(self):
        """Open file dialog to load status file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Vial Status File", 
            "status", "CSV Files (*.csv);;All Files (*)"
        )
        if file_path:
            self.load_status_file(file_path)
    
    def _save_file(self):
        """Save current vial data back to CSV file."""
        if not self.status_file_path:
            return False
            
        try:
            # original_vials_data is the single source of truth — every widget edit
            # flows through _on_vial_edited() which keeps it current.
            all_vials_data = list(self.original_vials_data)
            self._validate_vial_positions(all_vials_data)
            
            # Check for duplicate vial names - BLOCK the save if found
            seen_names = set()
            duplicate_names = []
            
            for vial in all_vials_data:
                vial_name = vial.get('vial_name', '').strip()
                if vial_name:  # Only check non-empty names
                    if vial_name in seen_names:
                        if vial_name not in duplicate_names:
                            duplicate_names.append(vial_name)
                    else:
                        seen_names.add(vial_name)
            
            # Basic duplicate check for save operation
            if duplicate_names:
                error_msg = f"Cannot save: Duplicate vial names found: {', '.join(duplicate_names)}"
                QMessageBox.critical(self, "Duplicate Vial Names", error_msg)
                raise ValueError(error_msg)
            
            # Keep original vial indices - DO NOT auto-assign new ones!
            # The workflow depends on specific vial indices staying stable
            
            # Sort by vial_index if present
            try:
                all_vials_data.sort(key=lambda x: int(float(x.get('vial_index', 999))))
            except (ValueError, TypeError):
                pass  # Keep original order if sorting fails
            
            # Write to CSV
            if all_vials_data:
                # Use original field order if available, otherwise use standard order
                if hasattr(self, 'original_fieldnames') and self.original_fieldnames:
                    # Start with original field order
                    fieldnames = list(self.original_fieldnames)
                    
                    # Add any new fields that weren't in original (append at end)
                    all_fieldnames = set()
                    for vial in all_vials_data:
                        all_fieldnames.update(vial.keys())
                    
                    for field in all_fieldnames:
                        if field not in fieldnames:
                            fieldnames.append(field)
                else:
                    # Fallback to preferred standard order
                    preferred_order = ['vial_index', 'vial_name', 'location', 'location_index', 
                                     'vial_volume', 'capped', 'cap_type', 'vial_type', 
                                     'home_location', 'home_location_index', 'notes']
                    
                    all_fieldnames = set()
                    for vial in all_vials_data:
                        all_fieldnames.update(vial.keys())
                    
                    # Use preferred order for known fields, then add any extras
                    fieldnames = [f for f in preferred_order if f in all_fieldnames]
                    for field in sorted(all_fieldnames):
                        if field not in fieldnames:
                            fieldnames.append(field)
                
                save_vial_csv(self.status_file_path, fieldnames, all_vials_data)
                
                self.status_bar.showMessage("File saved successfully")
                return True
            return False
                
        except Exception as e:
            QMessageBox.critical(self, "Save Error", 
                               f"Failed to save file:\n{str(e)}")
            return False
    
    def _reload_file(self):
        """Reload file from disk."""
        if self.status_file_path:
            reply = QMessageBox.question(
                self, "Reload File", 
                "Reload file from disk? Any unsaved changes will be lost.",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                self.load_status_file(self.status_file_path)




def main():
    """Main entry point for the application."""
    app = QApplication(sys.argv)
    app.setApplicationName("Visual Vial Manager")
    app.setApplicationVersion("1.0.0")
    
    # Set application style
    app.setStyle('Fusion')
    
    window = VialManagerMainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
