"""Overlay and editing controls for the ordered fixed-size crop presets."""

from collections.abc import Callable

from PyQt6 import QtCore, QtGui, QtWidgets

from crop_presets import DEFAULT_CROP_PRESETS, CropPresets, PresetSize, validate_preset_size


class _PresetDelegate(QtWidgets.QStyledItemDelegate):
    def __init__(self, grid):
        super().__init__(grid)
        self.grid = grid

    def sizeHint(self, option, index):
        return self.grid.gridSize()

    def paint(self, painter, option, index):
        width, height = index.data(QtCore.Qt.ItemDataRole.UserRole)
        cell = QtCore.QRectF(option.rect).adjusted(3, 3, -3, -3)
        icon_area = cell.adjusted(8, 6, -8, -23)
        scale = min(icon_area.width(), icon_area.height()) / self.grid.largest_dimension
        icon = QtCore.QRectF(0, 0, max(1., width * scale), max(1., height * scale))
        icon.moveCenter(icon_area.center())
        active = option.state & (QtWidgets.QStyle.StateFlag.State_Selected | QtWidgets.QStyle.StateFlag.State_MouseOver)
        enabled = option.state & QtWidgets.QStyle.StateFlag.State_Enabled

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(QtGui.QColor('#72aaff' if active else '#626b76'))
        painter.setBrush(QtGui.QColor('#3d4b5d' if active else '#333333'))
        painter.drawRoundedRect(cell, 6, 6)
        painter.setPen(QtGui.QColor('#89b9ff' if enabled else '#777e87'))
        painter.setBrush(QtGui.QColor('#33465f'))
        painter.drawRect(icon)
        painter.setPen(QtGui.QColor('#f0f0f0' if enabled else '#999999'))
        caption = cell.adjusted(3, cell.height() - 22, -3, -2)
        painter.drawText(caption, QtCore.Qt.AlignmentFlag.AlignCenter, index.data())
        if index.row() == self.grid.dragged_row:
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(0, 0, 0, 130))
            painter.drawRoundedRect(cell, 6, 6)
        painter.restore()


class _PresetGrid(QtWidgets.QListWidget):
    reordered = QtCore.pyqtSignal(int, int)

    def __init__(self, parent):
        super().__init__(parent)
        self.largest_dimension = 1
        self.drop_row = -1
        self.editing = False
        self._drag_row = -1
        self._drag_origin = QtCore.QPoint()
        self._drag_point = QtCore.QPoint()
        self._dragging = False
        self._wheel_remainder = 0
        self._scroll_timer = QtCore.QTimer(self, interval=50)
        self._scroll_timer.timeout.connect(self._scroll_drag)
        self._ghost = QtWidgets.QLabel(parent)
        opacity = QtWidgets.QGraphicsOpacityEffect(self._ghost)
        opacity.setOpacity(0.75)
        self._ghost.setGraphicsEffect(opacity)
        self._insertion_line = QtWidgets.QWidget(self.viewport())
        self._insertion_line.setStyleSheet('background: #ffdc40;')
        for decoration in (self._ghost, self._insertion_line):
            decoration.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            decoration.hide()
        self.verticalScrollBar().valueChanged.connect(self._update_drop_row)
        self.setViewMode(QtWidgets.QListView.ViewMode.IconMode)
        # Reordering is handled by the edit-mode mouse handlers below.
        self.setMovement(QtWidgets.QListView.Movement.Static)
        self.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        self.setUniformItemSizes(True)
        self.setMouseTracking(True)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setMinimumHeight(42)
        self.setItemDelegate(_PresetDelegate(self))

    def viewportEvent(self, event):
        if event.type() == QtCore.QEvent.Type.Resize:
            # Reserve the scrollbar gutter even when a relayout has yet to show it.
            width = self.width() - self.verticalScrollBar().sizeHint().width() - 3
            self.setGridSize(QtCore.QSize(max(1, width // 3), 88))
        elif event.type() == QtCore.QEvent.Type.Leave and not self._dragging:
            self.viewport().unsetCursor()
        elif event.type() == QtCore.QEvent.Type.UngrabMouse and self._drag_row >= 0:
            self._end_drag()
        return super().viewportEvent(event)

    @property
    def dragged_row(self) -> int:
        return self._drag_row if self._dragging else -1

    def set_editing(self, editing: bool) -> None:
        self.editing = editing
        self._end_drag()
        self._update_cursor(self.viewport().mapFromGlobal(QtGui.QCursor.pos()))

    def _update_cursor(self, point: QtCore.QPoint) -> None:
        if self._dragging:
            self.viewport().setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
        elif self.editing and self.viewport().rect().contains(point) and self.indexAt(point).isValid():
            self.viewport().setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
        else:
            self.viewport().unsetCursor()

    def wheelEvent(self, event):
        delta = event.pixelDelta().y()
        if not delta:
            # angleDelta is in eighths of a degree (120 units per notch).
            units = self._wheel_remainder + event.angleDelta().y() * 50
            delta = int(units / 120)
            self._wheel_remainder = units - delta * 120
        bar = self.verticalScrollBar()
        bar.setValue(bar.value() - delta)
        event.accept()

    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        if self.editing and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drag_origin = event.position().toPoint()
            self._drag_row = self.indexAt(self._drag_origin).row()

    def mouseMoveEvent(self, event):
        point = event.position().toPoint()
        if (not self._dragging and self._drag_row >= 0
                and (point - self._drag_origin).manhattanLength() >= QtWidgets.QApplication.startDragDistance()):
            self._start_drag_visual()
        self._update_cursor(point)
        if not self._dragging:
            super().mouseMoveEvent(event)
            return
        self._drag_point = point
        self._ghost.move(self.viewport().mapTo(self._ghost.parentWidget(), point - self._ghost_offset))
        self._update_drop_row()
        if not self._scroll_timer.isActive():
            self._scroll_timer.start()

    def mouseReleaseEvent(self, event):
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            super().mouseReleaseEvent(event)
            return
        source = self._drag_row
        if self._dragging:
            self._drag_point = event.position().toPoint()
            self._update_drop_row()
        destination = self.drop_row
        self._end_drag()
        self._update_cursor(event.position().toPoint())
        super().mouseReleaseEvent(event)
        if destination >= 0 and source != destination:
            self.reordered.emit(source, destination)

    def hideEvent(self, event):
        self._end_drag()
        super().hideEvent(event)

    def _start_drag_visual(self) -> None:
        item = self.item(self._drag_row)
        rect = self.visualItemRect(item)
        ratio = self.devicePixelRatioF()
        pixmap = QtGui.QPixmap(rect.size() * ratio)
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        option = QtWidgets.QStyleOptionViewItem()
        option.rect = QtCore.QRect(QtCore.QPoint(), rect.size())
        option.state = QtWidgets.QStyle.StateFlag.State_Enabled | QtWidgets.QStyle.StateFlag.State_Selected
        painter = QtGui.QPainter(pixmap)
        painter.setFont(self.font())
        self.itemDelegate().paint(painter, option, self.indexFromItem(item))
        painter.end()
        self._ghost_offset = self._drag_origin - rect.topLeft()
        self._ghost.setPixmap(pixmap)
        self._ghost.resize(rect.size())
        self._ghost.show()
        self._ghost.raise_()
        self._dragging = True
        self.viewport().update()

    def _row_at(self, point: QtCore.QPoint) -> int:
        if not self.viewport().rect().contains(point):
            return -1
        index = self.indexAt(point)
        return index.row() if index.isValid() else self.count() - 1

    def _update_drop_row(self) -> None:
        if not self._dragging:
            return
        self.drop_row = self._row_at(self._drag_point)
        if self.drop_row < 0 or self.drop_row == self._drag_row:
            self._insertion_line.hide()
            return
        target = self.visualItemRect(self.item(self.drop_row))
        viewport = self.viewport().rect()
        if target.top() > viewport.bottom():
            # The existing empty-space drop goes to the last item, below the viewport.
            line = QtCore.QRect(3, viewport.bottom() - 2, viewport.width() - 6, 3)
        else:
            # move() inserts at the destination index after removing the source.
            edge = target.right() if self._drag_row < self.drop_row else target.left()
            x = min(max(edge - 1, 0), viewport.width() - 3)
            line = QtCore.QRect(x, target.top() + 3, 3, target.height() - 6)
        self._insertion_line.setGeometry(line)
        self._insertion_line.show()

    def _scroll_drag(self) -> None:
        if not 0 <= self._drag_point.x() < self.viewport().width():
            return
        y = self._drag_point.y()
        bar = self.verticalScrollBar()
        if y < 16:
            bar.setValue(bar.value() - 12)
        elif y >= self.viewport().height() - 16:
            bar.setValue(bar.value() + 12)
        self._update_drop_row()

    def _end_drag(self) -> None:
        self._scroll_timer.stop()
        self._drag_row = self.drop_row = -1
        self._dragging = False
        self._ghost.hide()
        self._insertion_line.hide()
        self.viewport().unsetCursor()
        self.viewport().update()


class CropPresetPanel(QtWidgets.QFrame):
    applied = QtCore.pyqtSignal()
    changed = QtCore.pyqtSignal()

    def __init__(self, host: QtWidgets.QWidget, presets: CropPresets,
                 apply_size: Callable[[PresetSize], bool]):
        super().__init__(host)
        self.presets = presets
        self.apply_size = apply_size
        self._has_image = False
        self._return_focus = None
        self._dismissed_button = QtCore.Qt.MouseButton.NoButton
        self._discard_release = False
        self.setObjectName('cropPresetPanel')
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet('''
            QFrame#cropPresetPanel {
                background: rgba(25, 27, 30, 224); border: 1px solid #7a91af; border-radius: 9px;
            }
            QLabel { color: #eeeeee; background: transparent; }
            QListWidget { background: transparent; border: none; outline: none; }
            QScrollBar:vertical { width: 10px; background: #383e45; border-radius: 5px; }
            QScrollBar::handle:vertical { background: #818b98; border-radius: 5px; min-height: 20px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
            QPushButton { color: #eeeeee; background: #303338; border: 1px solid #77818e;
                          border-radius: 5px; padding: 4px 8px; }
            QPushButton:hover, QPushButton:checked { background: #405471; }
            QPushButton:disabled { color: #888888; border-color: #555555; }
        ''')
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(5)
        header = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel('固定サイズ一覧')
        title.setStyleSheet('font-weight: bold; font-size: 12pt;')
        self.close_button = QtWidgets.QPushButton('×')
        self.close_button.setAccessibleName('固定サイズ一覧を閉じる')
        self.close_button.clicked.connect(self.close_panel)
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.close_button)
        layout.addLayout(header)

        self.grid = _PresetGrid(self)
        self.grid.itemClicked.connect(self._activate_item)
        self.grid.itemActivated.connect(self._activate_item)
        self.grid.itemDoubleClicked.connect(self._edit_selected_from_grid)
        self.grid.currentRowChanged.connect(self._update_management_buttons)
        self.grid.reordered.connect(self._move)
        layout.addWidget(self.grid, 1)
        self.empty_label = QtWidgets.QLabel('登録された固定サイズがありません。')
        self.empty_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty_label, 1)

        footer = QtWidgets.QHBoxLayout()
        self.add_button = QtWidgets.QPushButton('＋追加')
        self.mode_button = QtWidgets.QPushButton('編集')
        self.mode_button.setCheckable(True)
        self.edit_button = QtWidgets.QPushButton('変更')
        self.delete_button = QtWidgets.QPushButton('削除')
        self.reset_button = QtWidgets.QPushButton('初期化')
        self.add_button.clicked.connect(self._add)
        self.mode_button.toggled.connect(self._set_editing)
        self.edit_button.clicked.connect(self._edit)
        self.delete_button.clicked.connect(self._delete)
        self.reset_button.clicked.connect(self._reset)
        for button in (self.add_button, self.mode_button, self.edit_button, self.delete_button):
            footer.addWidget(button)
        footer.addStretch(1)
        footer.addWidget(self.reset_button)
        layout.addLayout(footer)

        QtWidgets.QApplication.instance().installEventFilter(self)
        self.hide()

    def open_panel(self, has_image: bool) -> None:
        self._has_image = has_image
        self._return_focus = QtWidgets.QApplication.focusWidget()
        self.mode_button.setChecked(False)
        self._set_editing(False)
        self.setGeometry(self.parentWidget().rect())
        self.show()
        self.raise_()
        self.setFocus()

    def close_panel(self) -> None:
        self.hide()
        focus, self._return_focus = self._return_focus, None
        if focus is not None and focus.isVisible():
            focus.setFocus(QtCore.Qt.FocusReason.OtherFocusReason)

    def eventFilter(self, target, event):
        kind = event.type()
        types = QtCore.QEvent.Type
        if target is self.parentWidget() and kind == types.Resize:
            self.setGeometry(self.parentWidget().rect())
        if target is self.window() and kind == types.WindowDeactivate:
            self.grid._end_drag()
        if kind not in (types.MouseButtonPress, types.MouseButtonDblClick, types.MouseButtonRelease,
                        types.ContextMenu, types.ShortcutOverride, types.KeyPress):
            return False
        if not self.isVisible() and self._dismissed_button == QtCore.Qt.MouseButton.NoButton:
            return False
        if not self._owns_widget(target):
            return False

        # The same click can also deliver an upstroke, double-click or native context menu.
        if kind == types.MouseButtonPress:
            self._dismissed_button = QtCore.Qt.MouseButton.NoButton
            self._discard_release = False
        elif kind == types.MouseButtonDblClick and self._dismissed_button == event.button():
            self._discard_release = True
            return True
        elif (kind == types.MouseButtonRelease and self._discard_release
              and self._dismissed_button == event.button()):
            self._discard_release = False
            return True
        elif (kind == types.ContextMenu and self._dismissed_button == QtCore.Qt.MouseButton.RightButton
              and event.reason() == QtGui.QContextMenuEvent.Reason.Mouse):
            return True

        if not self.isVisible() or QtWidgets.QApplication.activeModalWidget() is not None:
            return False
        inside = target is self or self.isAncestorOf(target)
        if kind == types.ShortcutOverride:
            event.accept()
            return True
        if kind == types.KeyPress:
            if event.key() == QtCore.Qt.Key.Key_Escape:
                self.close_panel()
                return True
            return not inside
        if kind in (types.MouseButtonPress, types.MouseButtonDblClick) and not inside:
            self._dismissed_button = event.button()
            self._discard_release = True
            self.close_panel()
            return True
        return False

    def _owns_widget(self, target) -> bool:
        owner = self.window()
        while isinstance(target, QtWidgets.QWidget):
            if target is owner:
                return True
            target = target.parentWidget()
        return False

    def _refresh(self, selected: int = -1) -> None:
        sizes = self.presets.sizes
        self.grid.clear()
        self.grid.largest_dimension = max((max(size) for size in sizes), default=1)
        for size in sizes:
            item = QtWidgets.QListWidgetItem(f'{size[0]} × {size[1]}')
            item.setData(QtCore.Qt.ItemDataRole.UserRole, size)
            if not self._has_image and not self.mode_button.isChecked():
                item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEnabled)
            self.grid.addItem(item)
        self.grid.setVisible(bool(sizes))
        self.empty_label.setVisible(not sizes)
        self.grid.setCurrentRow(selected)
        self._update_management_buttons(selected)

    def _set_editing(self, editing: bool) -> None:
        self.grid.set_editing(editing)
        self.mode_button.setText('編集を終了' if editing else '編集')
        self.edit_button.setVisible(editing)
        self.delete_button.setVisible(editing)
        self._refresh()

    def _update_management_buttons(self, row: int) -> None:
        self.edit_button.setEnabled(row >= 0)
        self.delete_button.setEnabled(row >= 0)

    def _activate_item(self, item) -> None:
        if self.isVisible() and self._has_image and not self.mode_button.isChecked():
            if self.apply_size(item.data(QtCore.Qt.ItemDataRole.UserRole)):
                self.close_panel()
                self.applied.emit()

    def _edit_selected_from_grid(self, item) -> None:
        if self.mode_button.isChecked():
            self._edit()

    def _add(self) -> None:
        if self._edit_dialog('固定サイズを追加', self.presets.add):
            self._refresh(len(self.presets.sizes) - 1)
            self.changed.emit()

    def _edit(self) -> None:
        row = self.grid.currentRow()
        if row >= 0 and self._edit_dialog('固定サイズを変更', lambda size: self.presets.edit(row, size),
                                          self.presets.sizes[row]):
            self._refresh(row)
            self.changed.emit()

    def _delete(self) -> None:
        row = self.grid.currentRow()
        if row >= 0 and self._confirm('選択した固定サイズを削除しますか？'):
            self.presets.delete(row)
            self._refresh(min(row, len(self.presets.sizes) - 1))
            self.changed.emit()

    def _reset(self) -> None:
        if self._confirm(f'固定サイズ一覧を初期の{len(DEFAULT_CROP_PRESETS)}件に戻しますか？'):
            self.presets.reset()
            self._refresh()
            self.changed.emit()

    def _confirm(self, message: str) -> bool:
        answer = QtWidgets.QMessageBox.question(
            self, '固定サイズ一覧', message,
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        return answer == QtWidgets.QMessageBox.StandardButton.Yes

    def _move(self, source: int, destination: int) -> None:
        self.presets.move(source, destination)
        self._refresh(destination)
        self.changed.emit()

    def _edit_dialog(self, title: str, update: Callable[[PresetSize], None],
                     initial: PresetSize | None = None) -> bool:
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle(title)
        dialog.setStyleSheet('''
            QDialog { background: #22252a; }
            QLineEdit { color: #eeeeee; background: #303338; border: 1px solid #77818e;
                        border-radius: 4px; padding: 4px; }
        ''')
        layout = QtWidgets.QFormLayout(dialog)
        width, height = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        for label, field, value in zip(('幅', '高さ'), (width, height), initial or ('', '')):
            field.setText(str(value))
            layout.addRow(label, field)
        error = QtWidgets.QLabel()
        error.setStyleSheet('color: #ffa898;')
        layout.addRow(error)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
        )
        layout.addRow(buttons)

        def submit():
            values = tuple(field.text().strip() for field in (width, height))
            size = tuple(int(value) if value.isascii() and value.isdecimal() and len(value) <= 5
                         else None for value in values)
            try:
                update(validate_preset_size(size))
            except ValueError as exc:
                error.setText(str(exc))
            else:
                dialog.accept()

        buttons.accepted.connect(submit)
        buttons.rejected.connect(dialog.reject)
        width.setFocus()
        try:
            return dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted
        finally:
            dialog.deleteLater()
