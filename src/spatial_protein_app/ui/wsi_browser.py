"""Local directory navigation and bounded, cancellable thumbnail strips."""

from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QDir, QModelIndex, QSize, Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileSystemModel,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QToolButton,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.services.task_runner import CancellableTask
from spatial_protein_app.ui.lifecycle import retire_task
from spatial_protein_app.ui.wsi_tools import thumbnail
from spatial_protein_app.ui.wsi_view import pixmap
from spatial_protein_app.wsi.readers import open_slide

SLIDE_SUFFIXES = {'.mrxs', '.svs', '.ndpi', '.qptiff', '.kfb', '.tif', '.tiff', '.png', '.jpg', '.jpeg'}


def folders(settings, key):
    values = settings.value(key, [])
    return [values] if isinstance(values, str) else list(values or [])


class SlideCards(QListWidget):
    open_path = Signal(object)
    loaded = Signal(int)
    error = Signal(str)

    def __init__(self, runner, parent, *, strip=False):
        super().__init__(parent)
        self.runner = runner
        self.task = None
        self.generation = 0
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setMovement(QListView.Movement.Static)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(not strip)
        self.setWordWrap(True)
        self.setIconSize(QSize(104, 72))
        self.setGridSize(QSize(128, 102))
        if strip:
            self.setFixedHeight(125)
        self.itemClicked.connect(lambda item: self.open_path.emit(Path(item.data(Qt.ItemDataRole.UserRole))))

    def stop(self):
        self.generation += 1
        retire_task(self.task)
        self.task = None

    def load(self, folder, query=''):
        self.stop()
        self.clear()
        token = self.generation
        query = query.casefold()
        def work(cancel, _progress):
            try:
                paths = sorted((p for p in folder.iterdir() if not cancel.is_set() and p.is_file()
                                and p.suffix.casefold() in SLIDE_SUFFIXES and query in p.name.casefold()),
                               key=lambda p: p.name.casefold())[:500]
            except OSError:
                raise ValueError('无法读取所选本地目录。') from None
            out = []
            for index, path in enumerate(paths):
                if cancel.is_set():
                    break
                raster = None
                if index < 48:
                    try:
                        with open_slide(path) as reader:
                            source = thumbnail(reader)
                            if source is not None:
                                small = Image.fromarray(source)
                                small.thumbnail((104, 72))
                                raster = np.array(small)
                    except (ValueError, OSError, RuntimeError):
                        pass
                out.append((path, raster))
            return out
        task = CancellableTask(work)
        self.task = task
        task.signals.result.connect(lambda items: self._accept(token, items))
        task.signals.error.connect(lambda message, _trace: self.error.emit(message) if token == self.generation else None)
        task.signals.finished.connect(lambda: self._done(task))
        self.runner.pool.start(task)

    def _done(self, task):
        if self.task is task:
            self.task = None

    def _accept(self, token, items):
        if token != self.generation:
            return
        for path, raster in items:
            item = QListWidgetItem(path.name, self)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setToolTip(str(path))
            if raster is not None:
                item.setIcon(QIcon(pixmap(raster)))
        self.loaded.emit(len(items))


class LocalSlides(QDialog):
    def __init__(self, main, folder):
        super().__init__(main)
        self.main, self.folder, self.path = main, folder, None
        self.setWindowTitle('本地切片目录浏览器')
        self.resize(900, 530)
        root = QVBoxLayout(self)
        row = QHBoxLayout()
        self.location = QLineEdit(self)
        self.location.setPlaceholderText('输入文件夹路径，按回车')
        self.location.returnPressed.connect(lambda: self.navigate(Path(self.location.text().strip())))
        row.addWidget(self.location, 1)
        refresh = QPushButton('刷新', self)
        refresh.clicked.connect(lambda: self.navigate(self.folder))
        row.addWidget(refresh)
        self.star = QPushButton(self)
        self.star.clicked.connect(self.toggle_favorite)
        row.addWidget(self.star)
        root.addLayout(row)
        split = QSplitter(Qt.Orientation.Horizontal, self)
        left = QWidget(split)
        left_rows = QVBoxLayout(left)
        left_rows.setContentsMargins(0, 0, 0, 0)
        left_rows.addWidget(QLabel('Favorites · 常用目录', left))
        self.favorite_list = QComboBox(left)
        self.favorite_list.activated.connect(self.choose_favorite)
        left_rows.addWidget(self.favorite_list)
        self.model = QFileSystemModel(self)
        self.model.setFilter(QDir.Filter.Dirs | QDir.Filter.Drives | QDir.Filter.NoDotAndDotDot)
        self.tree = QTreeView(left)
        self.tree.setModel(self.model)
        self.model.setRootPath('')
        self.tree.setRootIndex(QModelIndex())
        self.tree.setStyleSheet('QTreeView{background:#181a1f;color:#eceff4;border:1px solid #4a5361;}')
        for column in (1, 2, 3):
            self.tree.hideColumn(column)
        self.tree.setHeaderHidden(True)
        self.tree.clicked.connect(lambda index: self.navigate(Path(self.model.filePath(index))))
        left_rows.addWidget(self.tree, 1)
        self._make_queue(left,left_rows)
        split.addWidget(left)
        right = QWidget(split)
        right_rows = QVBoxLayout(right)
        right_rows.setContentsMargins(0, 0, 0, 0)
        self.query = QLineEdit(right)
        self.query.setPlaceholderText('按文件名搜索当前文件夹（回车）')
        self.query.returnPressed.connect(lambda: self.navigate(self.folder))
        right_rows.addWidget(self.query)
        self.cards = SlideCards(main.runner, right)
        self.cards.open_path.connect(self._open)
        right_rows.addWidget(self.cards, 1)
        self.status = QLabel(right)
        self.cards.loaded.connect(self._card_status)
        self.queue_select.toggled.connect(lambda _shown:self._card_status(self.cards.count()))
        self.cards.error.connect(self.status.setText)
        right_rows.addWidget(self.status)
        split.addWidget(right)
        split.setSizes([230, 650])
        root.addWidget(split, 1)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        close.rejected.connect(self.reject)
        root.addWidget(close)
        self.finished.connect(self.cards.stop)
        self._favorites()
        self.navigate(folder)

    def navigate(self, folder):
        if not folder.is_dir():
            self.status.setText('该目录不存在或不可读取。')
            return
        self.folder = folder
        self.location.setText(str(folder))
        index = self.model.index(str(folder))
        if index.isValid():
            self.tree.setCurrentIndex(index)
            self.tree.scrollTo(index)
        self.star.setText('取消收藏' if str(folder) in folders(self.main.preferences, 'slide-favorites') else '☆ 收藏')
        self.status.setText('正在读取目录与预览…')
        self.cards.load(folder, self.query.text())

    def _favorites(self):
        self.favorite_list.clear()
        self.favorite_list.addItem('选择收藏目录…', '')
        for path in folders(self.main.preferences, 'slide-favorites'):
            self.favorite_list.addItem(path, path)

    def choose_favorite(self, index):
        path = self.favorite_list.itemData(index)
        if path:
            self.navigate(Path(path))

    def toggle_favorite(self):
        current = str(self.folder)
        saved = folders(self.main.preferences, 'slide-favorites')
        if current in saved:
            saved.remove(current)
        else:
            saved.insert(0, current)
        self.main.preferences.setValue('slide-favorites', saved[:32])
        self._favorites()
        self.star.setText('取消收藏' if current in saved else '☆ 收藏')

    def _open(self, path):
        if self.queue_select.isChecked() and not self.queue.isHidden():
            return
        self.path = path
        self.accept()

    def _card_status(self,count):
        selecting = self.queue_select.isChecked() and not self.queue.isHidden()
        action = '单击选中后按 + 加入；也可加入当前文件夹' if selecting else '单击打开'
        self.status.setText(f'{count} 张 · {action}（最多列出 500 张）')

    def _make_queue(self, parent, layout):
        self.queue_toggle = QToolButton(parent)
        self.queue_toggle.setCheckable(True)
        self.queue_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.queue_toggle.setArrowType(Qt.ArrowType.RightArrow)
        layout.addWidget(self.queue_toggle)
        self.queue = QWidget(parent)
        self.queue.setStyleSheet('QWidget#slideBatchQueue{background:#22262e;} QListWidget{background:#16191e;color:#ecf0f6;}')
        self.queue.setObjectName('slideBatchQueue')
        root = QVBoxLayout(self.queue)
        root.setContentsMargins(5,5,5,5)
        row = QHBoxLayout()
        self.queue_select = QCheckBox('单击切片只选中（不打开）',self.queue)
        root.addWidget(self.queue_select)
        for text,label,action in (('+','加入选中切片或当前文件夹',self.add_selection),
                                  ('−','移除选中的队列条目',self.remove_from_queue),
                                  ('清空','清空队列',self.clear_queue)):
            btn = QPushButton(text,self.queue)
            btn.setToolTip(label)
            btn.clicked.connect(action)
            row.addWidget(btn)
        root.addLayout(row)
        self.queue_items = QListWidget(self.queue)
        self.queue_items.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.queue_items.setFixedHeight(108)
        self.queue_items.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.queue_items.setTextElideMode(Qt.TextElideMode.ElideRight)
        root.addWidget(self.queue_items)
        self.to_converter = QPushButton('送入格式转换队列…',self.queue)
        self.to_converter.clicked.connect(lambda:self.main.choose_conversion(prefill=self.queued_paths()))
        root.addWidget(self.to_converter)
        later = QPushButton('批量分析与脚本 · 第八阶段',self.queue)
        later.clicked.connect(lambda:self.main.show_phase_notice(
            '批量分析与脚本任务','第八阶段预留','后续支持批量运行分割及评分。本阶段仅管理切片与提交本地转换，不执行任何脚本。'))
        root.addWidget(later)
        layout.addWidget(self.queue)
        self.queue.hide()
        self.queue_toggle.toggled.connect(self._show_queue)
        self._queue_count()

    def _show_queue(self,shown):
        self.queue.setVisible(shown)
        self.queue_select.setChecked(shown)
        self.queue_toggle.setArrowType(Qt.ArrowType.DownArrow if shown else Qt.ArrowType.RightArrow)

    def queued_paths(self):
        return tuple(Path(self.queue_items.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(self.queue_items.count()))

    def _queue_count(self):
        count = self.queue_items.count()
        self.queue_toggle.setText(f'批量处理队列 · {count} 张')
        self.to_converter.setEnabled(bool(count))

    def add_selection(self):
        item = self.cards.currentItem() if self.queue_select.isChecked() else None
        self.add_to_queue(Path(item.data(Qt.ItemDataRole.UserRole)) if item else self.folder)

    def add_to_queue(self,path):
        try:
            entries = sorted(path.iterdir(),key=lambda p:p.name.casefold()) if path.is_dir() else [path]
            existing = {str(p).casefold() for p in self.queued_paths()}
            for candidate in entries:
                if candidate.suffix.casefold() not in SLIDE_SUFFIXES or not candidate.is_file():
                    continue
                full = str(candidate.resolve())
                if full.casefold() not in existing:
                    entry = QListWidgetItem(candidate.name,self.queue_items)
                    entry.setData(Qt.ItemDataRole.UserRole,full)
                    entry.setToolTip(full)
                    existing.add(full.casefold())
        except OSError as error:
            self.main._show_error(f'无法读取待加入队列的切片：{error}')
        self._queue_count()

    def remove_from_queue(self):
        for item in self.queue_items.selectedItems():
            self.queue_items.takeItem(self.queue_items.row(item))
        self._queue_count()

    def clear_queue(self):
        self.queue_items.clear()
        self._queue_count()


class QuickSlides(QWidget):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setObjectName('wsiQuickSlides')
        self.setStyleSheet('QWidget#wsiQuickSlides{background:#202329;} QListWidget{background:#16181e;color:#e0e4e9;}')
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 4, 6, 4)
        self.history = QListWidget(self)
        self.history.setFixedWidth(250)
        self.history.setAccessibleName('最近打开的切片目录')
        self.history.itemClicked.connect(self._choose)
        row.addWidget(self.history)
        self.cards = SlideCards(main.runner, self, strip=True)
        self.cards.open_path.connect(lambda path: main.load_slide(path, ask_convert=True))
        self.cards.error.connect(lambda message: main.statusBar().showMessage(message, 4000))
        row.addWidget(self.cards, 1)
        self.hide()

    def remember(self, folder):
        previous = folders(self.main.preferences, 'recent-slide-folders')
        updated = [str(folder), *(p for p in previous if p != str(folder))]
        self.main.preferences.setValue('recent-slide-folders', updated[:20])
        if not self.isHidden():
            self.sync()

    def sync(self):
        self.history.clear()
        for path in folders(self.main.preferences, 'recent-slide-folders'):
            item = QListWidgetItem(path, self.history)
            item.setToolTip(path)
        if self.history.count():
            self.history.setCurrentRow(0)
            self._choose(self.history.item(0))
        else:
            self.cards.clear()

    def _choose(self, item):
        self.cards.load(Path(item.text()))

    def toggle(self, shown):
        self.setVisible(shown)
        if shown:
            self.sync()
        else:
            self.cards.stop()
