"""GUI-owned lifetime and five-region LRU for background image extraction."""

from collections import OrderedDict
from hashlib import blake2b
from time import perf_counter

from PySide6.QtCore import QObject, Signal

from spatial_protein_app.services.task_runner import CancellableTask
from spatial_protein_app.ui.lifecycle import retire_task
from spatial_protein_app.wsi.roi_cell_extractor import black_levels, extract_roi_spatial_dataset


def _geometry_hash(record):
    return blake2b(record.geometry.wkb,digest_size=16).digest()


class RoiExtraction(QObject):
    changed = Signal()
    progress_changed = Signal(int,str)

    def __init__(self,main):
        super().__init__(main)
        self.main = main
        self.cache = OrderedDict()
        self.key = None
        self.generation = 0
        self.task = None
        self.dataset = None
        self.error = ''
        self.elapsed_ms = None
        self.percent = 0
        self.message = ''

    def cancel(self,*,notify=True):
        changed = self.key is not None
        self.generation += 1
        retire_task(self.task)
        self.task = self.key = self.dataset = self.elapsed_ms = None
        self.percent,self.message,self.error = 0,'',''
        if notify and changed:
            self.changed.emit()

    def request(self,reader,coordinates,record,annotations,states):
        if reader is None or not coordinates.calibrated:
            self.cancel(notify=False)
            self.error = '请先打开并校准切片。'
            self.changed.emit()
            return
        records = tuple(annotations)
        tumor = tuple((r.annotation_id,r.name,_geometry_hash(r)) for r in records
                      if r.drawn and r.role == 'Tumor' and r.area_um2 > 0)
        try:
            source = reader.path.stat()
            revision = source.st_mtime_ns, source.st_size
        except OSError:
            revision = id(reader)
        key = (reader.path,revision,record.annotation_id,record.name,_geometry_hash(record),
               black_levels(reader,states),coordinates,tumor)
        if key == self.key:
            return
        self.cancel(notify=False)
        self.key = key
        generation = self.generation
        if key in self.cache:
            self.cache.move_to_end(key)
            self.dataset = self.cache[key]
            self.elapsed_ms = 0.
            self.changed.emit()
            return
        start = perf_counter()
        self.percent,self.message = 0,'正在自动提取当前选中区域的细胞与蛋白表达数据…'

        def work(cancel,progress):
            return extract_roi_spatial_dataset(reader,coordinates,record,records,states,cancel,progress)

        task = CancellableTask(work)
        self.task = task

        def current():
            return generation == self.generation and self.main.reader is reader and not self.main.closing

        def update(percent,message):
            if current() and self.task is task and self.dataset is None:
                self.percent,self.message = percent,message
                self.progress_changed.emit(percent,message)

        def done(dataset):
            if not current():
                return
            self.elapsed_ms = (perf_counter()-start)*1000
            self.task = None
            self.dataset = dataset
            self.cache[key] = dataset
            while len(self.cache) > 5:
                self.cache.popitem(last=False)
            self.changed.emit()

        def error(message,_trace):
            if current():
                self.task = None
                self.error = message
                self.changed.emit()

        task.signals.progress.connect(update)
        task.signals.result.connect(done)
        task.signals.error.connect(error)
        self.main.runner.pool.start(task,1)
        self.changed.emit()
