"""Slide-local manual markers; µm coordinates, reversible edits, export adapters."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from shapely import intersects_xy
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.io.validation import ValidationReport
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.regions import RegionAnnotation, RegionRole
from spatial_protein_app.wsi.extensions import PointMarkerCategory, PointMarkerRecord, marker_table

PRESETS = (
    ('阳性细胞','#FF2D2D'),('阴性细胞','#2979FF'),('弱阳性','#FFD600'),
    ('中等阳性','#FF9100'),('核分裂像','#00E676'),
)
MAX_MARKERS = 100_000
MAX_CATEGORIES = 256
State = tuple[dict[str,PointMarkerCategory],list[str],dict[str,PointMarkerRecord]]


def _valid_xy(x: float, y: float) -> bool:
    return all(type(v) in (int, float) and 0 <= v < float("inf") for v in (x, y))


class MarkerCounterManager:
    def __init__(self, slide_id: str = '') -> None:
        self.slide_id = slide_id
        self.categories = {f'preset-{i}':PointMarkerCategory(name,color,True,6.)
                           for i,(name,color) in enumerate(PRESETS)}
        self.used = list(self.categories)
        self.records: dict[str,PointMarkerRecord] = {}
        self._undo: list[State] = []
        self._redo: list[State] = []

    def _snapshot(self) -> State:
        return self.categories.copy(),self.used.copy(),self.records.copy()

    def _remember(self) -> None:
        self._undo.append(self._snapshot())
        self._undo[:] = self._undo[-max(3,min(50,250_000//max(1,len(self.records)))):]
        self._redo.clear()

    def history(self, redo: bool = False) -> bool:
        queue,other = (self._redo,self._undo) if redo else (self._undo,self._redo)
        if not queue:
            return False
        other.append(self._snapshot())
        self.categories,self.used,self.records = queue.pop()
        return True

    def category(self, options: PointMarkerCategory, *, key: str | None = None, used: bool = True) -> str:
        options = replace(options,name=options.name.strip())
        if any(k != key and c.name.casefold() == options.name.casefold() for k,c in self.categories.items()):
            raise ValueError('类别名称已存在，请使用不同名称。')
        if key is None and len(self.categories) >= MAX_CATEGORIES:
            raise ValueError('类别数量超过上限。')
        previous = self.categories[key] if key is not None else None
        key = key or uuid4().hex
        self._remember()
        self.categories[key] = options
        if previous is not None:
            self.records.update({uid:replace(r,category=options) for uid,r in self.records.items() if r.category == previous})
        self._set_used(key,used)
        return key

    def _set_used(self, key: str, enabled: bool) -> None:
        if enabled and key not in self.used:
            self.used.append(key)
        elif not enabled and key in self.used:
            self.used.remove(key)

    def set_used(self, key: str, enabled: bool) -> None:
        if key not in self.categories:
            raise ValueError('类别不存在。')
        if (key in self.used) != enabled:
            self._remember()
            self._set_used(key,enabled)

    def delete_category(self, key: str) -> None:
        options = self.categories[key]
        self._remember()
        self._set_used(key,False)
        self.records = {uid:r for uid,r in self.records.items() if r.category != options}
        del self.categories[key]

    def add(self, key: str, x: float, y: float) -> str:
        if key not in self.used or not _valid_xy(x, y) or len(self.records) >= MAX_MARKERS:
            raise ValueError('需要启用类别、使用有效微米坐标，且点位数不能超过十万。')
        uid = uuid4().hex
        self._remember()
        self.records[uid] = PointMarkerRecord(uid,self.categories[key],x,y,self.slide_id)
        return uid

    def move(self, uid: str, x: float, y: float) -> None:
        if not _valid_xy(x, y):
            raise ValueError('点坐标必须是非负有限值。')
        old = self.records[uid]
        if (old.x_um,old.y_um) != (x,y):
            self._remember()
            self.records[uid] = replace(old,x_um=x,y_um=y)

    def delete(self, ids: Iterable[str]) -> None:
        keys = self.records.keys() & set(ids)
        if keys:
            self._remember()
            for uid in keys:
                del self.records[uid]

    def within(self, geometry: BaseGeometry | None = None) -> list[PointMarkerRecord]:
        values = list(self.records.values())
        if geometry is None or not values:
            return values
        xy = np.asarray([(r.x_um,r.y_um) for r in values])
        keep = intersects_xy(geometry,xy[:,0],xy[:,1])
        return [values[i] for i in np.flatnonzero(keep)]

    def to_json(self) -> dict[str,Any]:
        keys = {value:key for key,value in self.categories.items()}
        return {'schema_version':1,'coordinate_unit':'µm','slide_id':self.slide_id,
                'categories':[{**asdict(cat),'id':key} for key,cat in self.categories.items()], 'used':list(self.used),
                'markers':[{'id':r.marker_id,'category_id':keys[r.category],'x_um':r.x_um,'y_um':r.y_um}
                           for r in self.records.values()]}

    @classmethod
    def from_json(cls, data: Any, slide_id: str) -> MarkerCounterManager:
        if (not isinstance(data,dict) or data.get('schema_version') != 1 or data.get('coordinate_unit') != 'µm'
                or data.get('slide_id') != slide_id):
            raise ValueError('标记文件的版本、单位或所属切片与当前切片不匹配。')
        m = cls(slide_id)
        m.categories.clear()
        names: set[str] = set()
        try:
            categories,used,items = (data[k] for k in ('categories','used','markers'))
            if (not all(isinstance(part,list) for part in (categories,used,items))
                    or len(categories) > MAX_CATEGORIES or len(items) > MAX_MARKERS):
                raise ValueError
            for c in categories:
                key = c['id']
                item = PointMarkerCategory(c['name'],c['color'],c['filled'],c['diameter_um'],c.get('line_width_px',2.))
                if not isinstance(key,str) or not key or key in m.categories or item.name.strip().casefold() in names:
                    raise ValueError
                names.add(item.name.strip().casefold())
                m.categories[key] = item
            if len(set(used)) != len(used) or not set(used) <= m.categories.keys():
                raise ValueError
            m.used = used
            for r in items:
                uid,x,y = r['id'],r['x_um'],r['y_um']
                if (not isinstance(uid,str) or not uid or uid in m.records
                        or not _valid_xy(x, y)):
                    raise ValueError
                m.records[uid] = PointMarkerRecord(uid,m.categories[r['category_id']],float(x),float(y),slide_id)
        except (AttributeError,KeyError,TypeError,ValueError,OverflowError) as exc:
            raise ValueError('点位或类别 JSON 无效。') from exc
        return m

    def statistics(self, geom: BaseGeometry, millimetres: bool) -> tuple[float,int,float,list[tuple[str,int,float,float]]]:
        area = geom.area / (1e6 if millimetres else 1)
        if area <= 0:
            raise ValueError('点位密度需要有效的面积作用域。')
        counts: dict[str,int] = {}
        points = self.within(geom)
        for r in points:
            name = r.category.name
            counts[name] = counts.get(name,0)+1
        n = len(points)
        rows = [(cat.name,c,100*c/n if n else 0.,c/area)
                for cat in self.categories.values() for c in [counts.get(cat.name,0)]]
        return float(area),n,n/area,rows

    def dataset(self, path: Path, geometry: BaseGeometry) -> SpatialDataset:
        frame,mapping = marker_table(self.within(geometry))
        if frame.empty:
            raise ValueError('当前范围没有手动点位。')
        frame = frame.rename(columns={'marker_id':'CellID','x_um':'X_um','y_um':'Y_um'})
        mapping.update(x='X_um',y='Y_um',cell_id='CellID')
        tissue = RegionAnnotation(RegionRole.TISSUE,geometry,(),1,tuple(geometry.bounds))
        return SpatialDataset(frame,mapping,{},'µm',path,None,ValidationReport(len(frame),len(frame)),
                              metadata={'source_format':'WSI_MANUAL_MARKERS'},regions={'tissue':tissue})
