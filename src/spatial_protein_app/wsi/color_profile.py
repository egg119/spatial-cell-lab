"""Local-only, validated display profiles; never writes a slide or its index."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from spatial_protein_app.wsi.readers import SlideReader
from spatial_protein_app.wsi.tiles import ChannelDisplay

PROFILE_SUFFIX = '.color-adjust.json'
MAX_PROFILE_BYTES = 64*1024
RGB = re.compile(r'#[0-9A-Fa-f]{6}')


def _path(path: Path) -> Path:
    if not path.name.casefold().endswith(PROFILE_SUFFIX) or path.is_symlink():
        raise ValueError(f'色彩文件必须是独立的 {PROFILE_SUFFIX} 文件。')
    return path


def _signature(reader: SlideReader) -> dict[str, object]:
    info = reader.info
    identity = getattr(reader,'slide_id',None)
    if not identity:
        # Small bounded fingerprint for formats without a slide ID. It ties
        # the profile to this revision without ever decoding image data.
        with reader.path.open('rb') as f:
            size = f.seek(0,os.SEEK_END)
            f.seek(0)
            first = f.read(32768)
            f.seek(max(0,size-32768))
            last = f.read(32768)
        identity = hashlib.sha256(str(size).encode('ascii')+b'\0'+first+last).hexdigest()
    return {'id':identity,'size':list(info.sizes[0]),'channels':list(info.channels),
            'ceiling':info.white,'composite':info.composite}


def _decode(path: Path, reader: SlideReader) -> tuple[tuple[ChannelDisplay, ...],int | None]:
    with _path(path).open('rb') as f:
        body = f.read(MAX_PROFILE_BYTES+1)
    if len(body) > MAX_PROFILE_BYTES:
        raise ValueError('色彩配置超过大小预算。')
    return _decode_payload(json.loads(body.decode('utf-8-sig')),reader)


def _decode_payload(payload: object, reader: SlideReader) -> tuple[tuple[ChannelDisplay, ...],int | None]:
    if (not isinstance(payload,dict) or payload.get('format') != 'spca-color-adjust'
            or type(payload.get('version')) is not int or payload.get('version') != 1
            or payload.get('slide') != _signature(reader)):
        raise ValueError('色彩配置格式无效，或不属于当前切片。')
    settings = payload.get('settings')
    count = 1 if reader.info.composite else len(reader.info.channels)
    if not isinstance(settings,list) or len(settings) != count:
        raise ValueError('色彩配置通道数量不匹配。')
    gray = payload.get('grayscale')
    if gray is not None and (type(gray) is not int or reader.info.composite or not 0 <= gray < count):
        raise ValueError('灰度通道无效。')
    controls: list[ChannelDisplay] = []
    ceiling = reader.info.white
    for control in settings:
        if not isinstance(control,dict):
            raise ValueError('无效的分通道配置。')
        black,white,gamma,brightness,contrast,color,enabled = (
            control.get(key) for key in ('black','white','gamma','brightness','contrast','color','enabled'))
        if (type(black) is not int or type(white) is not int or not 0 <= black < white <= ceiling
                or not isinstance(gamma,(int,float)) or isinstance(gamma,bool) or not math.isfinite(gamma) or not .05 <= gamma <= 4.
                or type(brightness) is not int or not 0 <= brightness <= 200
                or type(contrast) is not int or not 0 <= contrast <= 200 or type(enabled) is not bool
                or color is not None and (not isinstance(color,str) or not RGB.fullmatch(color))):
            raise ValueError('色彩配置含越界或非有限数值。')
        controls.append(ChannelDisplay(enabled,brightness,contrast,black/ceiling,white/ceiling,float(gamma),color))
    return tuple(controls),gray


def write_color_profile(path: Path, reader: SlideReader, controls: tuple[ChannelDisplay, ...], gray: int | None) -> None:
    target = _path(path)
    ceiling = reader.info.white
    payload = {'format':'spca-color-adjust','version':1,'slide':_signature(reader),'grayscale':gray,
               'settings':[{'black':round(c.low*ceiling),'white':round(c.high*ceiling),'gamma':c.gamma,
                            'brightness':c.brightness,'contrast':c.contrast,'color':c.color,'enabled':c.enabled}
                           for c in controls]}
    _decode_payload(payload,reader)
    temp: Path | None = None
    try:
        with NamedTemporaryFile(mode='w',encoding='utf-8',suffix='.partial',prefix='.color-',dir=target.parent,
                                delete=False) as f:
            temp = Path(f.name)
            json.dump(payload,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.write('\n')
        os.replace(temp,target)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def read_color_profile(path: Path, reader: SlideReader) -> tuple[tuple[ChannelDisplay, ...],int | None]:
    try:
        return _decode(path,reader)
    except (UnicodeError,OverflowError,RecursionError) as error:
        raise ValueError('无法读取色彩配置。') from error
