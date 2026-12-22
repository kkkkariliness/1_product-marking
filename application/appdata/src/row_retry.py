"""Повторное чтение строк без детектора. Доступны только пиксели и ответ OCR."""
import re
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np

from src.postprocessing import extract_fields
from src.supplements import supplements


def consistent(options):
    counts = Counter(value for value, _, _ in options)
    if not counts:
        return None
    value, votes = counts.most_common(1)[0]
    if votes < 2 or votes * 2 <= len(options):
        return None
    return next(item for item in options if item[0] == value)


def read_strip(engine, gray, quad, bounds, kernels):
    # Приводим строку к высоте 48 px, оставляем запас на обрезанные символы.
    p = np.float32(quad)
    w, h = gray.shape[1], gray.shape[0]
    if np.linalg.norm(p[1]-p[0]) < np.linalg.norm(p[3]-p[0]):
        p = p[[3,0,1,2]]
    width = np.linalg.norm(p[1]-p[0])
    height = np.linalg.norm(p[3]-p[0])
    if height < 12 or width < 4*height:
        return
    x0,y0,x1,y1 = bounds
    target = np.float32([[0,0],[420,0],[420,48],[0,48]]) - np.float32([x0,y0])
    matrix = cv2.getPerspectiveTransform(p, target)
    corner = np.float32([[[0,0],[x1-x0,0],[x1-x0,y1-y0],[0,y1-y0]]])
    box = cv2.perspectiveTransform(corner, np.linalg.inv(matrix))[0]
    crop = cv2.warpPerspective(gray, matrix, (x1-x0,y1-y0))
    for k in kernels:
        brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
        lines = engine(255-cv2.dilate(crop,brush), use_det=False, use_cls=False)[0]
        if lines:
            yield lines[0][0].strip(), (box/[w,h]).tolist()


def proposals(engine, masked, first, result):
    heat, sheet = supplements(result.text, *extract_fields(result.lines))
    if heat and sheet:
        return {}
    gray = cv2.cvtColor(masked,cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    options = {"heat":[], "sheet":[]}
    anchors = [q for q,t,c in first if re.search(r"\d{2,4}[-. ][BВ89]\d{5,}",t)]
    if len(anchors)==1 and (not heat or "В" in heat):
        q = anchors[0]
        if not sheet:
            for bounds in [(-13,48,293,96),(-15,43,305,101)]:
                for text,box in read_strip(engine,gray,q,bounds,(3,5)):
                    m = re.fullmatch(r"(\d{5})[ .·-]+(\d{4})",text)
                    if m:
                        options["sheet"].append((m[1]+m[2],text,box))
        if not heat:
            for text,box in read_strip(engine,gray,q,(-18,-1,435,49),(3,5,7)):
                m = re.fullmatch(r"(20\d{2})[-. ][BВ8](\d{6})(?: *[123]00)?", text)
                if m:
                    options["heat"].append((m[1]+"-В"+m[2],text,box))
    elif not sheet and "В" not in heat:
        for line,region in zip(result.text.splitlines(),result.regions):
            if not re.search(r"[VZ]\d{4}|\d{9}",line) or re.search(r"[PР*]",line):
                continue
            q = np.float32(region)*[w,h]
            for bounds in [(-10,-2,445,50),(-8,-2,530,50)]:
                for text,box in read_strip(engine,gray,q,bounds,(4,6,8)):
                    m = re.search(r"([VZ]\d{5})[ .-]?\d{4}[ .:]?(\d{1,2})$",text.replace(" ",""))
                    if m and (not heat or heat.endswith(m[1])):
                        if not heat:
                            options["heat"].append((m[1],text,box))
                        options["sheet"].append((m[2],text,box))
            break
    return options


def apply_retry(result, options):
    selected = {k:consistent(v) for k,v in options.items()}
    selected = {k:v for k,v in selected.items() if v}
    if not selected:
        return result
    raw = result.text
    boxes = list(result.regions)
    for _,text,box in selected.values():
        if text not in raw.splitlines():
            raw += "\n"+text
            boxes.append(box)
    return replace(result, raw_text=raw, regions=boxes,
                   retry_fields={k:v[0] for k,v in selected.items()})

