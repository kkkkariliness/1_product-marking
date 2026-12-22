"""Локальное распознавание на CPU. Входом служат только пиксели."""
import re
import time
from dataclasses import replace

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from src.pipeline import RecognitionResult
from src.row_retry import proposals, apply_retry
from src.postprocessing import extract_fields, postprocess_lines
from src.preprocessing import connect_dots, mask_overlay


def create_engine():
    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1, text_score=0.25)


def read_orientations(engine, image):
    prepared = connect_dots(mask_overlay(image), "dilate3")
    for turns in range(4):
        data, _ = engine(np.rot90(prepared, turns).copy())
        yield turns, data or []


def deskew(gray):
    # Максимум концентрации светлых точек вдоль строк.
    small = cv2.resize(gray, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    bright = cv2.subtract(small, cv2.GaussianBlur(small, (0, 0), 5))

    def rotate(img, angle):
        h, w = img.shape
        m = cv2.getRotationMatrix2D((w/2, h/2), float(angle), 1)
        m[:, 2] += [w*.25, h*.25]
        return cv2.warpAffine(img, m, (int(w*1.5), int(h*1.5))), m

    def score(a):
        s = rotate(bright, a)[0].sum(axis=1).astype(float)
        return s @ s, a

    _, a = max(score(i) for i in range(-40, 41, 2))
    _, a = max(score(i) for i in np.arange(a-2, a+2, .5))
    return rotate(gray, a)


def normalize(text):
    text = postprocess_lines([text])[0]
    text = re.sub(r"(20\d{2}[- ]?В\d{6})(?:[123]00|1C0)\b", r"\1", text)
    text = re.sub(r"(?<=\d)([VZ]\d{5})", r" \1", text)
    return re.sub(r"([VZ]\d{5})\s*(\d{4})\s*(\d{1,2})?\s*$",
                  lambda m: " ".join(m.groups("")).strip(), text)


def candidate(data, angle, regions):
    raw = "\n".join(d[1] for d in data)
    lines = [normalize(d[1]) for d in data]
    # Раздельные рамки на одной строке могут содержать код, партию и лист.
    joined_score = 1.
    for i, line in enumerate(lines.copy()):
        if not re.search(r"[VZ]\d{5}", line):
            continue
        x, y = np.mean(data[i][0], axis=0)
        height = np.ptp(np.asarray(data[i][0])[:, 1])
        right = sorted((np.mean(q, axis=0)[0], t) for q, t, _ in data
                       if np.mean(q, axis=0)[0] > x and abs(np.mean(q, axis=0)[1]-y) < height*.65
                       and re.fullmatch(r"\s*\d{1,6}\s*", t))
        if right:
            joined_score = min(float(c) for _, t, c in data if t in {part for _, part in right})
        lines[i] = normalize(" ".join([line]+[t for _, t in right]))
    heat, sheet = extract_fields(lines)
    scores = {}
    for key, value in (("heat", heat), ("sheet", sheet)):
        scores[key] = min((float(c) for line, (_, _, c) in zip(lines, data)
                           if value and value.replace("-", "") in re.sub(r"[- ]", "", line)), default=0.)
    if heat.startswith(("V", "Z")):
        scores["heat"] = min(.69, scores["heat"])
    scores["sheet"] = min(joined_score, scores["sheet"])
    rank = (bool(heat)+bool(sheet), "-" in heat, sum(scores.values()),
            sum(c * sum(ch.isdigit() for ch in t) for _, t, c in data))
    return rank, RecognitionResult(raw, tuple(lines), min(scores.values()), angle, 0,
                                    raw, regions, scores)


def extend_row(engine, image, data):
    """Перечитать правый край строки, если детектор обрезал короткий лист."""
    for index, (quad, text, _) in enumerate(data):
        code = re.search(r"[VZ]\d{5}", text)
        if not code or not re.fullmatch(r"\s*\d{4}\s*", text[code.end():]):
            continue
        p = np.float32(quad)
        w, h = np.linalg.norm(p[1]-p[0]), np.linalg.norm(p[3]-p[0])
        if h < 4 or w < h:
            continue
        target = np.float32([[0,0], [w,0], [w,h], [0,h]])
        transform = cv2.getPerspectiveTransform(p, target)
        crop = cv2.warpPerspective(image, transform, (int(w+2.9*h), int(h)))
        results = engine(crop, use_det=False, use_cls=False)[0]
        if results:
            value, score = results[0]
            if re.search(code[0]+r"\d{5,6}$", value.replace(" ", "")):
                p[[1,2]] += (p[1]-p[0]) * (2.9*h/w)
                data[index] = (p.tolist(), value, score)


def retry_slanted(engine, image, data):
    """Повторно прочитать наклонную маркировку В с полями вокруг строки плавки."""
    anchors = []
    for quad, text, _ in data:
        if not re.search(r"\d{2,4}[- ]?[BВ8]\d{5,}", text):
            continue
        points = np.float32(quad)
        dx, dy = points[1] - points[0]
        angle = round(float(np.degrees(np.arctan2(dy, dx))))
        if 5 <= abs(angle) <= 45 and dx > 0:
            anchors.append((np.hypot(dx, dy), angle, points))
    if not anchors:
        return None
    width, angle, points = max(anchors, key=lambda a: a[0])
    center = points.mean(axis=0)
    # Для строки длиной около 450 пикселей оставляем запас с обеих сторон.
    scale = 450 / width if width > 500 or width < 360 else 1.0
    matrix = cv2.getRotationMatrix2D(tuple(map(float, center)), angle, float(scale))
    matrix[:, 2] += [320, 180] - center
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    crop = cv2.warpAffine(gray, matrix, (640, 360))
    joined = cv2.dilate(crop, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    rows = engine(255-joined, use_cls=False)[0] or []
    inverse = cv2.invertAffineTransform(matrix)
    h, w = gray.shape
    boxes = [(cv2.transform(np.float32([q]), inverse)[0]/[w, h]).tolist() for q, _, _ in rows]
    rank, result = candidate(rows, (-angle) % 360, boxes)
    heat, _ = extract_fields(result.lines)
    if "В" not in heat:
        return None
    return rank, result


def result_fields(result):
    heat, sheet = extract_fields(result.lines)
    return (heat or result.retry_fields.get("heat", ""),
            sheet or result.retry_fields.get("sheet", ""))


def result_rank(result):
    heat, sheet = result_fields(result)
    return (bool(heat) + bool(sheet), "-" in heat,
            sum(result.field_confidence.values()))


def restore_rotation(result, turns):
    if not turns:
        return result
    transforms = {
        1: lambda x, y: (1-y, x),
        2: lambda x, y: (1-x, 1-y),
        3: lambda x, y: (y, 1-x),
    }
    transform = transforms[turns]
    regions = [[list(transform(x, y)) for x, y in quad]
               for quad in result.regions]
    return replace(result, angle=(result.angle-90*turns) % 360,
                   regions=regions)


class LocalOCR:
    def __init__(self):
        self.engine = create_engine()

    def recognize(self, image):
        started = time.perf_counter()
        best = self.compare(image)[1]
        heat, sheet = result_fields(best)
        if not heat or not sheet:
            for turn in (1, 2, 3):
                candidate_result = self.compare(np.rot90(image, turn).copy())[1]
                candidate_result = restore_rotation(candidate_result, turn)
                if result_rank(candidate_result) > result_rank(best):
                    best = candidate_result
                heat, sheet = result_fields(best)
                if "В" in heat and sheet:
                    break
        return replace(best, elapsed_seconds=time.perf_counter()-started)

    def compare(self, image):
        start = time.perf_counter()
        h, w = image.shape[:2]
        masked = mask_overlay(image)
        standard = connect_dots(masked, "dilate3")
        choices = []
        if min(h, w) < 30 or np.ptp(image) < 4:
            empty = candidate([], 0, [])[1]
            return empty, empty, {}
        data = self.engine(standard)[0] or []
        first = data
        choices.append(candidate(data, 0, [(np.array(q)/[w,h]).tolist() for q, _, _ in data]))
        if choices[0][0][0] < 2:
            retry = retry_slanted(self.engine, masked, data)
            if retry is not None:
                choices.append(retry)
        if max(rank[0] for rank, _ in choices) < 2:
            gray = np.rot90(cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)).copy()
            aligned, matrix = deskew(gray)
            inverse = cv2.invertAffineTransform(matrix)
            previous = []
            for k in (5, 8):
                joined = cv2.dilate(aligned, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k,k)))
                data = self.engine(255-joined, use_cls=False)[0] or []
                extend_row(self.engine, 255-joined, data)
                boxes = []
                for quad, _, _ in data:
                    points = cv2.transform(np.float32([quad]), inverse)[0]
                    boxes.append([[1-float(y)/w, float(x)/h] for x,y in points])
                if previous:
                    # Дополняем обрезанную строку коротким фрагментом второго прохода.
                    extra = [(d, b) for d, b in zip(data, boxes) if re.fullmatch(r"\d{1,2}", d[1].strip())]
                    if extra:
                        choices.append(candidate(previous + [d for d, _ in extra], 270,
                                                 prior_boxes + [b for _, b in extra]))
                previous, prior_boxes = data, boxes
                choices.append(candidate(data, 270, boxes))
                if choices[-1][0][0] == 2:
                    break
            if max(rank[0] for rank, _ in choices) == 0:
                data = self.engine(np.rot90(standard, 3).copy())[0] or []
                choices.append(candidate(data, 90, [[[y/w, 1-x/h] for x,y in q] for q, _, _ in data]))
        base = replace(max(choices, key=lambda pair: pair[0])[1], elapsed_seconds=time.perf_counter()-start)
        options = proposals(self.engine, masked, first, base)
        current = apply_retry(base, options)
        return base, replace(current, elapsed_seconds=time.perf_counter()-start), options

