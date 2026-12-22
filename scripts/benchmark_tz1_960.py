# -*- coding: utf-8 -*-
"""Fresh CPU comparison: current pipeline vs 960px long-side resize before each PaddleOCR call."""
from __future__ import annotations

import csv
import json
import os
import statistics
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from scripts.evaluate import tz1_heat_score, tz1_normalize, tz1_status
from src.engines import build_engine
from src.pipeline import Pipeline, PipelineConfig
from src.postprocessing import extract_fields

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "reports" / "tz1-ocr-validation-benchmark.csv"
REFS = ROOT / "data" / "tz1" / "references.csv"
OUT = ROOT / "reports" / "tz1-ocr-960-per-frame.csv"
SUMMARY = ROOT / "reports" / "tz1-ocr-960-summary.json"
IMAGES = Path(os.getenv("IMAGES_DIR", str(ROOT.parent / "Проект создание системы автоматического считывания маркировки продукции (буквенные и цифровые изображения)")))


class CountingEngine:
    def __init__(self, engine, max_side: int | None):
        self.engine = engine
        self.max_side = max_side
        self.calls: list[tuple[int, int, int, int]] = []
        self.errors: list[str] = []

    def readtext(self, image: np.ndarray, **kwargs):
        h, w = image.shape[:2]
        if self.max_side is not None and max(h, w) > self.max_side:
            scale = self.max_side / max(h, w)
            image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        self.calls.append((h, w, image.shape[0], image.shape[1]))
        try:
            return self.engine.readtext(image, **kwargs)
        except Exception as exc:  # noqa: BLE001 - benchmark records failures separately
            self.errors.append(repr(exc))
            raise

    def detect(self, image: np.ndarray):
        return self.engine.detect(image)

    def reset(self):
        self.calls = []
        self.errors = []


def shape_text(calls):
    return ";".join(f"{h}x{w}->{rh}x{rw}" for h, w, rh, rw in calls)


def main() -> None:
    bench = pd.read_csv(BENCH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    refs = pd.read_csv(REFS, dtype=str, keep_default_na=False, encoding="utf-8-sig").set_index("filename")
    assert len(bench) == 9, len(bench)
    assert bench.filename.is_unique
    for row in bench.itertuples():
        assert row.filename in refs.index, row.filename
        assert refs.loc[row.filename, "split"] == "validation", (row.filename, refs.loc[row.filename, "split"])
    assert list(bench.marking_format) == ["В", "В", "В", "V", "V", "V", "Z", "Z", "Z"]

    engine = build_engine("paddle")
    config = PipelineConfig()
    wrappers = {
        "baseline": CountingEngine(engine, None),
        "960": CountingEngine(engine, 960),
    }
    pipelines = {name: Pipeline(wrapper, config) for name, wrapper in wrappers.items()}
    images = {}
    for row in bench.itertuples():
        image = cv2.imdecode(np.fromfile(str(IMAGES / row.filename), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert image is not None, row.filename
        images[row.filename] = image

    warmup = {}
    for variant, pipeline in pipelines.items():
        wrapper = wrappers[variant]
        first = images[bench.iloc[0].filename]
        result = pipeline.recognize(first)
        warmup[variant] = {
            "calls": len(wrapper.calls),
            "elapsed": result.elapsed_seconds,
            "shapes": shape_text(wrapper.calls),
            "errors": list(wrapper.errors),
        }
        wrapper.reset()

    rows = []
    for variant, pipeline in pipelines.items():
        wrapper = wrappers[variant]
        for row in bench.itertuples():
            result = pipeline.recognize(images[row.filename])
            heat, sheet = extract_fields(result.lines)
            status = tz1_status(result, heat, sheet)
            hs = tz1_heat_score(row_ref_heat := refs.loc[row.filename, "ref_heat"], heat, row.marking_format)
            ref_sheet = refs.loc[row.filename, "ref_sheet"]
            sheet_ok = tz1_normalize(sheet) == tz1_normalize(ref_sheet)
            rows.append(
                {
                    "variant": variant,
                    "filename": row.filename,
                    "marking_format": row.marking_format,
                    "split": "validation",
                    "ref_heat": row_ref_heat,
                    "ref_sheet": ref_sheet,
                    "heat": heat,
                    "sheet": sheet,
                    "status": status,
                    "confidence": result.confidence,
                    "elapsed_seconds": result.elapsed_seconds,
                    "ocr_calls": len(wrapper.calls),
                    "input_shape": f"{images[row.filename].shape[1]}x{images[row.filename].shape[0]}",
                    "call_shapes": shape_text(wrapper.calls),
                    "heat_visible_ok": int(hs["visible_ok"]),
                    "heat_full_ok": int(hs["full_ok"]),
                    "sheet_ok": int(sheet_ok),
                    "both_visible_ok": int(hs["visible_ok"] and sheet_ok),
                    "both_full_ok": int(hs["full_ok"] and sheet_ok),
                    "source": "fresh",
                }
            )
            wrapper.calls = []
            wrapper.errors = []

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT, index=False, encoding="utf-8")

    labels = pd.read_csv(BENCH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    both_readable = set(labels[labels.frame_readability == "readable"].filename)
    groups = {"all": sorted(set(frame.filename)), "both_readable": sorted(both_readable)}

    def metric(subset, variant, key):
        part = frame[(frame.variant == variant) & frame.filename.isin(subset)]
        return int(part[key].sum()), len(part)

    summary = {"fresh": True, "config": str(config), "warmup": warmup, "frames": {}}
    for variant in ("baseline", "960"):
        part = frame[frame.variant == variant]
        summary["frames"][variant] = {
            "n": len(part),
            "ocr_calls": int(part.ocr_calls.sum()),
            "median_seconds": float(part.elapsed_seconds.median()),
            "mean_seconds": float(part.elapsed_seconds.mean()),
            "max_seconds": float(part.elapsed_seconds.max()),
            "within_5s": int((part.elapsed_seconds <= 5).sum()),
            "input_shapes": sorted(set(part.input_shape)),
            "call_shapes": sorted(set(part.call_shapes)),
        }

    summary["accuracy"] = {}
    for group, subset in groups.items():
        summary["accuracy"][group] = {}
        for variant in ("baseline", "960"):
            summary["accuracy"][group][variant] = {
                key: metric(subset, variant, key) for key in ("heat_visible_ok", "heat_full_ok", "sheet_ok", "both_visible_ok", "both_full_ok")
            }

    lost, gained = [], []
    indexed = {(r.variant, r.filename): r for r in frame.itertuples()}
    for name in bench.filename:
        a, b = indexed[("baseline", name)], indexed[("960", name)]
        for key in ("heat_visible_ok", "heat_full_ok", "sheet_ok", "both_visible_ok", "both_full_ok"):
            if getattr(a, key) and not getattr(b, key):
                lost.append({"filename": name, "field": key, "baseline": getattr(a, "heat" if key.startswith("heat") else "sheet"), "resized": getattr(b, "heat" if key.startswith("heat") else "sheet")})
            if getattr(b, key) and not getattr(a, key):
                gained.append({"filename": name, "field": key, "baseline": getattr(a, "heat" if key.startswith("heat") else "sheet"), "resized": getattr(b, "heat" if key.startswith("heat") else "sheet")})
    summary["lost"] = lost
    summary["gained"] = gained
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
