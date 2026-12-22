import argparse
import ast
import os
import re
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.app import LOW_CONFIDENCE, classify
from src.config import DATA_DIR, IMAGES_DIR, PROJECT_ROOT
from src.engines import build_engine
from src.metrics import cer, hit_rate, noise_floor_heat_cer, score_image
from src.pipeline import Pipeline, PipelineConfig
from src.postprocessing import extract_fields, postprocess_lines
from src.readability import ReadabilityStore, without_unreadable

REPORTS_DIR = PROJECT_ROOT / "reports"
SEED = 42
ROTATED_DIR = DATA_DIR / "rotated"

TZ1_DIR = DATA_DIR / "tz1"
TZ1_FORMATS = ("В", "V", "Z")
# TZ1: эталон V/Z на листе без года; сравнение — полное поле, не фрагмент.
TZ1_YEARLESS_FORMATS = {"V", "Z"}
TZ1_READABILITY_VALUES = ("readable", "partial", "unreadable")
TZ1_DEFAULT_IMAGES = PROJECT_ROOT.parent / "Проект создание системы автоматического считывания маркировки продукции (буквенные и цифровые изображения)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the OCR pipeline on filename-derived references")
    parser.add_argument("--rescore", help="only print the summary of an existing reports/<name>.csv")
    parser.add_argument("--name", default="unnamed", help="experiment name, used for the output file")
    parser.add_argument("--split", choices=("tune", "test", "validation"), default="tune")
    parser.add_argument("--final", action="store_true", help="required to touch the test split (stage 5 only)")
    parser.add_argument("--per-format", type=int, default=40, help="images per marking format (same sample every run)")
    parser.add_argument("--tz1", action="store_true", help="evaluate TZ1 Permyakova data/tz1 fields (validation only)")
    parser.add_argument("--frames", nargs="*", default=None, help="TZ1: explicit validation filenames; must all be split=validation")
    parser.add_argument("--readability-csv", type=Path, default=None, help="TZ1: CSV with heat/sheet readability labels")
    parser.add_argument("--reuse", type=Path, default=None, help="TZ1: reuse saved per-frame OCR rows from this CSV")
    parser.add_argument("--rotations", default="0,90,180,270", help="comma-separated angles to try")
    parser.add_argument("--clahe", action="store_true")
    parser.add_argument("--no-mask", action="store_true", help="do not blank the camera overlay")
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--no-postprocess", dest="postprocess", action="store_false", help="skip text post-processing")
    parser.add_argument("--dots", choices=("none", "dilate3", "close5"), default="dilate3", help="join dots of stamped marking")
    parser.add_argument("--formats", default="В,V,Z", help="comma-separated marking formats to evaluate")
    parser.add_argument("--refine-side", type=int, default=0, help="second pass: re-read the found text region enlarged to this many pixels")
    parser.add_argument("--exclude-unreadable", action="store_true", help="drop images marked unreadable in data/readability.csv")
    parser.add_argument("--rotated", action="store_true", help="evaluate the rotated copies from data/rotated_manifest.csv")
    parser.add_argument("--engine", choices=("easyocr", "paddle"), default="paddle")
    parser.add_argument("--crop", action="store_true", help="crop to detected text and upscale before recognition")
    parser.add_argument("--crop-side", type=int, default=1600)
    parser.add_argument("--readtext", nargs="*", default=[], help="extra EasyOCR options as key=value, e.g. mag_ratio=2")
    parser.add_argument("--allowlist", default=None, help="restrict EasyOCR to these characters")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> PipelineConfig:
    options = {"allowlist": args.allowlist} if args.allowlist else {}
    for item in args.readtext:
        key, value = item.split("=", 1)
        options[key] = ast.literal_eval(value)
    return PipelineConfig(
        mask_overlay=not args.no_mask,
        clahe=args.clahe,
        dots="" if args.dots == "none" else args.dots,
        rotations=tuple(int(angle) for angle in args.rotations.split(",")),
        min_confidence=args.min_confidence,
        crop_to_text=args.crop,
        refine_side=args.refine_side,
        postprocess=args.postprocess,
        crop_target_side=args.crop_side,
        readtext_options=options,
    )


def load_sample(split: str, per_format: int, formats: list) -> pd.DataFrame:
    references = pd.read_csv(DATA_DIR / "references.csv", dtype=str)
    pool = references[(references.split == split) & references.marking_format.isin(formats)]
    parts = [
        group.sample(n=min(per_format, len(group)), random_state=SEED)
        for _, group in pool.groupby("marking_format")
    ]
    return pd.concat(parts).reset_index(drop=True)


def load_rotated_sample(split: str, per_format: int, formats: list) -> pd.DataFrame:
    manifest = pd.read_csv(DATA_DIR / "rotated_manifest.csv", dtype=str)
    references = pd.read_csv(DATA_DIR / "references.csv", dtype=str)
    sources = references[references.filename.isin(manifest.source_filename) & references.marking_format.isin(formats)]
    sources = sources[sources.split == split]
    chosen = pd.concat(
        [group.sample(n=min(per_format, len(group)), random_state=SEED) for _, group in sources.groupby("marking_format")]
    )
    rows = manifest[manifest.source_filename.isin(chosen.filename)].merge(
        chosen, left_on="source_filename", right_on="filename"
    )
    rows["image_path"] = [str(ROTATED_DIR / path) for path in rows.rotated_path]
    rows["applied_rotation"] = rows.angle
    return rows.sort_values(["marking_format", "filename", "applied_rotation"]).reset_index(drop=True)


def apply_readability_filter(results: pd.DataFrame, exclude: bool) -> pd.DataFrame:
    if not exclude:
        return results
    unreadable = ReadabilityStore(DATA_DIR / "readability.csv").unreadable()
    kept = without_unreadable(results, unreadable)
    print(f"excluded as unreadable: {len(results) - len(kept)} of {len(results)}")
    return kept


def summarize(results: pd.DataFrame) -> None:
    def row(group: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "n": len(group),
                "CER_all": cer(group.edits.sum(), group.length.sum()),
                "CER_heat": cer(group.heat_edits.sum(), group.heat_length.sum()),
                "CER_sheet": cer(group.sheet_edits.sum(), group.sheet_length.sum()),
                "heat_hit2": hit_rate(group.heat_edits.tolist()),
                "heat_noise": noise_floor_heat_cer(
                    group.ref_heat.tolist(), [text.split(" | ") if text else [] for text in group.ocr_text]
                ),
                "empty": (group.ocr_text == "").mean(),
                "t_mean": group.elapsed.mean(),
                "t_max": group.elapsed.max(),
            }
        )

    by_format = pd.DataFrame({name: row(group) for name, group in results.groupby("marking_format")}).T
    overall = row(results).to_frame("ALL").T
    print(pd.concat([by_format, overall]).round(3).to_string())
    print(f"median time: {statistics.median(results.elapsed):.2f}s")
    if "applied_rotation" in results and results.applied_rotation.nunique() > 1:
        print("by applied rotation:")
        print(
            results.groupby("applied_rotation")
            .apply(
                lambda group: pd.Series(
                    {
                        "n": len(group),
                        "CER_heat": cer(group.heat_edits.sum(), group.heat_length.sum()),
                        "heat_hit2": hit_rate(group.heat_edits.tolist()),
                    }
                ),
                include_groups=False,
            )
            .round(3)
            .to_string()
        )


def rescore(name: str, postprocess: bool = False, exclude_unreadable: bool = False) -> None:
    """Recompute scores from the saved OCR text against the current references.csv."""
    report = pd.read_csv(REPORTS_DIR / f"{name}.csv", dtype=str).fillna("")
    references = pd.read_csv(DATA_DIR / "references.csv", dtype=str)[["filename", "ref_heat", "ref_sheet"]]
    report = report[["filename", "marking_format", "ocr_text", "angle", "elapsed"]].merge(references, on="filename")
    rows = []
    for item in report.itertuples():
        lines = item.ocr_text.split(" | ") if item.ocr_text else []
        score = score_image(item.ref_heat, item.ref_sheet, postprocess_lines(lines) if postprocess else lines)
        rows.append(
            {
                "filename": item.filename, "marking_format": item.marking_format, "ref_heat": item.ref_heat,
                "ocr_text": item.ocr_text, "elapsed": float(item.elapsed),
                "heat_edits": score.heat_edits, "heat_length": score.heat_length,
                "sheet_edits": score.sheet_edits, "sheet_length": score.sheet_length,
                "edits": score.edits, "length": score.length,
            }
        )
    summarize(apply_readability_filter(pd.DataFrame(rows), exclude_unreadable))


def tz1_normalize(value: str) -> str:
    """TZ1 comparison form: strings, hyphens and leading zeros preserved; only Latin B == Cyrillic В."""
    return str(value).strip().upper().replace("B", "В")


def tz1_reference_heat(ref_heat: str, marking_format: str) -> str:
    """TZ1: V/Z plates carry the code without the year; do not fill the year from the reference."""
    if marking_format in TZ1_YEARLESS_FORMATS and "-" in ref_heat:
        return ref_heat.split("-", 1)[1]
    return ref_heat


def tz1_visible_heat(value: str, marking_format: str) -> str:
    """Visible V/Z code: remove a four-digit year and its hyphen from either side; В keeps the full number."""
    normalized = tz1_normalize(value)
    if marking_format in TZ1_YEARLESS_FORMATS:
        return re.sub(r"^\d{4}-", "", normalized)
    return normalized


def tz1_heat_score(ref_heat: str, value: str, marking_format: str) -> dict:
    """Two independent heat metrics: visible V/Z code and full reference number."""
    full_ref = tz1_normalize(ref_heat)
    full_value = tz1_normalize(value)
    visible_ref = tz1_visible_heat(full_ref, marking_format)
    visible_value = tz1_visible_heat(full_value, marking_format)
    return {
        "visible_ok": visible_ref == visible_value,
        "visible_edits": levenshtein(visible_ref, visible_value),
        "visible_length": len(visible_ref),
        "full_ok": full_ref == full_value,
        "full_edits": levenshtein(full_ref, full_value),
        "full_length": len(full_ref),
    }


def levenshtein(reference: str, value: str) -> int:
    """Full-field edit distance; no search for the best fragment inside OCR text."""
    previous = list(range(len(value) + 1))
    for ref_char in reference:
        current = [previous[0] + 1]
        for index, value_char in enumerate(value, start=1):
            current.append(
                min(
                    previous[index] + 1,
                    current[index - 1] + 1,
                    previous[index - 1] + (ref_char != value_char),
                )
            )
        previous = current
    return previous[-1]


def tz1_status(result, heat: str, sheet: str) -> str:
    """Same status rule as src.app: classify OCR, then require both fields for ok."""
    status = classify(result)
    if status == "ok" and (not sheet or not heat or heat.startswith(("V", "Z"))):
        status = "partial"
    return status


def tz1_frame_readability(heat: str, sheet: str) -> str:
    if heat == sheet == "readable":
        return "readable"
    if heat == sheet == "unreadable":
        return "unreadable"
    return "partial"


def load_tz1_readability(path: Path) -> pd.DataFrame:
    labels = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    required = {"filename", "heat_readability", "sheet_readability"}
    missing = required - set(labels.columns)
    if missing:
        raise SystemExit(f"readability CSV is missing columns: {sorted(missing)}")
    if labels.filename.duplicated().any():
        duplicates = labels[labels.filename.duplicated()].filename.tolist()
        raise SystemExit(f"readability CSV has duplicate filenames: {duplicates}")
    for column in ("heat_readability", "sheet_readability"):
        bad = labels[~labels[column].isin(TZ1_READABILITY_VALUES)]
        if not bad.empty:
            raise SystemExit(f"readability CSV has invalid {column}: {bad[['filename', column]].to_dict('records')}")
    labels["frame_readability"] = [
        tz1_frame_readability(row.heat_readability, row.sheet_readability) for row in labels.itertuples()
    ]
    return labels[["filename", "heat_readability", "sheet_readability", "frame_readability"]]


def load_tz1_reuse(path: Path) -> dict[str, dict]:
    rows = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    required = {"filename", "heat", "sheet", "status", "confidence", "elapsed"}
    missing = required - set(rows.columns)
    if missing:
        raise SystemExit(f"reuse CSV is missing columns: {sorted(missing)}")
    if rows.filename.duplicated().any():
        raise SystemExit("reuse CSV has duplicate filenames")
    if "split" in rows and not (rows.split == "validation").all():
        raise SystemExit("reuse CSV contains non-validation rows")
    return {row.filename: row._asdict() for row in rows.itertuples(index=False)}


def tz1_readability_metrics(scored: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    joined = scored.merge(labels, on="filename", how="left")
    labeled = joined[joined.heat_readability.notna()].copy()
    missing = scored[~scored.filename.isin(labels.filename)]

    def accuracy(correct: int, total: int) -> str:
        return f"{correct}/{total} ({100 * correct / total:.1f}%)" if total else "0/0"

    def one(group: pd.DataFrame) -> pd.Series:
        total = len(group)
        return pd.Series(
            {
                "n": total,
                "heat_visible": accuracy(int(group.heat_visible_ok.sum()), total),
                "heat_full": accuracy(int(group.heat_full_ok.sum()), total),
                "sheet": accuracy(int(group.sheet_ok.sum()), total),
                "both_visible": accuracy(int(group.both_visible_ok.sum()), total),
                "both_full": accuracy(int(group.both_full_ok.sum()), total),
                "manual_or_refusal": accuracy(int((group.status != "ok").sum()), total),
                "not_recognized": accuracy(int((group.status == "not_recognized").sum()), total),
                "partial_status": accuracy(int((group.status == "partial").sum()), total),
            }
        )

    both_readable = labeled[
        (labeled.heat_readability == "readable") & (labeled.sheet_readability == "readable")
    ]
    both_unreadable = labeled[
        (labeled.heat_readability == "unreadable") & (labeled.sheet_readability == "unreadable")
    ]
    partial = labeled[
        ~labeled.index.isin(both_readable.index) & ~labeled.index.isin(both_unreadable.index)
    ]
    table = pd.DataFrame(
        {
            "both_readable": one(both_readable),
            "partial": one(partial),
            "both_unreadable": one(both_unreadable),
        }
    ).T
    print("\nreadability groups (labeled frames only):")
    print(table.round(3).to_string())
    if len(missing):
        print(f"frames without readability labels (excluded): {len(missing)}")
        for name in missing.filename:
            print(f"  {name}")
    extra = labels[~labels.filename.isin(scored.filename)]
    if len(extra):
        print(f"labels without OCR result (excluded): {len(extra)}")
        for name in extra.filename:
            print(f"  {name}")
    return table


def load_tz1_sample(args: argparse.Namespace) -> pd.DataFrame:
    references = pd.read_csv(TZ1_DIR / "references.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if args.frames:
        wanted = [str(name) for name in args.frames]
        if len(set(wanted)) != len(wanted):
            raise SystemExit("TZ1 --frames contains duplicate filenames")
        missing = [name for name in wanted if name not in set(references.filename)]
        if missing:
            raise SystemExit(f"TZ1 frames not found in references.csv: {missing}")
        sample = references.set_index("filename").loc[wanted].reset_index()
    else:
        pool = references[
            (references.split == args.split) & references.marking_format.isin(args.formats.split(","))
        ]
        if pool.empty:
            raise SystemExit(f"TZ1: no {args.split} frames for formats {args.formats}")
        if args.per_format < 1:
            raise SystemExit("TZ1 --per-format must be positive")
        parts = [
            group.sample(n=min(args.per_format, len(group)), random_state=SEED)
            for _, group in pool.groupby("marking_format")
        ]
        sample = pd.concat(parts).reset_index(drop=True)

    if (sample.split != args.split).any():
        bad = sample[sample.split != args.split][["filename", "split"]]
        raise SystemExit(f"TZ1 frames must all be split={args.split}, got:\n{bad.to_string(index=False)}")

    sample["ref_heat_eval"] = [
        tz1_reference_heat(row.ref_heat, row.marking_format) for row in sample.itertuples()
    ]
    images_root = Path(os.getenv("IMAGES_DIR", str(TZ1_DEFAULT_IMAGES)))
    sample["image_path"] = [str(images_root / name) for name in sample.filename]
    return sample


def tz1_scored(results: pd.DataFrame) -> pd.DataFrame:
    """Attach visible-code and full-number heat metrics plus sheet metrics to each row."""
    raw_columns = [
        "filename", "marking_format", "split", "ref_heat", "ref_heat_eval",
        "ref_sheet", "heat", "sheet", "status", "confidence", "elapsed",
        "angle", "ocr_text", "source",
    ]
    base = results[[column for column in raw_columns if column in results.columns]].copy().reset_index(drop=True)
    base["confidence"] = pd.to_numeric(base["confidence"], errors="coerce")
    base["elapsed"] = pd.to_numeric(base["elapsed"], errors="coerce")
    scored_rows = []
    for item in base.itertuples():
        heat = tz1_heat_score(item.ref_heat, item.heat, item.marking_format)
        ref_sheet = tz1_normalize(item.ref_sheet)
        got_sheet = tz1_normalize(item.sheet)
        sheet_ok = ref_sheet == got_sheet
        sheet_edits = levenshtein(ref_sheet, got_sheet)
        scored_rows.append(
            {
                "heat_visible_ok": int(heat["visible_ok"]),
                "heat_visible_edits": heat["visible_edits"],
                "heat_visible_length": heat["visible_length"],
                "heat_full_ok": int(heat["full_ok"]),
                "heat_full_edits": heat["full_edits"],
                "heat_full_length": heat["full_length"],
                "sheet_ok": int(sheet_ok),
                "sheet_edits": sheet_edits,
                "sheet_length": len(ref_sheet),
                "both_visible_ok": int(heat["visible_ok"] and sheet_ok),
                "both_full_ok": int(heat["full_ok"] and sheet_ok),
                "edits_visible": heat["visible_edits"] + sheet_edits,
                "length_visible": heat["visible_length"] + len(ref_sheet),
                "edits_full": heat["full_edits"] + sheet_edits,
                "length_full": heat["full_length"] + len(ref_sheet),
            }
        )
    return pd.concat([base, pd.DataFrame(scored_rows)], axis=1)


def tz1_metrics(results: pd.DataFrame) -> pd.DataFrame:
    scored = tz1_scored(results)

    def accuracy(correct: int, total: int) -> str:
        return f"{correct}/{total} ({100 * correct / total:.1f}%)" if total else "0/0"

    def score(edits: float, length: float) -> str:
        return f"{cer(float(edits), float(length)):.3f} ({int(edits)}/{int(length)})"

    def row(group: pd.DataFrame) -> pd.Series:
        total = len(group)
        confident = group[group.confidence >= LOW_CONFIDENCE]
        not_recognized = int((group.status == "not_recognized").sum())
        partial = int((group.status == "partial").sum())
        return pd.Series(
            {
                "n": total,
                "heat_visible_ok": accuracy(int(group.heat_visible_ok.sum()), total),
                "heat_full_ok": accuracy(int(group.heat_full_ok.sum()), total),
                "sheet_ok": accuracy(int(group.sheet_ok.sum()), total),
                "both_visible_ok": accuracy(int(group.both_visible_ok.sum()), total),
                "both_full_ok": accuracy(int(group.both_full_ok.sum()), total),
                "CER_heat_visible": score(group.heat_visible_edits.sum(), group.heat_visible_length.sum()),
                "CER_heat_full": score(group.heat_full_edits.sum(), group.heat_full_length.sum()),
                "CER_sheet": score(group.sheet_edits.sum(), group.sheet_length.sum()),
                "CER_all_visible": score(group.edits_visible.sum(), group.length_visible.sum()),
                "CER_all_full": score(group.edits_full.sum(), group.length_full.sum()),
                "confident_n": len(confident),
                "confident_heat_visible_err": accuracy(
                    int((~confident.heat_visible_ok.astype(bool)).sum()) if len(confident) else 0,
                    len(confident),
                ),
                "confident_heat_full_err": accuracy(
                    int((~confident.heat_full_ok.astype(bool)).sum()) if len(confident) else 0,
                    len(confident),
                ),
                "confident_both_visible_err": accuracy(
                    int((~confident.both_visible_ok.astype(bool)).sum()) if len(confident) else 0,
                    len(confident),
                ),
                "confident_both_full_err": accuracy(
                    int((~confident.both_full_ok.astype(bool)).sum()) if len(confident) else 0,
                    len(confident),
                ),
                "not_recognized": accuracy(not_recognized, total),
                "partial": accuracy(partial, total),
                "manual_or_refusal": accuracy(int((group.status != "ok").sum()), total),
                "t_mean": group.elapsed.mean(),
                "t_median": group.elapsed.median(),
                "t_max": group.elapsed.max(),
            }
        )

    by_format = pd.DataFrame({name: row(group) for name, group in scored.groupby("marking_format")}).T
    overall = row(scored).to_frame("ALL").T
    summary = pd.concat([by_format, overall])
    print(summary.round(3).to_string())
    print(
        "confident errors (confidence >= "
        f"{LOW_CONFIDENCE}): heat visible={summary.loc['ALL', 'confident_heat_visible_err']}, "
        f"heat full={summary.loc['ALL', 'confident_heat_full_err']}, "
        f"both visible={summary.loc['ALL', 'confident_both_visible_err']}, "
        f"both full={summary.loc['ALL', 'confident_both_full_err']}"
    )
    return summary


def report_tz1_readability(scored: pd.DataFrame, name: str, readability_path: Path | None) -> None:
    if readability_path is None:
        print("readability labels: not supplied; readability-stratified metrics not calculated")
        return
    labels = load_tz1_readability(readability_path)
    table = tz1_readability_metrics(scored, labels)
    table.to_csv(REPORTS_DIR / f"{name}-readability.csv", encoding="utf-8")


def tz1_rescore(name: str, readability_path: Path | None = None) -> None:
    path = REPORTS_DIR / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"TZ1 rescore: no saved results at {path}")
    results = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "split" not in results or not (results.split == "validation").all():
        bad = results[results.split != "validation"][["filename", "split"]] if "split" in results else results
        raise SystemExit(f"TZ1 rescore: all rows must be split=validation, got:\n{bad.to_string(index=False)}")
    scored = tz1_scored(results)
    scored.to_csv(REPORTS_DIR / f"{name}-rescored.csv", index=False, encoding="utf-8")
    tz1_metrics(scored).to_csv(REPORTS_DIR / f"{name}-summary.csv", encoding="utf-8")
    report_tz1_readability(scored, name, readability_path)


def tz1_run(args: argparse.Namespace) -> None:
    if args.split == "test":
        sys.exit("TZ1 test split is closed; evaluate validation only")
    if args.split == "tune":
        args.split = "validation"
    if args.split != "validation":
        sys.exit("TZ1 evaluation supports --split validation only")
    if args.rotated:
        sys.exit("TZ1 evaluation does not use data/rotated in this task")
    if args.exclude_unreadable:
        sys.exit("TZ1: use --readability-csv for readability-stratified metrics, not --exclude-unreadable")
    labels = load_tz1_readability(args.readability_csv) if args.readability_csv else None
    reuse = load_tz1_reuse(args.reuse) if args.reuse else {}
    sample = load_tz1_sample(args)
    if reuse:
        unused = sorted(set(reuse) - set(sample.filename))
        if unused:
            print(f"reuse rows not in this sample (ignored): {len(unused)}")
    config = build_config(args)
    pipeline = None
    rows = []
    for index, item in sample.iterrows():
        saved = reuse.get(item.filename)
        if saved is not None:
            heat = saved["heat"]
            sheet = saved["sheet"]
            status = saved["status"]
            confidence = float(saved["confidence"])
            elapsed = float(saved["elapsed"])
            angle = int(float(saved.get("angle") or 0))
            ocr_text = saved.get("ocr_text", "")
            source = "reused"
        else:
            if pipeline is None:
                pipeline = Pipeline(build_engine(args.engine), config)
            image = cv2.imdecode(np.fromfile(item.image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise SystemExit(f"TZ1 image not found or unreadable before OCR: {item.image_path}")
            result = pipeline.recognize(image)
            heat, sheet = extract_fields(result.lines)
            status = tz1_status(result, heat, sheet)
            confidence = result.confidence
            elapsed = result.elapsed_seconds
            angle = result.angle
            ocr_text = " | ".join(result.lines)
            source = "ocr"
        rows.append(
            {
                "filename": item.filename,
                "marking_format": item.marking_format,
                "split": item.split,
                "ref_heat": item.ref_heat,
                "ref_heat_eval": item.ref_heat_eval,
                "ref_sheet": item.ref_sheet,
                "heat": heat,
                "sheet": sheet,
                "status": status,
                "confidence": confidence,
                "elapsed": elapsed,
                "angle": angle,
                "ocr_text": ocr_text,
                "source": source,
            }
        )
        if (index + 1) % 10 == 0:
            print(f"{index + 1}/{len(sample)}", flush=True)

    scored = tz1_scored(pd.DataFrame(rows))
    REPORTS_DIR.mkdir(exist_ok=True)
    scored.to_csv(REPORTS_DIR / f"{args.name}.csv", index=False, encoding="utf-8")
    print(f"config: {config}")
    tz1_metrics(scored).to_csv(REPORTS_DIR / f"{args.name}-summary.csv", encoding="utf-8")
    report_tz1_readability(scored, args.name, args.readability_csv)


def main() -> None:
    args = parse_args()
    if args.tz1:
        if args.rescore:
            tz1_rescore(args.rescore, args.readability_csv)
            return
        tz1_run(args)
        return
    if args.rescore:
        rescore(args.rescore, args.postprocess, args.exclude_unreadable)
        return
    if args.split == "test" and not args.final:
        sys.exit("test split is closed until stage 5: pass --final only for the final evaluation")

    config = build_config(args)
    pipeline = Pipeline(build_engine(args.engine), config)
    formats = args.formats.split(",")
    sample = (
        load_rotated_sample(args.split, args.per_format, formats)
        if args.rotated
        else load_sample(args.split, args.per_format, formats)
    )

    rows = []
    for index, item in sample.iterrows():
        path = item.image_path if args.rotated else str(IMAGES_DIR / item.filename)
        image = cv2.imread(path)
        result = pipeline.recognize(image)
        score = score_image(item.ref_heat, item.ref_sheet, result.lines)
        rows.append(
            {
                "filename": item.filename,
                "applied_rotation": item.applied_rotation if args.rotated else "0",
                "marking_format": item.marking_format,
                "ref_heat": item.ref_heat,
                "ref_sheet": item.ref_sheet,
                "ocr_text": " | ".join(result.lines),
                "angle": result.angle,
                "elapsed": result.elapsed_seconds,
                "heat_edits": score.heat_edits,
                "heat_length": score.heat_length,
                "sheet_edits": score.sheet_edits,
                "sheet_length": score.sheet_length,
                "edits": score.edits,
                "length": score.length,
            }
        )
        if (index + 1) % 20 == 0:
            print(f"{index + 1}/{len(sample)}", flush=True)

    results = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(exist_ok=True)
    results.to_csv(REPORTS_DIR / f"{args.name}.csv", index=False, encoding="utf-8")
    print(f"config: {config}")
    summarize(apply_readability_filter(results, args.exclude_unreadable))


if __name__ == "__main__":
    main()
