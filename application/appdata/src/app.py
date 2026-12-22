import json
import secrets
import threading
from typing import Callable

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

from itsdangerous import BadData, URLSafeSerializer

from src.postprocessing import extract_fields
from src.supplements import supplements
from src.fragments import fragment_fields
from src.pipeline import RecognitionResult

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
LOW_CONFIDENCE = 0.7
LOCAL_THRESHOLD = 0.94
FIELD_THRESHOLDS = {'heat': LOCAL_THRESHOLD, 'sheet': 0.975}

MESSAGE_NOT_RECOGNIZED = "Маркировка не распознана"
MESSAGE_PARTIAL = "Распознано не полностью: требуется проверить текст и при необходимости исправить его вручную."
MESSAGE_NO_FILE = "Файл не выбран."
MESSAGE_BAD_FORMAT = "Неподдерживаемый формат файла. Допустимы JPG, JPEG и PNG."
MESSAGE_CORRUPTED = "Файл повреждён или не является изображением."
MESSAGE_OCR_FAILED = "Не удалось распознать изображение. Необходимо повторить запрос или выбрать другое фото."
MESSAGE_TOO_LARGE = "Файл слишком большой (максимум 10 МБ)."

Recognizer = Callable[[np.ndarray], RecognitionResult]


def classify(result: RecognitionResult) -> str:
    if not any(char.isalnum() for char in result.text):
        return "not_recognized"
    if result.field_confidence:
        return "partial" if any(result.field_confidence[k] < t for k,t in FIELD_THRESHOLDS.items()) else "ok"
    return "partial" if result.confidence < LOW_CONFIDENCE else "ok"


def _error(message: str, status_code: int):
    return jsonify({"error": message}), status_code


def create_app(recognize: Recognizer, *, complete_fragments: bool = True) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    recognition_lock = threading.Lock()
    receipts = URLSafeSerializer(secrets.token_hex(32))

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/recognize")
    def recognize_endpoint():
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            return _error(MESSAGE_NO_FILE, 400)
        extension = upload.filename.rsplit(".", 1)[-1].lower() if "." in upload.filename else ""
        if extension not in ALLOWED_EXTENSIONS:
            return _error(MESSAGE_BAD_FORMAT, 400)
        payload = upload.read()
        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR) if payload else None
        if image is None:
            return _error(MESSAGE_CORRUPTED, 400)

        try:
            with recognition_lock:
                result = recognize(image)
        except Exception:
            app.logger.exception("Ошибка распознавания изображения")
            return _error(MESSAGE_OCR_FAILED, 422)
        heat, sheet = extract_fields(result.lines)
        scores = dict(result.field_confidence)
        if scores:
            previous = {"heat":heat, "sheet":sheet}
            heat, sheet = supplements(result.text, heat, sheet)
            heat = heat or result.retry_fields.get("heat", "")
            sheet = sheet or result.retry_fields.get("sheet", "")
            if complete_fragments:
                raw = result.text if result.raw_text is None else result.raw_text
                heat, sheet = fragment_fields(raw, heat, sheet)
            for key, value in (("heat", heat), ("sheet", sheet)):
                if value != previous[key]:
                    scores[key] = 0.0
        confidence = min(scores.values()) if scores else result.confidence
        threshold = LOCAL_THRESHOLD if result.field_confidence else LOW_CONFIDENCE
        thresholds = FIELD_THRESHOLDS if scores else dict.fromkeys(("heat","sheet"),threshold)
        status = classify(result)
        if status == "ok" and (not sheet or not heat or heat.startswith(("V", "Z"))):
            status = "partial"
        photo = upload.filename.replace("\\", "/").rsplit("/", 1)[-1]
        record = {
            "photo": photo,
            "ocr_text": result.text if result.raw_text is None else result.raw_text,
            "ocr_confidence": confidence,
            "ocr_status": status,
            "threshold": threshold,
            "thresholds": thresholds,
            "needs_review": {
                key: not value or scores.get(key, confidence) < thresholds[key]
                or (key == "heat" and value.startswith(("V","Z")))
                for key, value in (("heat", heat), ("sheet", sheet))
            },
            "field_confidence": scores,
            "recognized": {"heat": heat, "sheet": sheet},
        }
        message = {"ok": "", "partial": MESSAGE_PARTIAL, "not_recognized": MESSAGE_NOT_RECOGNIZED}[status]
        return jsonify(
            {
                "status": status,
                "message": message,
                "text": "" if status == "not_recognized" else record["ocr_text"],
                "heat": heat,
                "sheet": sheet,
                "confidence": confidence,
                "receipt": receipts.dumps(record),
                "angle": result.angle,
                "regions": result.regions,
                "field_confidence": scores,
                "threshold": threshold,
                "thresholds": thresholds,
                "needs_review": record["needs_review"],
                "elapsed_seconds": round(result.elapsed_seconds, 1),
            }
        )

    @app.post("/save")
    def save():
        form = request.get_json(silent=True)
        if not isinstance(form, dict) or not all(isinstance(form.get(key), str) for key in ("receipt", "heat", "sheet")):
            return _error("Нет данных для сохранения.", 400)
        try:
            record = receipts.loads(form["receipt"])
        except BadData:
            return _error("Перед сохранением необходимо повторно распознать фото.", 400)
        record["final"] = {key: form[key] for key in ("heat", "sheet")}
        record["manually_edited"] = {
            key: value != record["recognized"][key] for key, value in record["final"].items()
        }
        return Response(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n",
            content_type="application/json; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="marking-result.json"'},
        )

    @app.errorhandler(413)
    def too_large(_):
        return _error(MESSAGE_TOO_LARGE, 413)

    return app


def main() -> None:
    from src.local_ocr import LocalOCR
    pipeline = LocalOCR()
    create_app(pipeline.recognize).run(host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
