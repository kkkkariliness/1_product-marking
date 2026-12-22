import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from flask import Flask, Response, abort, redirect, render_template_string, request, url_for

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_DIR, IMAGES_DIR
from scripts.acceptance_rules import EXCLUDED, check_lock
from src.readability import ReadabilityStore, build_test_queue
from src.rotation import ROTATION_CODES

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
DEFAULT_TZ1_DIR = DATA_DIR / "tz1"
DEFAULT_TZ1_IMAGES = ROOT.parent / "Проект создание системы автоматического считывания маркировки продукции (буквенные и цифровые изображения)"
DEFAULT_TZ1_CSV = REPORTS_DIR / "tz1-readability.csv"

PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>{{ position + 1 }}/{{ total }}</title>
<style>
body{font-family:system-ui;margin:10px;background:#222;color:#eee}
.viewer{overflow:auto;max-height:76vh;border:1px solid #555}
button,a.btn{font-size:18px;padding:8px 16px;margin-right:8px}
.meta{color:#aaa;margin-bottom:6px} .big{font-size:22px;color:#fff}
.hint{color:#999;margin-top:8px}
</style></head><body>
<div class="meta">{{ position + 1 }} / {{ total }} · размечено {{ done }} · сейчас: {{ current or '—' }}</div>
<div class="big">Ищем на листе: плавка <b>{{ heat }}</b>, лист <b>{{ sheet }}</b></div>
<div class="viewer"><img src="{{ url_for('image', position=position, rot=rot) }}"></div>
<form method="post" action="{{ url_for('item', position=position, rot=rot) }}" style="margin-top:8px">
{% for value, label, key in options %}
<button name="readability" value="{{ value }}" id="b{{ key }}">{{ key }} · {{ label }}</button>
{% endfor %}
{% for angle in rotations %}<a class="btn" href="{{ url_for('item', position=position, rot=angle) }}">{{ angle }}°</a>{% endfor %}
{% if position > 0 %}<a class="btn" href="{{ url_for('item', position=position - 1) }}">← назад</a>{% endif %}
</form>
<div class="hint">Клавиши 1 / 2 / 3. Поворот картинки только для просмотра.</div>
<script>
document.addEventListener('keydown', e => { const b = document.getElementById('b' + e.key); if (b) b.click(); });
</script></body></html>"""

OPTIONS = (
    ("readable", "читается: номер плавки виден целиком", "1"),
    ("partial", "частично: видна только часть", "2"),
    ("unreadable", "не читается: номера плавки не видно", "3"),
)

TZ1_OPTIONS = (
    ("readable", "читается целиком", "1"),
    ("partial", "читается частично", "2"),
    ("unreadable", "не читается", "3"),
)
TZ1_LABELS = dict((value, label) for value, label, _ in TZ1_OPTIONS)
TZ1_VALUES = tuple(TZ1_LABELS)

TZ1_PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>{{ position + 1 }}/{{ total }}</title>
<style>
body{font-family:system-ui;margin:10px;background:#222;color:#eee}
.viewer{overflow:auto;max-height:78vh;border:1px solid #555;background:#111}
.viewer img{max-width:100%;max-height:53vh;cursor:zoom-in;display:block;margin:auto}
.viewer img.large{max-width:none;max-height:none;cursor:zoom-out}
button,a.btn{font-size:18px;padding:8px 16px;margin:6px 8px 6px 0}
.opt{display:block;font-size:17px;margin:6px 0;cursor:pointer}
.opt input{transform:scale(1.25);margin-right:8px}
#save{font-size:20px;padding:10px 24px}
#save:disabled{opacity:.4;cursor:not-allowed}
.meta{color:#aaa;margin-bottom:6px} .big{font-size:22px;color:#fff}
.fields{display:flex;gap:28px;flex-wrap:wrap;margin-top:10px}
.field{min-width:360px} .field h3{margin:0 0 6px}
.hint{color:#999;margin-top:10px} .banner{color:#ffd54f;margin:8px 0}
</style></head><body>
<div class="meta">{{ position + 1 }} / {{ total }} · размечено {{ done }}</div>
<div class="banner">{{ note }}</div>
<div class="big">Отметьте читаемость двух полей отдельно</div>
<div class="hint">Оценивайте весь номер плавки с годом и дефисом. Если виден только код V/Z, выберите «читается частично». Щелчок по фото меняет масштаб.</div>
<div class="viewer"><img src="{{ url_for('image', position=position, rot=rot) }}"></div>
<div><a class="btn" href="{{ url_for('image', position=position, rot=rot) }}" target="_blank">Открыть в полном размере</a></div>

<form id="mark-form" method="post" action="{{ url_for('item', position=position, rot=rot) }}" style="margin-top:8px">
<div class="fields">
  <div class="field"><h3>Номер плавки</h3>
  {% for value, label, key in options %}
    <label class="opt"><input type="radio" name="heat_readability" value="{{ value }}" id="h{{ key }}" {% if current_heat == value %}checked{% endif %}> {{ label }}</label>
  {% endfor %}
  </div>
  <div class="field"><h3>Номер листа</h3>
  {% for value, label, key in options %}
    <label class="opt"><input type="radio" name="sheet_readability" value="{{ value }}" id="s{{ key }}" {% if current_sheet == value %}checked{% endif %}> {{ label }}</label>
  {% endfor %}
  </div>
</div>
<div style="margin-top:12px">
<button type="submit" id="save" disabled>Сохранить</button>
{% for angle in rotations %}<a class="btn" href="{{ url_for('item', position=position, rot=angle) }}">{{ angle }}°</a>{% endfor %}
{% if position > 0 %}<a class="btn" href="{{ url_for('item', position=position - 1, rot=rot) }}">← назад</a>{% endif %}
<a class="btn" href="{{ url_for('queue_page') }}">к списку</a>
</div>
</form>
<div class="hint">
Сводная отметка: <b>{{ current_frame or '—' }}</b>. Кадр читаем целиком только когда оба поля «читается целиком».
<br>Клавиши: 1/2/3 — плавка, 4/5/6 – лист. Enter сохраняет и открывает следующий кадр.
</div>
<script>
document.querySelector('.viewer img').onclick = e => e.target.classList.toggle('large');
const form = document.getElementById('mark-form');
const save = document.getElementById('save');
function refreshSave() {
  const heat = form.querySelector('input[name="heat_readability"]:checked');
  const sheet = form.querySelector('input[name="sheet_readability"]:checked');
  save.disabled = !(heat && sheet);
}
form.addEventListener('change', refreshSave);
refreshSave();
const keys = {1:'h1',2:'h2',3:'h3',4:'s1',5:'s2',6:'s3'};
document.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !save.disabled) { e.preventDefault(); save.click(); return; }
  const id = keys[e.key];
  if (!id) return;
  const input = document.getElementById(id);
  if (input) { e.preventDefault(); input.click(); }
});
</script></body></html>"""

TZ1_QUEUE_PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>ТЗ1: очередь</title>
<style>
body{font-family:system-ui;margin:16px;background:#222;color:#eee} a{color:#9cf}
table{border-collapse:collapse} td,th{padding:5px 12px;border-bottom:1px solid #444;text-align:left}
</style></head><body>
<h1>ТЗ1: очередь разметки</h1>
<p><a href="{{ url_for('index') }}">продолжить</a></p>
<table><tr><th>#</th><th>формат</th><th>плавка</th><th>лист</th><th>сводная</th></tr>
{% for row in rows %}<tr>
<td><a href="{{ url_for('item', position=row.position) }}">{{ row.position + 1 }}</a></td>
<td>{{ row.format }}</td><td>{{ row.heat or '—' }}</td><td>{{ row.sheet or '—' }}</td><td>{{ row.frame or '—' }}</td>
</tr>{% endfor %}</table>
</body></html>"""


def create_app(images_dir: Path, data_dir: Path, seed: int = 42) -> Flask:
    app = Flask(__name__)
    split = pd.read_csv(data_dir / "split.csv")
    metadata = pd.read_csv(data_dir / "metadata.csv", dtype=str).set_index("filename")
    queue = build_test_queue(split, seed)
    store = ReadabilityStore(data_dir / "readability.csv")

    def first_unmarked(start: int) -> int:
        for position in range(start, len(queue)):
            if store.get(queue[position]) is None:
                return position
        return len(queue) - 1

    @app.get("/")
    def index():
        return redirect(url_for("item", position=first_unmarked(0)))

    @app.route("/item/<int:position>", methods=["GET", "POST"])
    def item(position: int):
        if not 0 <= position < len(queue):
            abort(404)
        filename = queue[position]
        rot = request.args.get("rot", 0, type=int)
        if request.method == "POST":
            try:
                store.save(filename, request.form.get("readability", ""))
            except ValueError:
                abort(400)
            return redirect(url_for("item", position=first_unmarked(position + 1)))
        row = metadata.loc[filename]
        return render_template_string(
            PAGE, position=position, total=len(queue), done=len(store.values), current=store.get(filename),
            heat=row.heat, sheet=row.sheet, rot=rot, options=OPTIONS, rotations=[0, *ROTATION_CODES],
        )

    @app.get("/image/<int:position>")
    def image(position: int):
        if not 0 <= position < len(queue):
            abort(404)
        picture = cv2.imread(str(images_dir / queue[position]))
        code = ROTATION_CODES.get(request.args.get("rot", 0, type=int))
        if code is not None:
            picture = cv2.rotate(picture, code)
        _, encoded = cv2.imencode(".png", picture)
        return Response(encoded.tobytes(), mimetype="image/png")

    return app


def frame_readability(heat: str, sheet: str) -> str:
    if heat == sheet == "readable":
        return "readable"
    if heat == sheet == "unreadable":
        return "unreadable"
    return "partial"


class Tz1ReadabilityStore:
    COLUMNS = ["filename", "heat_readability", "sheet_readability", "frame_readability", "note"]

    def __init__(self, path: Path):
        self.path = path
        self.rows: dict[str, dict] = {}
        if path.exists():
            with path.open(newline="", encoding="utf-8-sig") as stream:
                for row in csv.DictReader(stream):
                    self.rows[row["filename"]] = row

    def get(self, filename: str):
        return self.rows.get(filename)

    def marked(self, filename: str) -> bool:
        row = self.rows.get(filename)
        return bool(row and row.get("heat_readability") in TZ1_VALUES and row.get("sheet_readability") in TZ1_VALUES)

    def save(self, filename: str, heat: str, sheet: str, note: str) -> None:
        if heat not in TZ1_VALUES or sheet not in TZ1_VALUES:
            raise ValueError(f"unknown TZ1 readability: {heat!r}, {sheet!r}")
        self.rows[filename] = {
            "filename": filename,
            "heat_readability": heat,
            "sheet_readability": sheet,
            "frame_readability": frame_readability(heat, sheet),
            "note": note,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.COLUMNS)
            writer.writeheader()
            writer.writerows(self.rows.values())
        os.replace(temporary, self.path)


def build_tz1_queue(data_dir: Path, per_format: int = 3, frames: list[str] | None = None, split: str = "validation") -> list[str]:
    references = pd.read_csv(data_dir / "references.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if split not in ("validation", "test"):
        raise ValueError(split)
    selection = references[references.split == split]
    if split == "test":
        # Плавки из старого сквозного прогона исключаем целиком.
        selection = selection[~selection.ref_heat.isin(EXCLUDED)]
    if frames:
        wanted = [str(name) for name in frames]
        missing = [name for name in wanted if name not in set(selection.filename)]
        if missing:
            raise SystemExit(f"TZ1 frames must be {split}: {missing}")
        return wanted
    queue = []
    for fmt in ("В", "V", "Z"):
        group = selection[selection.marking_format == fmt]
        if group.empty:
            raise SystemExit(f"TZ1: no {split} frames for format {fmt}")
        queue.extend(group.sample(n=min(per_format, len(group)), random_state=42).filename.tolist())
    return queue


def create_tz1_app(
    images_dir: Path,
    data_dir: Path,
    csv_path: Path,
    per_format: int = 3,
    frames: list[str] | None = None,
    note: str = "",
    split: str = "validation",
) -> Flask:
    app = Flask(__name__)
    references = pd.read_csv(data_dir / "references.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig").set_index("filename")
    queue = build_tz1_queue(data_dir, per_format, frames, split)
    store = Tz1ReadabilityStore(csv_path)
    formats = {name: references.loc[name, "marking_format"] for name in queue}

    def next_unmarked(start: int):
        for position in range(start, len(queue)):
            if not store.marked(queue[position]):
                return position
        return None

    @app.get("/")
    def index():
        return redirect(url_for("item", position=next_unmarked(0) or 0))

    @app.route("/item/<int:position>", methods=["GET", "POST"])
    def item(position: int):
        if not 0 <= position < len(queue):
            abort(404)
        filename = queue[position]
        rot = request.args.get("rot", 0, type=int)
        if request.method == "POST":
            heat = request.form.get("heat_readability", "")
            sheet = request.form.get("sheet_readability", "")
            try:
                store.save(filename, heat, sheet, note)
            except ValueError:
                abort(400)
            following = next_unmarked(position + 1)
            if following is None:
                following = next_unmarked(0)
            if following is None:
                return redirect(url_for("queue_page"))
            return redirect(url_for("item", position=following, rot=rot))
        current = store.get(filename) or {}
        return render_template_string(
            TZ1_PAGE,
            position=position,
            total=len(queue),
            done=sum(1 for name in queue if store.marked(name)),
            options=TZ1_OPTIONS,
            rotations=[0, *ROTATION_CODES],
            rot=rot,
            current_heat=current.get("heat_readability", ""),
            current_sheet=current.get("sheet_readability", ""),
            current_frame=TZ1_LABELS.get(current.get("frame_readability", ""), ""),
            note=("Проверка интерфейса: " + note) if note else "",
        )

    @app.get("/queue")
    def queue_page():
        rows = []
        for position, filename in enumerate(queue):
            current = store.get(filename) or {}
            rows.append(
                {
                    "position": position,
                    "format": formats[filename],
                    "heat": TZ1_LABELS.get(current.get("heat_readability", ""), ""),
                    "sheet": TZ1_LABELS.get(current.get("sheet_readability", ""), ""),
                    "frame": TZ1_LABELS.get(current.get("frame_readability", ""), ""),
                }
            )
        return render_template_string(TZ1_QUEUE_PAGE, rows=rows)

    @app.get("/image/<int:position>")
    def image(position: int):
        if not 0 <= position < len(queue):
            abort(404)
        picture = cv2.imdecode(np.fromfile(str(images_dir / queue[position]), dtype=np.uint8), cv2.IMREAD_COLOR)
        if picture is None:
            abort(404)
        code = ROTATION_CODES.get(request.args.get("rot", 0, type=int))
        if code is not None:
            picture = cv2.rotate(picture, code)
        _, encoded = cv2.imencode(".png", picture)
        return Response(encoded.tobytes(), mimetype="image/png")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Readability viewer; --tz1 for two-field TZ1 validation")
    parser.add_argument("--after-freeze-test", action="store_true", help="Expert review only after model freeze")
    parser.add_argument("--tz1", action="store_true", help="TZ1 mode: separate heat/sheet marks, defaults to validation")
    parser.add_argument("--data", type=Path, help="data directory (TZ1 default: data/tz1)")
    parser.add_argument("--images", type=Path, help="image directory")
    parser.add_argument("--csv", type=Path, default=DEFAULT_TZ1_CSV, help="TZ1 marks CSV")
    parser.add_argument("--frames", nargs="*", default=None, help="TZ1 explicit validation filenames")
    parser.add_argument("--per-format", type=int, default=3, help="TZ1 default frames per format")
    parser.add_argument("--note", default="", help="mark note, e.g. interface check")
    parser.add_argument("--port", type=int, default=5002)
    args = parser.parse_args()

    if args.after_freeze_test and not args.tz1:
        parser.error("--tz1 required")
    if args.tz1:
        data_dir = args.data or DEFAULT_TZ1_DIR
        images_dir = args.images or Path(os.getenv("IMAGES_DIR", str(DEFAULT_TZ1_IMAGES)))
        if args.after_freeze_test:
            check_lock()
            if args.frames or args.csv != DEFAULT_TZ1_CSV:
                parser.error("Use a separate complete expert queue")
            app = create_tz1_app(Path(images_dir), Path(data_dir), REPORTS_DIR / "expert-test.csv",
                                 10000, split="test")
        else:
            app = create_tz1_app(Path(images_dir), Path(data_dir), args.csv, args.per_format, args.frames, args.note)
    else:
        app = create_app(args.images or IMAGES_DIR, args.data or DATA_DIR)
    app.run(host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
