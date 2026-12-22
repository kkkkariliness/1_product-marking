import csv, io, json
from pathlib import Path
from src.app import create_app
from src.engines import build_engine
from src.pipeline import Pipeline, PipelineConfig
with open("data/tz1/references.csv", encoding="utf-8-sig", newline="") as stream:
    ref = next(row for row in csv.DictReader(stream)
               if row["split"] == "train" and row["ref_heat"] == "2023-В107029"
               and row["ref_sheet"] == "190901000")
photo = next(Path("..").glob("Проект*")) / ref["filename"]
client = create_app(Pipeline(build_engine("paddle"), PipelineConfig()).recognize).test_client()
upload = client.post("/recognize", data={"image": (io.BytesIO(photo.read_bytes()), photo.name)})
assert upload.status_code == 200
ocr = upload.get_json()
edited = ref["ref_sheet"] if ocr["sheet"] != ref["ref_sheet"] else "000000001"
saved = client.post("/save", json={"receipt": ocr["receipt"], "heat": ocr["heat"], "sheet": edited})
record = saved.get_json()
assert saved.status_code == 200 and record["photo"] == photo.name and record["ocr_text"]
assert record["recognized"] == {"heat": ocr["heat"], "sheet": ocr["sheet"]}
assert record["final"] == {"heat": ocr["heat"], "sheet": edited}
assert record["manually_edited"] == {"heat": False, "sheet": True}
Path("reports/tz1-ocr-smoke.json").write_bytes(saved.data)
print(json.dumps(record, ensure_ascii=False))
