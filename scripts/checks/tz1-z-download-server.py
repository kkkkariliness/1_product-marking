import json
from pathlib import Path
from src.app import create_app
from src.pipeline import RecognitionResult
rows = json.loads(Path('reports/tz1-vz-local-smoke.json').read_text(encoding='utf-8'))
row = next(row for row in rows if row['format'] == 'Z')
record = row['record']
text = record['ocr_text']
def recognize(image):
    assert image.shape[:2] == (720, 1280)
    return RecognitionResult(text, tuple(text.splitlines()), record['ocr_confidence'], 0, row['ocr_seconds'])
create_app(recognize).run(host='127.0.0.1', port=18573)
