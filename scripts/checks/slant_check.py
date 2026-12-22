from pathlib import Path
import csv,re,json,io
from src.local_ocr import LocalOCR
from src.app import create_app
root=next(Path('..').glob('Проект*'))
rows=list(csv.DictReader(open('reports/validation-adjusted.csv',encoding='utf-8-sig')))
pool=[r for r in rows if r['split']=='validation' and r['marking_format']=='В' and not r['sheet'] and re.search(r'\d{2,4}[- ]?[BВ8]\d{5,}',r['ocr_text'])]
items=pool[::max(1,len(pool)//9)][:9]
items.extend(r for r in rows if r['filename'][7:12] in ['30806','31854','37226','41370'])
client=create_app(LocalOCR().recognize).test_client()
report=[]
for r in items:
 obj=client.post('/recognize',data={'image':(io.BytesIO((root/r['filename']).read_bytes()),'unnamed.jpg')}).get_json()
 record=dict(id=r['filename'][7:12],ref=[r['ref_heat'],r['ref_sheet']],before=[r['heat'],r['sheet']],after=[obj['heat'],obj['sheet']],angle=obj['angle'],sec=obj['elapsed_seconds'],status=obj['status'])
 print(record,flush=True)
 report.append(record)
Path('reports/slant-check.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
