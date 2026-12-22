from pathlib import Path
import cv2,numpy as np,csv,time,re,sys,json
root=Path.cwd()
sys.path.insert(0,str(root))
from src.local_ocr import *
from src.supplements import supplements
def rows(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
directory=next(root.parent.glob('Проект*'))
refs=[r for r in rows("data/tz1/references.csv") if r['split'] in ('train','validation')]
def read(n):
 return cv2.imdecode(np.fromfile(directory/n,np.uint8),1)
def crops(image,q):
    p=np.float32(q)
    if np.linalg.norm(p[1]-p[0])<np.linalg.norm(p[3]-p[0]):
        p=p[[3,0,1,2]]
    m=cv2.getPerspectiveTransform(p,np.float32([[40,8],[460,8],[460,56],[40,56]]))
    strip=cv2.warpPerspective(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),m,(500,132))
    for k in (3,5,7):
        f=cv2.dilate(strip,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
        yield 255-f[7:57,27:470],255-f[56:104,27:333]
e=create_engine()
for r in [r for r in refs if r['filename'][7:12] in ['19078','33542','19020','30904','31854','38411','30734','33550','33644','19069','19052']]:
 im=mask_overlay(read(r['filename']))
 d=e(connect_dots(im,'dilate3'))[0] or []
 for q,t,c in d:
  if re.search(r'[-.][8ВB9]\d{5,}',t) and len(t)>10:
   print(r['filename'][7:12],r['ref_heat'],r['ref_sheet'],t,[[e(a,use_det=False,use_cls=False)[0][0][0] for a in pair] for pair in crops(im,q)],flush=True)
