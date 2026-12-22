"""Общий проход PP-OCRv4 и три варианта последнего слоя. Вход только из пикселей."""
import round4_pilot as r4
import re
import numpy as np
import cv2
from round3_pilot import Head, decode
from src.preprocessing import mask_overlay

FIXED=("base","p3","p4")
COMBINED="round4-combined-82b4f5c2c4b8f3e2.npz"


class Reader:
    def __init__(self):
        self.head=Head()
        self.heads=[self.head.base,r4.load_weights(self.head,r4.PREVIOUS)]
        self.select(COMBINED)

    def select(self,name):
        self.heads[2:]=[r4.load_weights(self.head,name)]

    def read(self,gray,k=5):
        h=self.head
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
        bgr=cv2.cvtColor(cv2.dilate(gray,kernel),cv2.COLOR_GRAY2BGR)
        height,width=gray.shape
        norm=h.rec.resize_norm_img(bgr,max(width/height,320/48))[None]
        raw,features=h.session.run(None,{h.session.get_inputs()[0].name:norm})
        x=np.column_stack([features[0],np.ones(len(features[0]))])
        # Изменённые логиты сравниваются и со всеми неизменёнными классами.
        prob=raw[0]
        ids=prob.argmax(axis=1)
        p=prob[:,h.indices].astype(float)
        prob[:,h.indices]=0
        other=prob.argmax(axis=1)
        maximum=prob.max(axis=1)
        out=[decode(ids,h.chars)]
        for w in self.heads[1:]:
            adj=p*np.exp(x@(w-h.base))
            best=np.where(adj.max(axis=1)>maximum,np.array(h.indices)[adj.argmax(axis=1)],other)
            out.append(decode(best,h.chars))
        return out


def strips(image,lines,regions):
    gray=cv2.cvtColor(mask_overlay(image),cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    for i,(line,q) in enumerate(zip(lines,regions)):
        if sum(c.isdigit() for c in line)<5 or re.search(r"[×*#]|[CPРС].{0,3}[PР]",line.upper()):
            continue
        p=np.float32(q)*np.float32([w,h])
        if np.linalg.norm(p[1]-p[0])<np.linalg.norm(p[3]-p[0]):
            p=p[[3,0,1,2]]
        width,height=np.linalg.norm(p[1]-p[0]),np.linalg.norm(p[3]-p[0])
        if not (16<=height<=105 and 125<=width<=1100 and width>=3.3*height):
            continue
        # Приводим развёрнутые рамки к направлению печати.
        dx,dy=p[1]-p[0]
        if (dy if abs(dy)>abs(dx) else dx)<0:
            p=p[[2,3,0,1]]
        u,v=round(width),round(height)
        target=np.float32([[0,0],[u,0],[u,v],[0,v]])+[8,4]
        m=cv2.getPerspectiveTransform(p,target.astype(np.float32))
        strip=cv2.warpPerspective(gray,m,(u+16,v+8),borderMode=cv2.BORDER_REPLICATE)
        yield i,strip

