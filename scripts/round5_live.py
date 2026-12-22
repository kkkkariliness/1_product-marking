"""Изолированное подключение к обычному приложению. Изменений в src нет."""
import time
import logging
from dataclasses import replace
from round5_cache import evidence,model
from round5_guard import guarded
from src.local_ocr import LocalOCR
from src.app import create_app
from src.postprocessing import extract_fields
from src.supplements import supplements
from src.fragments import fragment_fields


def fields(result):
    h,s=supplements(result.text,*extract_fields(result.lines))
    h=h or result.retry_fields.get("heat","")
    s=s or result.retry_fields.get("sheet","")
    raw=result.text if result.raw_text is None else result.raw_text
    return fragment_fields(raw,h,s)


class Experiment:
    def __init__(self):
        self.work=LocalOCR()
        self.reader=None
        self.last=[]
        self.failure=None
        try:
            self.reader=model.Reader()
        except Exception as e:
            self.failure=type(e).__name__
            logging.exception("Дополнительные модели недоступны. Работает исходная версия.")

    def supplement(self,image,result):
        self.last=[]
        if self.reader is None:
            return result
        self.failure=None
        started=time.perf_counter()
        try:
            heat,sheet=fields(result)
            if heat and sheet:
                return result
            base=dict(heat=heat,sheet=sheet,text=result.raw_text if result.raw_text is not None else result.text,
                      regions=result.regions,field_confidence=result.field_confidence,
                      needs_review={},status="partial")
            pred,changes=guarded(base,evidence(self.reader,image,base))
            if not changes:
                return result
            retry={**result.retry_fields,"heat":pred["heat"],"sheet":pred["sheet"]}
            updated=replace(result,retry_fields=retry,field_confidence=pred["field_confidence"],
                            elapsed_seconds=result.elapsed_seconds+time.perf_counter()-started)
            if fields(updated)!=(pred["heat"],pred["sheet"]):
                return result
            self.last=changes
            return updated
        except Exception as e:
            self.failure=type(e).__name__
            logging.exception("Ошибка дополнительного чтения. Сохранён рабочий ответ.")
            return result

    def recognize(self,image):
        return self.supplement(image,self.work.recognize(image))


if __name__=="__main__":
    model.cv2.setNumThreads(1)
    pipeline=Experiment()
    create_app(pipeline.recognize).run(host="127.0.0.1",port=5006,debug=False)

