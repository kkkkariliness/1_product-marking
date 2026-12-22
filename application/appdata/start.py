from pathlib import Path
import sys, os, io, json, webbrowser, threading, urllib.request

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT/'Примеры'
sys.path.insert(0,str(ROOT/'appdata'))
os.chdir(ROOT/'appdata')
from werkzeug.serving import make_server

def verify(app):
    client=app.test_client()
    if (ROOT/'appdata/src').is_dir():
        bad=client.post('/recognize',data={'image':(io.BytesIO(b'bad'),'broken.jpg')})
        assert bad.status_code==400
        for file in sorted(EX.glob('*.jpg')):
            r=client.post('/recognize',data={'image':(io.BytesIO(file.read_bytes()),'frame.jpg')})
            assert r.status_code==200, r.data[:200]
            obj=r.json
            r=client.post('/save',json=dict(receipt=obj['receipt'],heat=obj['heat'],sheet='001'))
            assert r.status_code==200
            row=json.loads(r.data)
            assert row['final']['sheet']=='001' and row['recognized']['heat']==obj['heat']
            print(file.name, obj['heat'],obj['sheet'],obj['status'],'JSON OK',flush=True)
            assert obj['heat'] and obj['sheet']
    else:
        from lxml import html
        from openpyxl import load_workbook
        for case in ('xlsx','csv','текст','80 позиций'):
            if case in ('xlsx','csv'):
                f=next(EX.glob('*.'+case))
                data={'file':(io.BytesIO(f.read_bytes()),f.name)}
            elif case=='текст':
                data={'query':'Труба бесшовная '+chr(1)+'159х8 К52\nБолт М10'}
            else:
                data={'example':'2023'}
            r=client.post('/',data=data)
            assert r.status_code==200
            page=html.fromstring(r.text)
            rows=page.xpath('//article')
            assert len(rows)=={'xlsx':3,'csv':3,'текст':2,'80 позиций':80}[case],len(rows)
            form={'token':page.xpath('//input[@name="token"]/@value')[0]}
            for i,article in enumerate(rows):
                form[f'choice{i}']='0'
                form[f'edit{i}']=article.xpath('./label/textarea')[0].text or ''
            form['edit0']='Тест'+chr(8)+' правки'
            out=client.post('/export',data=form)
            assert out.status_code==200
            sheet=load_workbook(io.BytesIO(out.data)).active
            assert sheet.max_row==len(rows)+1 and sheet['K2'].value=='Тест правки'
            print(case, len(rows), 'Excel OK',flush=True)

if __name__=='__main__':
    print("Загрузка приложения…",flush=True)
    if (ROOT/'appdata/src').is_dir():
        from src.app import create_app
        from src.local_ocr import LocalOCR
        app=create_app(LocalOCR().recognize)
    else:
        from app.defense import create_manager
        app=create_manager()
    with make_server('127.0.0.1',0,app,threaded=True) as server:
        url=f'http://127.0.0.1:{server.server_port}/'
        if '--check' in sys.argv:
            threading.Thread(target=server.serve_forever,daemon=True).start()
            try:
                with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url,timeout=10) as r:
                    assert r.status==200
                verify(app)
                print('Проверка пройдена. Для показа необходимо выполнить файл «Запуск.cmd».')
            finally:
                server.shutdown()
        else:
            print('Адрес приложения в браузере:',url,'\nВо время работы приложения окно должно оставаться открытым. Остановка выполняется клавишами Ctrl+C.',flush=True)
            try:
                webbrowser.open_new_tab(url)
            except OSError:
                pass
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
