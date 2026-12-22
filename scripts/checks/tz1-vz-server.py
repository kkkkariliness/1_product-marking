import ctypes
import os
from pathlib import Path
from unittest.mock import patch
expand = os.path.expanduser
cache_root = str(Path('.venv').resolve())
short = ctypes.create_unicode_buffer(4096)
assert ctypes.windll.kernel32.GetShortPathNameW(str(Path('models/paddlex').resolve()), short, len(short))
os.environ['PADDLE_PDX_CACHE_HOME'] = short.value
with patch('os.path.expanduser', side_effect=lambda path: cache_root if path == '~' else expand(path)):
    import paddle
from src.app import create_app
from src.engines import build_engine
from src.pipeline import Pipeline, PipelineConfig
create_app(Pipeline(build_engine('paddle'), PipelineConfig()).recognize).run(host='127.0.0.1', port=18572)
