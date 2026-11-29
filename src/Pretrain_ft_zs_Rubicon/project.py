"""Working-directory layout. Data, models and results live in $RUBICON_WORKDIR (default: current directory)."""
import json
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
BASE = Path(os.environ.get('RUBICON_WORKDIR', os.getcwd())).resolve()


def datasets():
    return json.loads((BASE/'configs/datasets.json').read_text())


def dataset(name):
    known = next((x for x in datasets() if x['id'] == name), None)
    if known is None:
        raise KeyError(f'{name} is not listed in {BASE}/configs/datasets.json')
    return known


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(value, indent=2, default=str)+'\n')
    tmp.replace(path)
