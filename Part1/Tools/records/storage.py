"""Atomic numerical records and collection of explicitly identified experiment artifacts."""
from pathlib import Path
import csv
import hashlib
import json
import os


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(temporary,path)


def write_csv(path,rows):
    path=Path(path);rows=list(rows)
    if not rows:raise ValueError('Cannot publish an empty result table.')
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with temporary.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    os.replace(temporary,path)


def merge_csv(path, rows, keys):
    """Update measured cases while retaining all unrelated scenes and methods."""
    path = Path(path)
    previous = []
    if path.exists():
        with path.open(newline='') as stream:
            previous = list(csv.DictReader(stream))
    values = {tuple(str(row.get(key, '')) for key in keys): row for row in previous}
    incoming = set()
    for row in rows:
        identity = tuple(str(row.get(key, '')) for key in keys)
        if identity in incoming:
            raise ValueError(f'Duplicate incoming result: {identity}')
        incoming.add(identity)
        values[identity] = row
    write_csv(path, values.values())
    return path
