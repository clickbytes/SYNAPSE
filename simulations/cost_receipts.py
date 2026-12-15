"""Lossless compact archive and verification of Q-0048's frozen study."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from simulations.cost_study import study, ROOT
from simulations.cost_engine import require

RAW=ROOT/"study.json.gz"
INDEX=ROOT/"summary.json"

def canonical(data):
    return (json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()

def index(data,raw):
    return {**{k:v for k,v in data.items() if k not in ("decode","prefill")},
            "raw":dict(path=RAW.name,encoding="gzip",format="canonical JSON with LF",
                       sha256=sha256(raw).hexdigest(),bytes=len(raw),
                       decode_rows=len(data["decode"]),prefill_rows=len(data["prefill"]))}

def make(source):
    raw=Path(source).read_bytes()
    data=json.loads(raw)
    require(raw==canonical(data),"raw evidence was changed")
    RAW.parent.mkdir(parents=True,exist_ok=True)
    with RAW.open("xb") as file:
        with gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0) as zipped:
            zipped.write(raw)
    with INDEX.open("x",encoding="utf-8",newline="\n") as file:
        file.write(json.dumps(index(data,raw),sort_keys=True,indent=2,allow_nan=False)+"\n")

def verify(recompute=True):
    raw=gzip.decompress(RAW.read_bytes())
    data=json.loads(raw)
    require(raw==canonical(data),"noncanonical archived data")
    require(json.loads(INDEX.read_text())==index(data,raw),"index drift")
    if recompute:
        require(raw==canonical(study()),"frozen study drift")
    return index(data,raw)["raw"]

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--pack",type=Path)
    group.add_argument("--check",action="store_true")
    args=p.parse_args()
    if args.pack:
        make(args.pack)
    print(verify(recompute=args.check))
