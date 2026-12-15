"""Registered Q-0048 grouped attention and endpoint-cost follow-up."""
import argparse
from dataclasses import asdict,replace
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median

from simulations.blocked_attention import GROUPS,blocked_prefill,block_footprint,checks
from simulations.cost_engine import Design,ROWS,TILES,MODES,decode,footprint,require,ceil
from simulations.cost_study import compare,tune,wide,TRAIN_H,PLACES

ROOT=Path("experiments/cost")
P_TRAIN=(73,281,1031)
P_TEST=(47,91,191,383,769,1537)
P_BUS=(8,12,24,48)
H_TEST=(511,2047,5123,10001,18001)
H_BUS=(9,12,24,48)
REC=(1,4)


def select(bus,r,place,all_logits,serial=False):
    candidates=[]
    rejected=0
    for rows,tile,mode,g in product(ROWS,TILES,MODES,(1,) if serial else GROUPS):
        if g>tile or tile%g:
            continue
        d=Design(bus,r,place,rows,tile,mode)
        cap=block_footprint(d,g,all_logits)
        if not cap["legal"]:
            rejected+=1
            continue
        times=[blocked_prefill(d,p,g,all_logits)["cycles"] for p in P_TRAIN]
        score=sum((Fraction(t,p) for t,p in zip(times,P_TRAIN,strict=True)),Fraction())
        candidates.append((score,rows,tile,mode,g,d,times))
    require(bool(candidates),"no legal grouped design")
    score,_,_,_,g,d,times=min(candidates,key=lambda x:x[:5])
    return (d,g),dict(design=asdict(d),group=g,training_cycles=times,
        legal=len(candidates),rejected_capacity=rejected,score=[score.numerator,score.denominator])


def pack(d,g,p,all_logits):
    return dict(design=asdict(d),group=g,scratch=block_footprint(d,g,all_logits),
                service=blocked_prefill(d,p,g,all_logits))


def summarize(values):
    gains=[x["gain_pct"] for x in values]
    return dict(cases=len(gains),min_pct=min(gains),median_pct=median(gains),max_pct=max(gains),
                at_least_5=sum(x>=5 for x in gains),latency_eligible=sum(x["within_latency"] for x in values),
                min_area_ceiling=min(x["area_ratio_ceiling"] for x in values))


def fixed_row(bus,r,p):
    d=Design(bus,r,rows=8,tile=8)
    values={}
    for place,g in product(("CC","CN"),(1,8)):
        values[f"{place}{g}"]=pack(replace(d,placement=place),g,p,False)
    s={k:v["service"] for k,v in values.items()}
    for place in ("CC","CN"):
        require(s[place+"1"]["model"]==s[place+"8"]["model"],"matched weight work")
        require(s[place+"1"]["macs"]==s[place+"8"]["macs"],"matched causal work")
    return dict(width=bus,recurrence=r,positions=p,values=values,
        reuse_fraction=s["CC8"]["kv_read"]/s["CC1"]["kv_read"],
        placement_serial=compare(s["CC1"],s["CN1"],p),
        placement_grouped=compare(s["CC8"],s["CN8"],p),
        central_reuse=compare(s["CC1"],s["CC8"],p),
        near_reuse=compare(s["CN1"],s["CN8"],p))


def tuned_row(bus,r,p,all_logits,selected):
    values={}
    for place in PLACES:
        for mode in ("grouped","serial"):
            d,g=selected[bus,r,all_logits,place,mode]
            values[f"{place}/{mode}"]=pack(d,g,p,all_logits)
    s={k:v["service"] for k,v in values.items()}
    base=s["CC/grouped"]
    for row in s.values():
        for k in ("macs","ops","kv_write","matrices","logical_kv_operand_bytes"):
            require(row[k]==base[k],"tuned causal work drift "+k)
    return dict(width=bus,recurrence=r,positions=p,all_logits=all_logits,values=values,
        contrasts={k:compare(base,row,p) for k,row in s.items() if k!="CC/grouped"},
        reuse={p_:compare(s[p_+"/serial"],s[p_+"/grouped"],p) for p_ in PLACES})


def extra_port(service,port,copies):
    require(port in (64,128) and copies in (1,2),"port sensitivity")
    payload=service.get("matrix_endpoint",0)+service.get("kv_endpoint",0)
    cost=copies*ceil(payload,port)
    return dict(**{**service,"cycles":service["cycles"]+cost},
                extra_endpoint_cycles=cost,extra_endpoint_access_bytes=copies*payload)


def threshold(base,alt):
    saved=base["link"]-alt["link"]
    return (25.0*(alt["cycles"]-base["cycles"])/1e9/saved*1e12 if saved>0 else None)


def endpoint_row(bus,r,h,selected,wider):
    ds={p:selected[bus,r,p] for p in PLACES}
    wide_design,met=wider[bus,r]
    s={p:decode(d,h) for p,d in ds.items()}
    cw=decode(wide_design,h)
    values={}
    for p in ("CN","NC","NN"):
        for port,copies in product((64,128),(1,2)):
            x=extra_port(s[p],port,copies)
            require(s[p]["backing"]==x["backing"] and s[p]["link"]==x["link"],"endpoint payload")
            values[f"{p}/{port}/{copies}"]=dict(service=x,same_link=compare(s["CC"],x,3),
                wider=compare(cw,x,3),equal_link_pj_per_byte=threshold(cw,x))
    return dict(width=bus,recurrence=r,history=h,designs={p:asdict(d) for p,d in ds.items()},
        base=s,wider=dict(design=asdict(wide_design),training_match=met,service=cw),
        unpenalized={p:dict(same_link=compare(s["CC"],s[p],3),wider=compare(cw,s[p],3),
                            equal_link_pj_per_byte=threshold(cw,s[p])) for p in ("CN","NC","NN")},
        penalties=values)


def study():
    checked=checks()
    training={}
    selected={}
    for bus,r,all_logits,place,mode in product(P_BUS,REC,(False,True),PLACES,("grouped","serial")):
        d,receipt=select(bus,r,place,all_logits,serial=(mode=="serial"))
        selected[bus,r,all_logits,place,mode]=d
        training[f"prefill/{bus}/{r}/{int(all_logits)}/{place}/{mode}"]=receipt
    dect={}
    wider={}
    for bus,r in product(H_BUS,REC):
        for p in PLACES:
            d,receipt=tune(bus,r,p,"decode")
            dect[bus,r,p]=d
            training[f"decode/{bus}/{r}/{p}"]=receipt
        d,met=wide(bus,r,dect[bus,r,"NN"],dect)
        wider[bus,r]=(d,met)
        training[f"wider/{bus}/{r}"]=dict(design=asdict(d),training_match=met,
            cc=[decode(d,h)["cycles"] for h in TRAIN_H],
            nn=[decode(dect[bus,r,"NN"],h)["cycles"] for h in TRAIN_H])
    # Never choose schedules after evaluating the fresh cases.
    fixed=[fixed_row(b,r,p) for b,r,p in product(P_BUS,REC,P_TEST)]
    tuned=[tuned_row(b,r,p,logits,selected) for b,r,logits,p in product(P_BUS,REC,(False,True),P_TEST)]
    endpoints=[endpoint_row(b,r,h,dect,wider) for b,r,h in product(H_BUS,REC,H_TEST)]
    require(len(fixed)==48 and len(tuned)==96 and len(endpoints)==40,"split shape")
    summary=dict(fixed={
        "KV_read_fraction_max":max(x["reuse_fraction"] for x in fixed),
        "KV_read_fraction_min":min(x["reuse_fraction"] for x in fixed),
        "read_gate":sum(x["reuse_fraction"]<=0.25 for x in fixed),
        "grouped_placement":summarize([x["placement_grouped"] for x in fixed]),
        "serial_placement":summarize([x["placement_serial"] for x in fixed]),
        "central_reuse":summarize([x["central_reuse"] for x in fixed]),
        "near_reuse":summarize([x["near_reuse"] for x in fixed])},
        tuned={},endpoint={})
    summary["fixed"]["passed"]=summary["fixed"]["read_gate"]==48 and summary["fixed"]["grouped_placement"]["at_least_5"]==0
    for logits in (False,True):
        rows=[x for x in tuned if x["all_logits"]==logits]
        summary["tuned"]["all" if logits else "last"]={
            "placement":{p:summarize([x["contrasts"][p+"/grouped"] for x in rows]) for p in ("CN","NC","NN")},
            "reuse":{p:summarize([x["reuse"][p] for x in rows]) for p in PLACES},
            "group_choices":{p:{str(g):sum(x["values"][p+"/grouped"]["group"]==g for x in rows) for g in GROUPS} for p in PLACES},
            "strata":{f"{b}/{r}":{p:summarize([x["contrasts"][p+"/grouped"] for x in rows if (x["width"],x["recurrence"])==(b,r)])
                             for p in ("CN","NC","NN")} for b,r in product(P_BUS,REC)}}
    for mode in ("unpenalized","penalties"):
        keys=endpoints[0][mode].keys()
        out={}
        for key in keys:
            rows=[x[mode][key] for x in endpoints]
            th=[x["equal_link_pj_per_byte"] for x in rows if x["equal_link_pj_per_byte"] is not None]
            out[key]=dict(same_link=summarize([x["same_link"] for x in rows]),
                          wider=summarize([x["wider"] for x in rows]),
                          equal_link_pj_per_byte_max=max(th) if th else None,
                          equal_link_pj_per_byte_min=min(th) if th else None,
                          defined=len(th))
        summary["endpoint"][mode]=out
    source={p:sha256(Path(p).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        for p in ("simulations/blocked_attention.py","simulations/blocked_study.py",
            "simulations/cost_engine.py","simulations/cost_study.py","docs/BLOCKED-ATTENTION-PROTOCOL.md")}
    return dict(checks=checked,source_sha=source,training=training,
                fixed=fixed,tuned=tuned,endpoints=endpoints,summary=summary)


def canonical(x):
    return (json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def index(data,raw):
    return {**{k:v for k,v in data.items() if k not in ("fixed","tuned","endpoints")},
            "raw":dict(path="blocked.json.gz",sha256=sha256(raw).hexdigest(),bytes=len(raw),
                       fixed_rows=len(data["fixed"]),tuned_rows=len(data["tuned"]),endpoint_rows=len(data["endpoints"]))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out",type=Path)
    group.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=study()
    raw=canonical(data)
    if args.check:
        archived=gzip.decompress((ROOT/"blocked.json.gz").read_bytes())
        require(archived==raw,"follow-up drift")
        require(json.loads((ROOT/"blocked-summary.json").read_text())==index(json.loads(raw),raw),"summary drift")
    else:
        dst=args.out
        dst.mkdir(parents=True,exist_ok=True)
        with (dst/"blocked.json.gz").open("xb") as file:
            with gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0) as zipped:
                zipped.write(raw)
        with (dst/"blocked-summary.json").open("x",encoding="utf-8",newline="\n") as file:
            file.write(json.dumps(index(json.loads(raw),raw),sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(json.dumps(data["summary"]["fixed"],sort_keys=True))
    print("Validated",data["checks"],"fresh fixed/tuned/endpoint rows",len(data["fixed"]),len(data["tuned"]),len(data["endpoints"]))
    print("Uncompressed SHA-256",sha256(raw).hexdigest())

if __name__=="__main__":
    main()
