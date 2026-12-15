"""Registered Q-0048 workload transfer and cost thresholds."""
import argparse
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median

from simulations.cost_engine import (Design, ROWS, TILES, MODES, CAPACITY, BACKING_CAPACITY,
    decode, prefill, footprint, backing, validate_known, require, STREAM_SHA)

ROOT=Path("experiments/cost")
TRAIN_H=(128,1024,4096)
TEST_H=(63,257,769,1537,3073,6143,8193,12289,16381)
TRAIN_P=(17,65,129)
TEST_P=(29,73,137,281,521,1031)
BUS=(8,16,32,64)
REC=(1,4)
PLACES=("CC","CN","NC","NN")
POWER=25.0
FREQ=1_000_000_000
EPS=(0.1,1.0,10.0)


def candidates(bus, rec, place, kind, common=False):
    for rows,tile,mode in product(ROWS,(1,) if kind=="decode" else TILES,("packed",) if kind=="decode" else MODES):
        d=Design(bus,rec,place,rows,tile,mode)
        if footprint(d,kind=="decode")["legal"] and (not common or all(
                footprint(replace(d,placement=p),kind=="decode")["legal"] for p in PLACES)):
            yield d


def tune(bus,rec,place,kind,common=False):
    cases=TRAIN_H if kind=="decode" else TRAIN_P
    choices=[]
    for d in candidates(bus,rec,place,kind,common):
        fn=decode if kind=="decode" else prefill
        totals=[fn(d,n)["cycles"] for n in cases]
        score=sum((Fraction(c,3 if kind=="decode" else n) for c,n in zip(totals,cases,strict=True)),Fraction())
        choices.append((score,d.rows,d.tile,d.mode,d,totals))
    require(bool(choices),"no legal design")
    score,_,_,_,d,totals=min(choices,key=lambda x:x[:4])
    return d,dict(design=asdict(d),training_cycles=totals,score=[score.numerator,score.denominator],legal=len(choices))


def compare(base,alt,steps):
    require(base["cycles"]>0 and alt["cycles"]>0 and steps>0,"comparison")
    c,n=base["cycles"],alt["cycles"]
    saved_link=base["link"]-alt["link"]
    saved_backing=base["backing"]-alt["backing"]
    t_c,t_n=c/FREQ,n/FREQ
    # Link-only illustrative envelope: backing and all other variable coefficients are zero.
    allowed=[(saved_link*e*1e-12+POWER*(t_c-t_n))/t_n for e in EPS]
    return dict(gain_pct=100*(c-n)/c,area_ratio_ceiling=c/n,
                within_latency=(100*n<=105*c),required_area_saving_pct=max(0.0,100*(1-c/n)),
                saved_link=saved_link,saved_backing=saved_backing,
                saved_coefficients=base.get("coefficients",0)-alt.get("coefficients",0),
                link_mj_per_token_at_1pj=saved_link*1e-9/steps,
                illustrative_extra_average_watts=allowed)


def pack(d,result,all_logits):
    return dict(design=asdict(d),scratch=footprint(d,all_logits),service=result)


def wide(bus,rec,target,decode_tuned):
    # Return the minimum width meeting every training time. At 64 return the
    # failure explicitly, not a fictional matched-width success.
    chosen=None
    for b in range(bus,65):
        if (b,rec,"CC") not in decode_tuned:
            decode_tuned[b,rec,"CC"]=tune(b,rec,"CC","decode")[0]
        c=decode_tuned[b,rec,"CC"]
        passed=all(decode(c,h)["cycles"]<=decode(target,h)["cycles"] for h in TRAIN_H)
        chosen=(c,passed)
        if passed:
            break
    return chosen


def same_work(base,alt):
    for key in ("ops","matrices","macs","kv_read","kv_write","attention_calls"):
        require(base[key]==alt[key],"work drift "+key)


def decode_row(bus,rec,h,ds,wides):
    values={}
    for place,d in ds.items():
        values[place]=pack(d,decode(d,h),True)
        d8=replace(d,rows=8)
        values[place+"8"]=pack(d8,decode(d8,h),True)
    for p in ("CC","CN"):
        d=replace(ds[p],buffers=1)
        values[p+"1"]=pack(d,decode(d,h),True)
    for p,source in (("CS","CC"),("NS","NN")):
        for workers,switch in product((16,32),(64,512)):
            d=replace(ds[source],placement=p,workers=workers,switch=switch)
            values[f"{p}{workers}-{switch}"]=pack(d,decode(d,h),True)
    for target,(d,passed) in wides.items():
        values["wide_"+target]=dict(**pack(d,decode(d,h),True),training_match=passed)
    service={k:v["service"] for k,v in values.items()}
    for k,v in service.items():
        same_work(service["CC"],v)
        require(service["CC"]["backing"]==v["backing"],"decode backing drift "+k)
        require(service["CC"]["model"]==v["model"],"decode model drift "+k)
    require(ds["CC"].rows==ds["CN"].rows,"primary row match")
    metrics={k:compare(service["CC"],v,3) for k,v in service.items() if k!="CC"}
    contrasts={
        "KV_at_central_matrix":compare(service["CC"],service["CN"],3),
        "KV_at_near_matrix":compare(service["NC"],service["NN"],3),
        "matrix_at_central_KV":compare(service["CC"],service["NC"],3),
        "matrix_at_near_KV":compare(service["CN"],service["NN"],3),
        "KV_serial":compare(service["CC1"],service["CN1"],3),
        "CN_vs_wide":compare(service["wide_CN"],service["CN"],3),
        "NN_vs_wide":compare(service["wide_NN"],service["NN"],3),
    }
    for p,source in (("CS","CC"),("NS","NN")):
        for workers,switch in product((16,32),(64,512)):
            key=f"{p}{workers}-{switch}"
            contrasts[key+"_vs_dedicated"]=compare(service[source],service[key],3)
    return dict(width=bus,recurrence=rec,history=h,resident=backing(h,3),values=values,
                metrics=metrics,contrasts=contrasts)


def prefill_row(bus,rec,p,ds,common):
    values={}
    transfer={}
    for place,d in ds.items():
        values[place]=pack(d,prefill(d,p),False)
        d8=Design(bus,rec,place)
        values[place+"8"]=pack(d8,prefill(d8,p),False)
        dc=replace(common,placement=place)
        values[place+"_common"]=pack(dc,prefill(dc,p),False)
        cap=footprint(d,True)
        transfer[place]=pack(d,prefill(d,p,True),True) if cap["legal"] else dict(design=asdict(d),scratch=cap,rejected="all-position logits scratch")
    s={k:v["service"] for k,v in values.items()}
    for k,v in s.items():
        same_work(s["CC"],v)
    for place in PLACES:
        require(s["CC_common"]["backing"]==s[place+"_common"]["backing"],"common prefill backing")
        require(s["CC_common"]["coefficients"]==s[place+"_common"]["coefficients"],"common prefill coefficient work")
    metrics={k:compare(s["CC"],v,p) for k,v in s.items() if k!="CC"}
    contrasts={
        "KV_at_central_matrix":compare(s["CC"],s["CN"],p),
        "KV_at_near_matrix":compare(s["NC"],s["NN"],p),
        "matrix_at_central_KV":compare(s["CC"],s["NC"],p),
        "matrix_at_near_KV":compare(s["CN"],s["NN"],p),
        "KV_common":compare(s["CC_common"],s["CN_common"],p),
        "matrix_common":compare(s["CC_common"],s["NC_common"],p),
        "both_common":compare(s["CC_common"],s["NN_common"],p),
        "central_tuned_vs_old":compare(s["CC8"],s["CC"],p),
        "near_tuned_vs_old":compare(s["NN8"],s["NN"],p),
    }
    x={"width":bus,"recurrence":rec,"positions":p,"resident":backing(0,p),"values":values,
       "metrics":metrics,"contrasts":contrasts,"all_logits_transfer":transfer}
    if all("service" in transfer[k] for k in ("CC","NN")):
        x["all_logits_NN_vs_CC"]=compare(transfer["CC"]["service"],transfer["NN"]["service"],p)
    return x


def summarize(rows,field,keys):
    result={}
    for key in keys:
        values=[x[field][key] for x in rows]
        gains=[v["gain_pct"] for v in values]
        result[key]=dict(cases=len(gains),median_pct=median(gains),min_pct=min(gains),max_pct=max(gains),
                         at_least_5=sum(v>=5 for v in gains),no_more_5_slower=sum(v>=-5 for v in gains),
                         latency_eligible=sum(v["within_latency"] for v in values),
                         median_area_ceiling=median(v["area_ratio_ceiling"] for v in values))
    return result


def summarize_all(dec,pre):
    primary=summarize(dec,"contrasts",["KV_at_central_matrix"])["KV_at_central_matrix"]
    primary["passed"]=(primary["median_pct"]>=5 and primary["no_more_5_slower"]==primary["cases"])
    out=dict(primary=primary,decode=summarize(dec,"metrics",["CN","NC","NN","CS16-64","CS32-64","NS16-64","NS32-64"]),
        decode_contrasts=summarize(dec,"contrasts",list(dec[0]["contrasts"])),
        prefill=summarize(pre,"metrics",["CN","NC","NN"]),
        prefill_contrasts=summarize(pre,"contrasts",list(pre[0]["contrasts"])),
        strata={},all_logits_rejected={p:sum("service" not in row["all_logits_transfer"][p] for row in pre) for p in PLACES})
    for bus,rec in product(BUS,REC):
        dr=[x for x in dec if (x["width"],x["recurrence"])==(bus,rec)]
        pr=[x for x in pre if (x["width"],x["recurrence"])==(bus,rec)]
        out["strata"][f"{bus}/{rec}"]=dict(decode=summarize(dr,"metrics",["CN","NC","NN"]),
            decode_contrasts=summarize(dr,"contrasts",["CN_vs_wide","NN_vs_wide","CS16-64_vs_dedicated","CS32-512_vs_dedicated","NS16-64_vs_dedicated","NS32-512_vs_dedicated"]),
            prefill=summarize(pr,"metrics",["CN","NC","NN"]),
            prefill_contrasts=summarize(pr,"contrasts",["both_common","matrix_common","central_tuned_vs_old"]))
    return out


def study():
    checked=validate_known()
    dt,pt={},{}
    training={}
    for bus,rec in product(BUS,REC):
        ds,ps={},{}
        for place in PLACES:
            a,receipt=tune(bus,rec,place,"decode")
            ds[place]=dt[bus,rec,place]=a
            training[f"decode/{bus}/{rec}/{place}"]=receipt
            a,receipt=tune(bus,rec,place,"prefill")
            ps[place]=pt[bus,rec,place]=a
            training[f"prefill/{bus}/{rec}/{place}"]=receipt
        common,receipt=tune(bus,rec,"CC","prefill",True)
        pt[bus,rec,"common"]=common
        training[f"prefill/{bus}/{rec}/common"]=receipt
    wides={}
    for bus,rec in product(BUS,REC):
        for target in ("CN","NN"):
            w,passed=wide(bus,rec,dt[bus,rec,target],dt)
            wides[bus,rec,target]=(w,passed)
            training[f"wide/{bus}/{rec}/{target}"]=dict(design=asdict(w),training_match=passed,
                central=[decode(w,h)["cycles"] for h in TRAIN_H],
                target=[decode(dt[bus,rec,target],h)["cycles"] for h in TRAIN_H])
    # Selection is finished before evaluating any final shape.
    dec=[];pre=[]
    for bus,rec in product(BUS,REC):
        ds={p:dt[bus,rec,p] for p in PLACES}
        ps={p:pt[bus,rec,p] for p in PLACES}
        ws={p:wides[bus,rec,p] for p in ("CN","NN")}
        dec.extend(decode_row(bus,rec,h,ds,ws) for h in TEST_H)
        pre.extend(prefill_row(bus,rec,p,ps,pt[bus,rec,"common"]) for p in TEST_P)
    require(len(dec)==72 and len(pre)==48,"split coverage")
    source={p:sha256(Path(p).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        for p in ("simulations/cost_engine.py","simulations/cost_study.py","docs/COST-PROTOCOL.md",
                  "simulations/sharing_service.py","simulations/sharing_tiles.py","simulations/rejoin_kv_check.py")}
    return dict(protocol="Q-0048/v0.8",stream_sha=STREAM_SHA,source_sha=source,checks=checked,
                capacity=CAPACITY,backing_capacity=BACKING_CAPACITY,
                training_shapes=dict(decode=TRAIN_H,prefill=TRAIN_P),final_shapes=dict(decode=TEST_H,prefill=TEST_P),
                illustrative=dict(frequency_hz=FREQ,baseline_standing_w=POWER,epsilon_link_pj_per_b=EPS,epsilon_backing_pj_per_b=0),
                training=training,decode=dec,prefill=pre,summary=summarize_all(dec,pre))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    require(bool(args.out)!=bool(args.check),"choose --out NEW_FILE or --check")
    report=study()
    canonical=json.dumps(report,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n"
    if args.check:
        require((ROOT/"study.json").read_text()==canonical,"archived study drift")
    else:
        with args.out.open("x",encoding="utf-8",newline="\n") as f:
            f.write(canonical)
    print(json.dumps(report["summary"]["primary"],sort_keys=True))
    print("Validated",report["checks"],"final decode",len(report["decode"]),"prefill",len(report["prefill"]))
if __name__=="__main__":
    main()
