"""One KV stream across a known, causally masked prompt query block."""
from collections import Counter
from functools import lru_cache

from simulations.cost_engine import (Design, LAYERS, KV_BYTES, CAPACITY, require,
    attention, prefill, footprint, attn_sum, ceil)

GROUPS=(1,2,4,8,16)
STATE_PER_QUERY=66048

def validate(prefix,g,link,near,rec,buffers):
    require(type(prefix) is int and prefix>=0 and type(g) is int and 1<=g<=16
            and prefix+g<=40960 and type(link) is int and 8<=link<=64
            and type(near) is bool and rec in (1,4) and buffers in (1,2),"block provision")


def active(prefix,g,k):
    """1-based key position; a query may update only when key <= query."""
    require(1<=k<=prefix+g,"key position")
    return min(g,prefix+g-k+1)


def pack(prefix,g,link,near,rec,buffers,elapsed,dma_busy,compute_busy,calls):
    end=prefix+g
    incidences=g*prefix+g*(g+1)//2
    unit=64+128*rec+2+32+3*128
    require(calls==ceil(end,4) and compute_busy==incidences*unit,"causal operation coverage")
    return dict(cycles=g*(1+256+1024)+elapsed+(2*(12+ceil(g*16384,link)) if near else 0),
        read_bytes=end*KV_BYTES,
        link_bytes=g*32768 if near else end*KV_BYTES,
        logical_read_bytes=incidences*KV_BYTES,updates=incidences,chunks=calls,
        dma_busy=dma_busy,compute_busy=compute_busy)


def group_explicit(prefix,g,link,near,rec,buffers=2):
    """Independent per-chunk event oracle with per-query incidence loop."""
    validate(prefix,g,link,near,rec,buffers)
    end=prefix+g
    unit=64+128*rec+2+32+3*128
    width=64 if near else link
    dma=alu=0
    free=[0]*buffers
    busy_d=busy_c=0
    calls=0
    for start in range(1,end+1,4):
        n=min(4,end-start+1)
        # Compare actual query/key coordinates, independent of active formula.
        incidences=sum(k<=q for k in range(start,start+n) for q in range(prefix+1,end+1))
        d=12+ceil(n*KV_BYTES,width)
        c=incidences*unit
        slot=calls%buffers
        dma=max(dma,free[slot])+d
        alu=max(dma,alu)+c
        free[slot]=alu
        calls+=1
        busy_d+=d
        busy_c+=c
    return pack(prefix,g,link,near,rec,buffers,alu,busy_d,busy_c,calls)


@lru_cache(maxsize=131072,typed=True)
def group(prefix,g,link,near,rec,buffers=2):
    """Collapse maximal equal prefix chunks, then replay at most five tails."""
    validate(prefix,g,link,near,rec,buffers)
    end=prefix+g
    unit=64+128*rec+2+32+3*128
    width=64 if near else link
    full=(prefix+1)//4
    d=12+ceil(4*KV_BYTES,width)
    c=4*g*unit
    busy_d=full*d
    busy_c=full*c
    dma=alu=0
    free=[0]*buffers
    if full:
        if buffers==1:
            alu=full*(d+c)
            dma=alu-c
            free[0]=alu
        else:
            period=max(d,c)
            alu=d+c+(full-1)*period
            # DMA completions lag by the fill when compute is slower.
            dma=full*d if d>=c or full==1 else 2*d+(full-2)*c
            free[(full-1)%2]=alu
            if full>=2:
                free[(full-2)%2]=alu-period
    calls=full
    for start in range(4*full+1,end+1,4):
        n=min(4,end-start+1)
        m=sum(active(prefix,g,k) for k in range(start,start+n))
        d=12+ceil(n*KV_BYTES,width)
        c=m*unit
        slot=calls%buffers
        dma=max(dma,free[slot])+d
        alu=max(dma,alu)+c
        free[slot]=alu
        busy_d+=d
        busy_c+=c
        calls+=1
    return pack(prefix,g,link,near,rec,buffers,alu,busy_d,busy_c,calls)


def groups(positions,tile,g):
    require(type(positions) is int and positions>=1 and type(tile) is int
            and type(g) is int and g in GROUPS and tile>=g and tile%g==0,"query tiling")
    for first in range(0,positions,tile):
        stop=min(positions,first+tile)
        for start in range(first,stop,g):
            yield start,min(g,stop-start)


@lru_cache(maxsize=8192)
def whole_attention(positions,tile,g,link,near,rec):
    out=Counter()
    for prefix,n in groups(positions,tile,g):
        a=group(prefix,n,link,near,rec)
        out.update(attention_cycles=LAYERS*a["cycles"],
            attention_calls=LAYERS*n,kv_read=LAYERS*a["read_bytes"],
            link=LAYERS*a["link_bytes"],
            kv_endpoint=LAYERS*n*32768 if near else 0,
            local=LAYERS*(a["read_bytes"]+a["logical_read_bytes"]+32768*n),
            logical_kv_operand_bytes=LAYERS*a["logical_read_bytes"],
            query_groups=LAYERS,macs=LAYERS*KV_BYTES*a["updates"],
            ops=LAYERS*n,attention_dma=LAYERS*a["dma_busy"],
            attention_compute=LAYERS*a["compute_busy"],transition_cycles=0)
    require(out["logical_kv_operand_bytes"]==LAYERS*KV_BYTES*positions*(positions+1)//2
            and out["attention_calls"]==LAYERS*positions,"global causal coverage")
    require(out["kv_read"]<=out["logical_kv_operand_bytes"],"group reuse")
    return dict(out)


def block_footprint(design,g,all_logits):
    require(g in GROUPS and g<=design.tile and design.tile%g==0,"query group")
    base=footprint(design,all_logits)
    extra=(g-1)*STATE_PER_QUERY
    result=dict(**base,query_extra=extra)
    result["total"]+=extra
    result["legal"]=result["total"]<=CAPACITY
    return result


@lru_cache(maxsize=65536)
def blocked_prefill(design,positions,g,all_logits=False):
    require(isinstance(design,Design) and not design.shared and design.workers==32
            and design.buffers==2,"blocked provision")
    require(block_footprint(design,g,all_logits)["legal"],"block scratch capacity")
    original=prefill(design,positions,all_logits)
    old=attn_sum(design,0,positions)
    new=whole_attention(positions,design.tile,g,design.link,design.kv_near,design.recurrence)
    out=original.copy()
    for key in old:
        require(out.get(key,0)>=old[key],"old attention is included")
        out[key]=out.get(key,0)-old[key]+new.get(key,0)
    out["cycles"]=original["cycles"]-old["attention_cycles"]+new["attention_cycles"]
    out["backing"]=out["model"]+out["kv_read"]+out["kv_write"]
    out["logical_kv_operand_bytes"]=new["logical_kv_operand_bytes"]
    out["query_groups"]=new["query_groups"]
    for k in ("macs","ops","attention_calls","kv_write","model","matrices","coefficients"):
        require(out[k]==original[k],"blocked work drift "+k)
    require(out["kv_read"]==LAYERS*KV_BYTES*sum(h+n for h,n in groups(positions,design.tile,g)),
            "fetch geometry")
    if g==1:
        require(all(out[k]==v for k,v in original.items()),"group-one drift")
    return out


def checks():
    counts=Counter()
    for h in (0,1,3,4,5,7,8,13,31,127,997):
        for g in (1,2,3,4,7,8,16):
            for b in (8,12,24,48,64):
                for near in (False,True):
                    for r in (1,4):
                        for buffers in (1,2):
                            args=(h,g,b,near,r,buffers)
                            a=group(*args)
                            require(a==group_explicit(*args),"group event mismatch")
                            counts["explicit"]+=1
                            if g==1:
                                old=attention(h+1,b,near,32,r,buffers)
                                require(all(a[k]==v for k,v in old.items()),"single-query recurrence")
                                counts["one_query"]+=1
    return dict(counts)
