"""Conditional resource requirements and scaled single-session service. CPU-only."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import gzip
import json
from math import ceil as ceil_num
from statistics import median

from simulations.cost_engine import (Design, geometry, footprint, backing, decode, tile_elapsed,
    LAYERS, KV_BYTES, MODEL, CAPACITY, BACKING_CAPACITY, require, ceil)
from simulations.sharing_tiles import Machine
from simulations.sharing_service import private_ops
from simulations.sharing_interrupt import layers, scan
from simulations.sharing_admission import dispatch

HISTORIES = (320,512,641,832,2053,4096,8197,16384)
TARGETS = {320: (6.209,118.309),512:(5.032,106.270),832:(4.443,75.342)}
CLOCK = 10**9
# resource tuple lanes, backing, local, external link, attention owners, recurrence
GRID = tuple(v for v in product((128,512,1024,2048),(64,256,512),(128,512),(8,32,64,256,512),(1,2,4,8),(1,4))
    if v[3] <= min(v[1],v[2]))
FILES = ('docs/RESOURCE-FLOOR-PROTOCOL.md','simulations/resource_floor.py','simulations/cost_engine.py',
         'simulations/sharing_service.py','simulations/rejoin_shards.py','experiments/mission/comparison.md')

def explicit(tiles):
    dma = alu = 0
    free = [0,0]
    for i,(d,c) in enumerate(tiles):
        dma = max(dma,free[i%2])+d
        alu = max(dma,alu)+c
        free[i%2] = alu
    return alu

def elapsed(n, tile, fn):
    full, tail = divmod(n,tile)
    d,c = fn(tile)
    dt,ct = fn(tail) if tail else (0,0)
    return tile_elapsed(d,c,dt,ct,full,tail,2)

def payload(n,w,s):
    return n*s, n*w, 4*(n+w)

@lru_cache(None)
def matrix(v, near, shape):
    lanes,bw,local,link,_,_ = v
    n,w,s=shape
    width=min(bw,local) if near else min(bw,link,local)
    def tile(m):
        return 12+ceil(m*s,width),ceil(m*s,local)+2*ceil(m*w,lanes)+ceil(4*m,local)
    time=elapsed(n,16,tile)+1+ceil(4*w,local)
    if near: time += 24+ceil(4*w,link)+ceil(4*n,link)
    return time

@lru_cache(None)
def matrix_sum(v, near):
    g=geometry()
    # lanes, bandwidth and placement alone matter for matrix; owner/r do not
    t=bytes_=mac=endpoint=0
    for part in ('body','head'):
        for (n,w,s),reps in g[part].items():
            b,m,e=payload(n,w,s)
            t+=reps*matrix(v,near,(n,w,s)); bytes_+=reps*b; mac+=reps*m; endpoint+=reps*e
    return t,bytes_,mac,endpoint

@lru_cache(None)
def private(v):
    lanes,bw,local,link,_,_=v
    h=Machine('packed',min(bw,link),local=local,lanes=lanes,rows=16,store=local)
    out=Counter()
    for pos in range(3):
        instructions=[x for _,_,p,_ in layers() for x in p[pos] if x[0]!='ATTENTION']
        out.update(private_ops(h,pos,instructions))
    return out['private'],out['model'],out['kv_write'],3*(dispatch(1)+scan(h))

def shard_sizes(n,owners):
    return tuple(n//owners+int(i<n%owners) for i in range(owners))

@lru_cache(None)
def attention(v,near,n):
    _,bw,local,link,owners,r=v
    width=(min(bw,local) if near else min(bw,link,local))//owners
    ownlocal=local//owners
    def tile(m): return 12+ceil(m*8192,width),m*(ceil(8192,ownlocal)+128*r+2+32+3*128)
    sizes=shard_sizes(n,owners)
    require(min(sizes)>0 and sum(sizes)==n,'nonempty balanced partition')
    service=max(elapsed(x,4,tile) for x in sizes)
    root=(owners-1)*(24+ceil(16384,local)+ceil(33280,local)+32+129*3)
    external=2*(12+ceil(16384,link)) if near else 0
    return service+root+external+1+ceil(32768,local)+1024

@lru_cache(None)
def run(v,near,H):
    _,_,local,link,owners,_=v
    scratch=footprint(Design(32,1,'NN' if near else 'CC',16),True)['total']+(owners-1)*115200
    require(scratch<=CAPACITY and backing(H,3)<=BACKING_CAPACITY,'capacity')
    mt,mb,mac,me=matrix_sum(v,near)
    st,sb,kw,ctrl=private(v)
    ns=range(H+1,H+4)
    attn=LAYERS*sum(attention(v,near,n) for n in ns)
    kr=LAYERS*KV_BYTES*sum(ns)
    require(kw==3*LAYERS*KV_BYTES,'append')
    model=mb*3+sb
    endpoint=3*me+3*LAYERS*32768 if near else 0
    link_bytes=sb+kw+(endpoint if near else mb*3+kr)
    cycles=mt*3+st+ctrl+attn
    # Charge copies individually per useful step (matrix and KV endpoint payload is constant).
    penalty=6*ceil(endpoint//3,local) if near else 0
    require(endpoint%3==0,'endpoint alignment')
    return dict(cycles=cycles,penalized=cycles+penalty,matrix=mt*3,scalar=st,control=ctrl,attention=attn,
        model=model,kv_read=kr,kv_write=kw,backing=model+kr+kw,link=link_bytes,endpoint=endpoint,
        internal=3*LAYERS*(owners-1)*(16384+33280),projection_macs=mac*3,
        fp64_vector_ops=LAYERS*sum(ns)*20480,scratch=scratch,resident=backing(H,3))

def checks():
    # Independent explicit tile scheduling, including irregular generic tile counts.
    count=Counter()
    for bw,local,link,r,owners in product((64,256,512),(128,512),(8,32,64,256,512),(1,4),(1,2,4,8)):
        if link>min(bw,local): continue
        v=(512,bw,local,link,owners,r)
        for near in (False,True):
            width=min(bw,local) if near else min(bw,link,local)
            for n,w,s in ((7,256,144),(39,512,420),(67,1024,576),(512,256,210)):
                tiles=[]
                for start in range(0,n,16):
                    m=min(16,n-start)
                    tiles.append((12+ceil(m*s,width),ceil(m*s,local)+2*ceil(m*w,512)+ceil(4*m,local)))
                expected=explicit(tiles)+1+ceil(4*w,local)+(24+ceil(4*w,link)+ceil(4*n,link) if near else 0)
                require(expected==matrix(v,near,(n,w,s)),'matrix anchor')
                count['matrix_explicit']+=1
            for n in (17,33,65,123):
                times=[]
                for k in shard_sizes(n,owners):
                    tiles=[]
                    for start in range(0,k,4):
                        m=min(k-start,4)
                        tiles.append((12+ceil(m*8192,width//owners),m*(ceil(8192,local//owners)+128*r+418)))
                    times.append(explicit(tiles))
                root=(owners-1)*(24+ceil(16384,local)+ceil(33280,local)+419)
                expected=max(times)+root+(2*(12+ceil(16384,link)) if near else 0)+1+ceil(32768,local)+1024
                require(expected==attention(v,near,n),'attention anchor')
                count['attention_explicit']+=1
    for link,r,near,H in product((8,32,64),(1,4),(False,True),(320,512,832)):
        v=(128,64,128,link,1,r)
        a=run(v,near,H); b=decode(Design(link,r,'NN' if near else 'CC',16),H)
        for k,old in [('cycles','cycles'),('matrix','matrix_cycles'),('scalar','scalar_cycles'),('control','control_cycles'),('attention','attention_cycles'),('model','model'),('kv_read','kv_read'),('kv_write','kv_write'),('backing','backing'),('link','link')]:
            require(a[k]==b[old],f'base {k} {v} {near} {H} {a[k]} {b[old]}')
        count['base']+=1
    # Existing 4-owner near timing, no change to physical resource assumptions.
    from simulations.rejoin_shards import service
    for n,r in product((128,511,1024,4099),(1,4)):
        v=(128,64,128,32,4,r)
        require(attention(v,True,n)==service(n,32,r,128)['cycles'],'four-owner anchor')
        count['four_owner']+=1
    return dict(count)

def rate(record,key='cycles'):
    return 3*CLOCK/record[key]

def dominates(a,b):
    return a!=b and all(x<=y for x,y in zip(a,b))

def pareto(vectors):
    # Sort lexicographically: no future vector can dominate a retained one.
    out=[]
    for v in sorted(set(vectors)):
        if not any(dominates(x,v) for x in out): out.append(v)
    return out

def target_summary(rows,H,r,place,key,target):
    eligible=[tuple(row['v'][:5]) for row in rows if row['H']==H and row['v'][5]==r and rate(row[place],key)>=target]
    return dict(count=len(eligible),pareto=pareto(eligible))

def build():
    validated=checks()
    rows=[]
    for H,v in product(HISTORIES,GRID):
        a,b=run(v,False,H),run(v,True,H)
        require(all(a[k]==b[k] for k in ('model','kv_read','kv_write','backing','projection_macs','fp64_vector_ops','resident')),'work parity')
        rows.append(dict(H=H,v=v,CC=a,NN=b))
    summary={}
    for H in HISTORIES:
        byH=[x for x in rows if x['H']==H]
        a=byH[0]['CC']; b=byH[0]['NN']
        targets=[10,20,40,80,120]+list(TARGETS.get(H,()))
        floors={str(R):dict(backing_GBs=a['backing']*R/3e9,model_GBs=a['model']*R/3e9,
                    projection_lanes=ceil_num(a['projection_macs']*R/(3*CLOCK)),
                    fp64_vector_Gops=a['fp64_vector_ops']*R/3e9,
                    CC_link_GBs=a['link']*R/3e9,NN_link_GBs=b['link']*R/3e9) for R in targets}
        result=dict(floors=floors,resident=a['resident'],backing_bytes_per_three=a['backing'],projection_macs_per_three=a['projection_macs'],link_CC_per_three=a['link'],link_NN_per_three=b['link'],recurrence={})
        for r in (1,4):
            rr=[x for x in byH if x['v'][5]==r]
            best={}
            for place,key in [('CC','cycles'),('NN','cycles'),('NN','penalized')]:
                top=max(rr,key=lambda x:rate(x[place],key))
                best[place+'/'+key]=dict(rate=rate(top[place],key),v=top['v'])
            base=[x for x in rr if x['v'][0:3]==(128,64,128) and x['v'][4]==1]
            gains=[100*(1-x['NN']['penalized']/x['CC']['cycles']) for x in rr]
            result['recurrence'][str(r)]=dict(best=best,base_max={p:max(rate(x[p]) for x in base) for p in ('CC','NN')},
                matched_penalized_gain=dict(median=median(gains),min=min(gains),max=max(gains),at_least_5=sum(y>=5 for y in gains),count=len(gains)),
                targets={str(R):{p+'/'+k:target_summary(rr,H,r,p,k,R) for p,k in [('CC','cycles'),('NN','cycles'),('NN','penalized')]} for R in targets})
        summary[str(H)]=result
    source_sha={f:sha256(Path(f).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in FILES}
    data=dict(checks=validated,grid_vectors=len(GRID),rows=rows)
    raw=json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    report=dict(checks=validated,source_sha=source_sha,raw=dict(rows=len(rows),sha256=sha256(raw).hexdigest(),bytes=len(raw)),summary=summary)
    return raw,report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--check',action='store_true');p.add_argument('--out',type=Path,default=Path('experiments/cost'))
    args=p.parse_args()
    raw,report=build()
    paths=(args.out/'resource.json.gz',args.out/'resource-summary.json')
    if args.check:
        require(gzip.decompress(paths[0].read_bytes())==raw,'raw changed')
        require(json.loads(paths[1].read_text())==json.loads(json.dumps(report)),'summary changed')
    else:
        paths[0].write_bytes(gzip.compress(raw,mtime=0)); paths[1].write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(report['raw'],report['checks'])
