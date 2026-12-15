"""Three-stage conditional streaming service. Additional engines, banks and ports are not free."""
import argparse, gzip, json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from itertools import product
from statistics import median
from simulations.resource_floor import run, pareto, TARGETS, CLOCK
from simulations.cost_engine import geometry, ceil, require, CAPACITY

HISTORIES=(320,512,641,832,1601,4099,12293)
VECTORS=tuple((2048,b,512,l,o,r,u,s) for b,l,o,r,u,s in
    product((256,512),(8,32,256,512),(4,8),(1,4),(512,1024,2048),(512,2048,8192)) if l<=b)
MODES=('serial_port','stream_port')
FILES=('docs/PROJECTION-PIPELINE-PROTOCOL.md','simulations/projection_pipeline.py','simulations/resource_floor.py',
       'simulations/cost_engine.py')

def pipe(tiles):
    a=b=c=0
    packed=[0,0]; decoded=[0,0]
    for i,(d,u,m) in enumerate(tiles):
        k=i%2
        a=max(a,packed[k])+d
        b=max(a,b,decoded[k])+u
        packed[k]=b
        c=max(b,c)+m
        decoded[k]=c
    return c

def reference(tiles):
    # Independent precedence-DAG calculation: nodes by stage and tile.
    da=[]; db=[]; dc=[]
    for i,t in enumerate(tiles):
        da.append(t[0]+max(da[i-1] if i else 0, db[i-2] if i>=2 else 0))
        db.append(t[1]+max(da[i],db[i-1] if i else 0, dc[i-2] if i>=2 else 0))
        dc.append(t[2]+max(db[i],dc[i-1] if i else 0))
    return dc[-1]

def tile(v,near,mode,w,s,m):
    lanes,bw,local,link,_,_,U,S=v
    width=min(bw,local) if near else min(bw,local,link)
    ld=ceil(m*s,local); de=ceil(m*w,U); wr=ceil(4*m*w,S)
    rd=wr; mac=ceil(m*w,lanes); co=ceil(4*m,local)
    if mode=='stream_port': u,c=ld+max(de,wr),max(rd,mac)+co
    else: u,c=ld+de+wr,rd+mac+co
    return 12+ceil(m*s,width),u,c

@lru_cache(None)
def matrix(v,near,mode,shape):
    _,_,local,link,_,_,_,_=v
    n,w,s=shape
    full,tail=divmod(n,16)
    tiles=[tile(v,near,mode,w,s,16)]*full
    if tail: tiles.append(tile(v,near,mode,w,s,tail))
    return pipe(tiles)+1+ceil(4*w,local)+(24+ceil(4*w,link)+ceil(4*n,link) if near else 0)

@lru_cache(None)
def mat_total(v,near,mode):
    # v already canonicalized (owners and recurrence do not affect projection).
    return 3*sum(matrix(v,near,mode,shape)*c for part in ('head','body') for shape,c in geometry()[part].items())

def scratch_extra():
    return 2*4*16*max(w for part in ('body','head') for _,w,_ in geometry()[part])

def service(v,near,mode,H):
    a=run(v[:6],near,H)
    scratch=a['scratch']+scratch_extra()
    if scratch>CAPACITY: return None
    v2=(*v[:4],1,1,*v[6:])
    mat=mat_total(v2,near,mode)
    time=a['cycles']-a['matrix']+mat
    penalized=time+a['penalized']-a['cycles']
    return dict(cycles=time,penalized=penalized,matrix=mat,scratch=scratch,
                decoded_bytes=8*a['projection_macs'],baseline=a['cycles'],
                baseline_penalized=a['penalized'],backing=a['backing'],link=a['link'],
                fp64_vector_ops=a['fp64_vector_ops'],projection_macs=a['projection_macs'])

def checks():
    n=0
    for v in VECTORS[::7]:
        for near,mode,shape in product((False,True),MODES,((1,256,144),(16,512,420),(17,256,210),(67,1024,576),(512,256,210))):
            a,w,s=shape
            tiles=[tile(v,near,mode,w,s,min(16,a-i)) for i in range(0,a,16)]
            require(pipe(tiles)==reference(tiles),'pipeline recurrence')
            if len(tiles)==1: require(pipe(tiles)==sum(tiles[0]),'single tile')
            n+=1
    for a,b,c in product(range(1,8),repeat=3):
        tiles=[(a,b,c),(c,a,b),(b,c,a),(a,c,b),(c,b,a)]
        require(pipe(tiles)==reference(tiles),'irregular pipeline')
        n+=1
    return n

def rate(x,key):
    return 3*CLOCK/x[key]

def build():
    ck=checks()
    rows=[]
    for H,v in product(HISTORIES,VECTORS):
        row=dict(H=H,v=v)
        for mode in MODES:
            for loc in ('CC','NN'):
                row[mode+'/'+loc]=service(v,loc=='NN',mode,H)
        rows.append(row)
    summary={}
    for mode in MODES:
        s={}
        for H in HISTORIES:
            group=[x for x in rows if x['H']==H]
            for r in (1,4):
                allowed=[x for x in group if x['v'][5]==r]
                d={}
                for loc in ('CC','NN'):
                    k=mode+'/'+loc; key='cycles' if loc=='CC' else 'penalized'
                    eligible=[x for x in allowed if x[k] is not None]
                    best=max(eligible,key=lambda x:rate(x[k],key))
                    d[loc]=dict(best=rate(best[k],key),v=best['v'],legal=len(eligible),
                       median_gain=median(100*(1-x[k][key]/x[k]['baseline' if loc=='CC' else 'baseline_penalized']) for x in eligible))
                    if H in TARGETS:
                        R=TARGETS[H][1]
                        winners=[x for x in eligible if rate(x[k],key)>=R]
                        d[loc]['gpu_target']=dict(target=R,count=len(winners),
                            pareto=pareto(tuple(x['v'][:5]+x['v'][6:]) for x in winners))
                wide=[x for x in allowed if x['v'][1]==x['v'][3]==512 and x[mode+'/CC'] is not None and x[mode+'/NN'] is not None]
                gains=[100*(1-x[mode+'/NN']['penalized']/x[mode+'/CC']['cycles']) for x in wide]
                d['wide_gain']=dict(cases=len(gains),min=min(gains),max=max(gains),above_5=sum(y>5 for y in gains))
                s[str(H)+'/'+str(r)]=d
        joint={}
        for loc in ('CC','NN'):
            key='cycles' if loc=='CC' else 'penalized'; k=mode+'/'+loc
            for r in (1,4):
                goods=[]
                for v in VECTORS:
                    if v[5]!=r: continue
                    targets=[x for x in rows if x['v']==v and x['H'] in TARGETS]
                    if all(x[k] is not None and rate(x[k],key)>=TARGETS[x['H']][1] for x in targets):
                        goods.append(tuple(v[:5]+v[6:]))
                joint[loc+'/'+str(r)]=dict(count=len(goods),pareto=pareto(goods))
        summary[mode]=dict(histories=s,joint=joint)
    raw=json.dumps(dict(rows=rows),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    report=dict(checks=ck,resource_vectors=len(VECTORS),extra_scratch=scratch_extra(),
                source_sha={f:sha256(Path(f).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in FILES},
                raw=dict(rows=len(rows),sha256=sha256(raw).hexdigest(),bytes=len(raw)),summary=summary)
    return raw,report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');p.add_argument('--out',type=Path,default=Path('experiments/cost'))
    args=p.parse_args()
    raw,report=build()
    paths=(args.out/'pipeline.json.gz',args.out/'pipeline-summary.json')
    if args.check:
        require(gzip.decompress(paths[0].read_bytes())==raw,'raw changed')
        require(json.loads(paths[1].read_text())==json.loads(json.dumps(report)),'summary changed')
    else:
        paths[0].write_bytes(gzip.compress(raw,mtime=0));paths[1].write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(report['raw'],report['checks'],report['extra_scratch'])
