"""Q-0048 single-session service and cost accounting, no hardware timing.

The P1 execution geometry is frozen. All new long workloads are shape-only.
This module is an intentionally bounded analytical model, not an ISA execution.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from simulations.rejoin_kv_check import explicit
from simulations.sharing_admission import dispatch
from simulations.sharing_interrupt import layers, scan
from simulations.sharing_service import account, private_ops, storage, workload
from simulations.sharing_tiles import Machine as P1
from simulations.sharing_tiles import ceil

STREAM = Path("experiments/phase2/p1/stream.txt")
STREAM_SHA = "df3285e6ca951aa6d866ae21bc2e99da2c41d83ac00e75f8d2e591b4c569912c"
MODEL = 2497280256
CAPACITY = 4 * 2**20
BACKING_CAPACITY = 8 * 2**30
ATTN_SCRATCH = 131584
KV_BYTES = 8192
LAYERS = 36
ROWS = (8, 16, 32, 64)
TILES = (1, 2, 4, 8, 16, 32)
MODES = ("packed", "decoded")
PLACEMENTS = ("CC", "CN", "NC", "NN", "CS", "NS")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def backing(history, steps):
    require(type(history) is int and history >= 0 and type(steps) is int and steps > 0,
            "history or steps")
    return MODEL + LAYERS * (history + steps) * KV_BYTES


@lru_cache(None)
def geometry():
    raw = STREAM.read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == STREAM_SHA, "trace hash")
    body_shapes = Counter()
    head_shapes = Counter()
    body_private, head_private = [], []
    for _, _, private, shapes in layers()[:-1]:
        body_shapes.update(shapes)
        body_private.extend(private[0])
    _, _, private, shapes = layers()[-1]
    head_shapes.update(shapes)
    head_private.extend(private[0])
    require(len(layers()) == LAYERS + 1 and sum(body_shapes.values()) == 252
            and sum(head_shapes.values()) == 1, "matrix geometry")
    require(sum(body_shapes.values()) + len(body_private) == 693
            and sum(head_shapes.values()) + len(head_private) == 4, "instruction geometry")
    require(sum(op == "ATTENTION" for op, *_ in body_private) == LAYERS
            and sum(op == "KV_WRITE" for op, *_ in body_private) == LAYERS, "attention/append geometry")
    require(body_shapes + head_shapes == workload()[0], "matrix trace")
    records = [list(map(int, x.split())) for x in raw.splitlines()[:697]]
    slots = {}
    body_slots = {}
    for p, _, pc, _, d, _, _, _, _, n, _ in records:
        require(p == 0, "position zero trace")
        if n:
            slots[d] = max(slots.get(d, 0), 4*n)
            if pc < 693:
                body_slots[d] = max(body_slots.get(d, 0), 4*n)
    require(sum(slots.values()) == workload()[2] == 751104, "register trace")
    require(sum(body_slots.values()) == 159744, "body register trace")
    return dict(body=body_shapes, head=head_shapes, body_private=tuple(body_private),
                head_private=tuple(head_private), body_slots=sum(body_slots.values()),
                full_slots=sum(slots.values()))


@dataclass(frozen=True)
class Design:
    link: int
    recurrence: int
    placement: str = "CC"
    rows: int = 8
    tile: int = 1
    mode: str = "packed"
    workers: int = 32
    switch: int = 0
    buffers: int = 2

    def __post_init__(self):
        require(type(self.link) is int and 8 <= self.link <= 64
                and self.recurrence in (1, 4), "link or recurrence")
        require(self.placement in PLACEMENTS and self.rows in ROWS
                and self.tile in TILES and self.mode in MODES, "design")
        require(self.workers in (16, 32) and self.buffers in (1,2), "workers or buffers")
        if self.shared:
            require(self.switch in (64, 512), "shared transition")
        else:
            require(self.workers == 32 and self.switch == 0, "dedicated provision")

    @property
    def matrix_near(self):
        return self.placement[0] == "N"

    @property
    def kv_near(self):
        return self.placement[1] == "N" or self.placement == "NS"

    @property
    def shared(self):
        return self.placement[1] == "S"

    @property
    def h(self):
        return P1(self.mode, self.link, rows=self.rows, lanes=128, local=128, store=128)


def matrix_latches(design, shapes, batch):
    maxwidth = max(width for n, width, stride in shapes)
    maxstride = max(stride for n, width, stride in shapes)
    maxout = max(n for n, width, stride in shapes)
    return (batch*4*maxwidth + 3*design.rows*maxstride + 4*design.rows*maxwidth
            + (batch*4*maxout if design.matrix_near else 0))


@lru_cache(None)
def footprint(design, all_logits):
    g = geometry()
    c = storage(design.h)["components"]
    # Fixed control/staging inherited from the four-stream implementation.
    fixed = sum(c[k] for k in ("gain", "kv", "scores", "program", "table", "descriptors"))
    hb = design.tile if all_logits else 1
    body = g["body_slots"]*design.tile + matrix_latches(design, g["body"], design.tile)
    head = g["full_slots"]*hb + matrix_latches(design, g["head"], hb)
    # Reserve both attention banks even in the forced single-buffer diagnostic.
    total = max(body, head) + fixed + ATTN_SCRATCH
    return dict(body=body, head=head, other=fixed, attention=ATTN_SCRATCH, total=total,
                legal=total <= CAPACITY)


def matrix_tile(design, width, stride, batch, rows):
    require(rows > 0 and batch > 0 and width > 0 and width % 256 == 0, "tile shape")
    require(stride in (144*(width//256), 210*(width//256)), "packed stride")
    packed, elements = rows*stride, rows*width
    direct = batch == 1 or design.mode == "packed"
    decodes = batch if direct else 1
    dma = 12 + ceil(packed, 64 if design.matrix_near else design.link)
    load = decodes * ceil(packed, 128)
    decode = decodes * ceil(elements, 128)
    stage = 0 if direct else (1 + batch)*ceil(4*elements, 128)
    mac = batch*ceil(elements, 128)
    commit = batch*ceil(4*rows, 128)
    return dict(dma=dma, service=load+decode+stage+mac+commit,
                packed=packed, packed_reads=packed*decodes,
                coefficients=elements*decodes, macs=elements*batch,
                decoded_bytes=0 if direct else (batch+1)*elements*4)


def tile_elapsed(d, c, dt, ct, full, tail, buffers):
    """Fixed full tiles plus at most one smaller tail. Includes filling and drain."""
    require(full >= 0 and tail >= 0 and bool(full or tail), "empty tile range")
    if not full:
        return dt + ct
    if buffers == 1:
        return full*(d+c) + (dt+ct if tail else 0)
    require(buffers == 2, "buffer count")
    period = max(d,c)
    elapsed = d+c+(full-1)*period
    if tail:
        elapsed = max(elapsed, d+(full-1)*period+dt)+ct
    return elapsed


def replay_matrix(design, shape, batch):
    """Independent, explicit bank release recurrence for event checks."""
    n,w,s = shape
    dma_end=alu_end=0
    free=[0,0]
    for i, start in enumerate(range(0,n,design.rows)):
        t = matrix_tile(design,w,s,batch,min(design.rows,n-start))
        k=i%2
        dma_end = max(dma_end,free[k])+t["dma"]
        alu_end = max(dma_end,alu_end)+t["service"]
        free[k] = alu_end
    return alu_end


@lru_cache(maxsize=32768, typed=True)
def matrix(design, shape, batch):
    n,w,s = shape
    require(n>0 and batch>0 and batch<=design.tile,"matrix group")
    full,tail=divmod(n,design.rows)
    t = matrix_tile(design,w,s,batch,design.rows)
    last = matrix_tile(design,w,s,batch,tail) if tail else Counter()
    elapsed = tile_elapsed(t["dma"],t["service"],last["dma"],last["service"],full,tail,2)
    result = Counter({k: full*t[k]+last[k] for k in ("packed","packed_reads","coefficients","macs","decoded_bytes")})
    require(result["packed"]==n*s and result["macs"]==n*w*batch,"matrix conservation")
    elapsed += batch*(1+ceil(4*w,128))
    endpoint = 4*batch*(w+n) if design.matrix_near else 0
    if endpoint:
        elapsed += 24+ceil(4*batch*w,design.link)+ceil(4*batch*n,design.link)
    result.update(matrix_cycles=elapsed,model=result["packed"],
                  link=endpoint if design.matrix_near else result["packed"],
                  matrix_endpoint=endpoint,
                  local=4*batch*(w+n)+result["packed"]+result["packed_reads"],
                  ops=batch,matrices=batch,weight_sweeps=1)
    return result


@lru_cache(maxsize=32768)
def mat_group(design, part, batch):
    shapes=geometry()[part]
    out=Counter()
    for shape,reps in shapes.items():
        out.update({k:v*reps for k,v in matrix(design,shape,batch).items()})
    return out


@lru_cache(maxsize=65536, typed=True)
def attention(n, bus, near, workers, recurrence, buffers):
    require(type(n) is int and 1 <= n <= 40960
            and type(bus) is int and 8 <= bus <= 64
            and type(near) is bool and workers in (16,32)
            and recurrence in (1,4) and buffers in (1,2), "attention provision")
    waves=ceil(32,workers)
    u=64+waves*(128*recurrence+2+32+3*128)
    width=64 if near else bus
    full,tail=divmod(n,4)
    d,c=12+ceil(32768,width),4*u
    dt,ct=(12+ceil(8192*tail,width),tail*u) if tail else (0,0)
    elapsed=tile_elapsed(d,c,dt,ct,full,tail,buffers)
    transfer=2*(12+ceil(16384,bus)) if near else 0
    return dict(cycles=1+transfer+256+elapsed+waves*1024,
                read_bytes=8192*n,link_bytes=32768 if near else 8192*n,
                chunks=ceil(n,4),dma_busy=full*d+dt,compute_busy=n*u)


@lru_cache(maxsize=8192)
def scalar(design, part, p):
    """Private P1 work other than attention, with original append once per layer."""
    if p == 0:
        instructions=geometry()[part+"_private"]
    else:
        instructions=tuple(x for _,_,private,_ in (layers()[:-1] if part=="body" else layers()[-1:]) for x in private[p])
    count=private_ops(design.h,p,[x for x in instructions if x[0]!="ATTENTION"])
    # These are model, KV append, scalar work and instruction issue counters.
    return Counter(scalar_cycles=count["private"],model=count["model"],
                   link=count["model"]+count["kv_write"],kv_write=count["kv_write"],
                   local=count["local"],ops=count["ops"])


def attn_sum(design, history, steps):
    out=Counter()
    for n in range(history+1,history+steps+1):
        a=attention(n,design.link,design.kv_near,design.workers,design.recurrence,design.buffers)
        out.update(attention_cycles=LAYERS*a["cycles"],
                   attention_calls=LAYERS,kv_read=LAYERS*a["read_bytes"],
                   link=LAYERS*a["link_bytes"],
                   kv_endpoint=LAYERS*32768 if design.kv_near else 0,
                   local=LAYERS*(2*a["read_bytes"]+32768),
                   macs=LAYERS*8192*n,ops=LAYERS,
                   attention_dma=LAYERS*a["dma_busy"],
                   attention_compute=LAYERS*a["compute_busy"],
                   transition_cycles=2*design.switch*LAYERS)
    return out


def _repeat(out, row, count):
    if count:
        out.update({k:v*count for k,v in row.items()})


def finalize(out, design, history, steps, heads, groups):
    require(out["ops"]==693*steps+4*heads, "instruction coverage")
    require(out["matrices"]==252*steps+heads, "matrix coverage")
    require(out["kv_read"]==LAYERS*KV_BYTES*steps*(2*history+steps+1)//2, "causal read count")
    require(out["kv_write"]==LAYERS*KV_BYTES*steps, "append coverage")
    require(out["attention_calls"]==LAYERS*steps, "attention coverage")
    out["control_cycles"]=dispatch(1)*groups+scan(design.h)*heads
    out["cycles"]=sum(out[k] for k in ("matrix_cycles","scalar_cycles","attention_cycles","transition_cycles","control_cycles"))
    out["backing"]=out["model"]+out["kv_read"]+out["kv_write"]
    return dict(out)


@lru_cache(maxsize=16384)
def decode(design, history):
    require(design.tile==1,"autoregressive decode cannot group future tokens")
    require(footprint(design,True)["legal"],"scratch capacity")
    require(backing(history,3)<=BACKING_CAPACITY,"backing capacity")
    out=Counter()
    for p in range(3):
        out.update(mat_group(design,"body",1))
        out.update(mat_group(design,"head",1))
        out.update(scalar(design,"body",p))
        out.update(scalar(design,"head",p))
    out.update(attn_sum(design,history,3))
    return finalize(out,design,history,3,3,3)


@lru_cache(maxsize=16384)
def prefill(design, positions, all_logits=False):
    require(type(positions) is int and positions>=1 and type(all_logits) is bool,"prefill positions")
    require(backing(0,positions)<=BACKING_CAPACITY,"backing capacity")
    require(footprint(design,all_logits)["legal"],"scratch capacity")
    full,tail=divmod(positions,design.tile)
    out=Counter()
    _repeat(out,mat_group(design,"body",design.tile),full)
    if tail:
        out.update(mat_group(design,"body",tail))
    heads=positions if all_logits else 1
    if all_logits:
        _repeat(out,mat_group(design,"head",design.tile),full)
        if tail:
            out.update(mat_group(design,"head",tail))
    else:
        out.update(mat_group(design,"head",1))
    _repeat(out,scalar(design,"body",0),positions)
    _repeat(out,scalar(design,"head",0),heads)
    out.update(attn_sum(design,0,positions))
    return finalize(out,design,0,positions,heads,full+int(tail>0))


def validate_known():
    """Microcases and previously observed P1 controls, no new final workload."""
    from simulations.rejoin_core import machine
    from simulations.rejoin_kv import Attention
    g=geometry()
    counts=Counter()
    for bus in (8,12,32,64):
        for near in (False,True):
            for r in (1,4):
                for w in (16,32):
                    for bufs in (1,2):
                        for n in (1,2,3,4,5,7,8,9,13,31,255):
                            args=(n,bus,near,w,r,bufs)
                            require(attention(*args)==explicit(*args),"attention event mismatch")
                            counts["attention"]+=1
        for mode in MODES:
            for near in (False,True):
                for rows in ROWS:
                    d=Design(bus,1,"NC" if near else "CC",rows,4,mode)
                    for b in (1,3,4):
                        for shape in ((7,256,144),(39,256,210),(67,256,144),*g["body"],*g["head"]):
                            n,w,s=shape
                            m=matrix(d,shape,b)
                            time=m["matrix_cycles"]-b*(1+ceil(4*w,128))
                            if near:
                                time-=24+ceil(4*b*w,bus)+ceil(4*b*n,bus)
                            require(time==replay_matrix(d,shape,b),"matrix event mismatch")
                            counts["matrix"]+=1
    for bus in (8,32,64):
        for r in (1,4):
            for place in ("CC","CN"):
                h=machine(bus,0)
                d=Design(bus,r,place)
                for history in (128,1024,4096):
                    engine=Attention(history,d.kv_near,32,r,2)
                    expected=sum(engine.fragment(h,(p,),0,10)[2]["cycles"]+dispatch(1)+scan(h) for p in range(3))
                    out=decode(d,history)
                    require(out["cycles"]==expected,"v0.7 cycle drift")
                    require(out["model"]==sum(account(h,(p,))["model"] for p in range(3)),"model stream")
                    counts["prior_decode"]+=1
        d=Design(bus,1)
        require(mat_group(d,"body",1)["matrix_cycles"]+mat_group(d,"head",1)["matrix_cycles"]
                ==account(machine(bus,0),(0,))["matrix"],"P1 matrix drift")
        counts["prior_matrix"]+=1
    return dict(counts)
