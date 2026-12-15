"""Build the offline timing inspector from the frozen P1 engineering run."""

import gzip
import json
from pathlib import Path

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>SYNAPSE / P1</title><style>
body{background:#0d1926;color:#edf6ff;font:16px/1.5 system-ui;max-width:1100px;margin:auto;padding:4vw}
a,small{color:#7ee9cc}button,select{background:#20384e;color:white;border:1px solid #48718c;border-radius:6px;padding:8px}
h1{font-size:clamp(28px,5vw,56px);margin:12px 0}main{overflow:auto;max-height:54vh}
table{width:100%;font:14px monospace;border-collapse:collapse;text-align:right}
td,th{padding:9px;border-bottom:1px solid #254159}th{position:sticky;top:0;background:#20384e}
tr:hover{background:#253e4a}section{margin:18px 0;background:#132a3c;padding:18px;border-radius:12px}
.bar{background:#7ee9cc;height:8px;margin:6px 0 16px}label{margin-right:12px}
</style><a href="index.html">ISA 1 / Synthetic fixture</a>
<h1>Qwen3-4B · P1 replay</h1>
<small>FUNCTIONALLY VERIFIED · FOUR POSITIONS / SIMULATED CYCLES · UNCALIBRATED</small>
<p>36 layers · FP32 KV · 16 rows per tile · 4 MiB SRAM budget · 32 external bytes/cycle</p>
<label>Position <select id="pos"></select></label>
<label>Buffers <select id="mode"><option value="1">Two</option><option value="0">One</option></select></label>
<label>Instruction <select id="filter"><option>All</option></select></label>
<section id="summary"></section>
<main><table><thead><tr><th>PC<th>Instruction<th>Start<th>Cycles<th>Weights B<th>KV B<th>Local B</thead><tbody id="rows"></tbody></table></main>
<p>Cycles restart at each position. The second buffer overlaps DMA and compute within a matrix. Traffic is logical payload. Probe copies, host I/O, cache lines, control wiring and silicon costs are excluded.</p>
<script>
const [check,timing,events,names]=DATA;
const $=id=>document.getElementById(id),fmt=n=>n.toLocaleString('en-US');
check.tokens.forEach((id,i)=>$('pos').add(new Option(i+' / ID '+id,i)));
names.forEach(n=>$('filter').add(new Option(n)));
function draw(){
 const i=+$('pos').value,m=+$('mode').value,f=$('filter').value;
 const runs=[timing.single,timing.double],run=runs[m],t=run.tokens[i];
 $('summary').innerHTML=runs.map((r,j)=>(j+1)+' buffer(s) · '+fmt(r.tokens[i].cycles)+' cycles<div class="bar" style="width:'+100*r.tokens[i].cycles/runs[0].tokens[i].cycles+'%"></div>').join('')+
 'Allocated '+fmt(run.allocated)+' B · Weights '+fmt(t.weights)+' B · KV read/write '+fmt(t.kv_read)+' / '+fmt(t.kv_write)+' B<br>Next ID '+check.argmax[i]+' · Logit RMSE '+check.endpoints[i].rmse.toExponential(3);
 $('rows').innerHTML=events[m][i].filter(r=>f==='All'||names[r[1]]===f).map(([pc,op,a,b,w,k,l])=>'<tr>'+[pc,names[op],a,b-a,w,k,l].map(x=>'<td>'+fmt(x)+'</td>').join('')+'</tr>').join('');
}
document.onchange=draw;draw()
</script>"""


def render(folder):
    check = json.loads((folder / "check.json").read_text())
    timing = json.loads((folder / "timing.json").read_text())
    rows = json.loads(gzip.decompress((folder / "events.json.gz").read_bytes()))
    names = sorted({r[2] for r in rows})
    size = check["instructions_per_token"] * len(check["tokens"])
    if len(rows) != size * 2:
        raise ValueError("incomplete replay")
    events = [[[] for _ in check["tokens"]] for _ in range(2)]
    for i, (pos, pc, op, *rest) in enumerate(rows):
        events[i // size][pos].append([pc, names.index(op), *rest])
    data = json.dumps([check, timing, events, names], separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return PAGE.replace("=DATA;", "=" + data + ";")


if __name__ == "__main__":
    Path("dashboard/processor/p1.html").write_text(
        render(Path("experiments/phase2/p1")), encoding="utf8"
    )
