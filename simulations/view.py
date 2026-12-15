"""Self-contained Level F/T inspector. No data loaded from the network."""

import json


def render(report, *, linked=False):
    """Embed the exact run, including failed proposals, as inert JSON."""
    data = json.dumps(report, allow_nan=False, ensure_ascii=True)
    page = PAGE if linked else PAGE.replace(P1_LINK, "")
    return page.replace("@REPORT@", data.replace("<", r"\u003c"))


P1_LINK = '<a style="color:#7ee9cc" href="p1.html">Open Qwen3-4B P1 replay</a>'
PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SYNAPSE · Trace explorer</title>
<style>
*{box-sizing:border-box}
body{background:#0b141e;color:#edf4fc;max-width:1160px;margin:auto;padding:3vw;
font:15px/1.5 system-ui,sans-serif}
h1{font-size:clamp(28px,5vw,48px);letter-spacing:-.05em;margin:4px 0}
small,summary{color:#7ee9cc;letter-spacing:.08em}
section{background:#122130;border:1px solid #2a4053;border-radius:12px;padding:18px;margin:16px 0}
h2{font-size:18px;margin:0 0 12px}
p,label{color:#aec2d5}
.split{display:grid;grid-template-columns:3fr 2fr;gap:20px}
.split>*{min-width:0}
.flex{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.tile{flex:auto;border-left:2px solid #79e1c3;padding-left:14px;color:#b4cadf}
strong{display:block;color:white;font:600 24px monospace}
button,select{border:1px solid #3b5369;border-radius:6px;color:inherit;
background:#182c3f;font:13px monospace;cursor:pointer;padding:7px}
button:hover,button[aria-pressed=true]{border-color:#83edd3;background:#1a4149}
button.trace{display:grid;width:100%;margin:2px 0;align-items:center;
grid-template-columns:116px auto 55px;text-align:left}
.rail{height:9px;background:#0b141e;border-radius:4px}
.bar{background:#7ee9cc;height:100%;min-width:2px;border-radius:4px}
.dma{background:#ffbf78}
.scroll{max-height:405px;overflow:auto}
summary{cursor:pointer;padding:8px 0}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.6 monospace;color:#c5d7ed}
table{width:100%;text-align:left;font:13px monospace}
td,th{padding:7px;border-bottom:1px solid #284158}
th{position:sticky;top:0;background:#182c3f}
@media(max-width:740px){.split{display:block}.split>*{margin-bottom:20px}}
</style>
<small>SYNAPSE &nbsp; / &nbsp; PHASE II &nbsp; / &nbsp; SYNTHETIC FIXTURE</small>
<h1>Trace explorer</h1><a style="color:#7ee9cc" href="p1.html">Open Qwen3-4B P1 replay</a>
<p>Functional output · Simulated cycles · Uncalibrated hardware assumptions</p>
<section class="flex" id="stats"></section>
<section>
<h2>Processor fabric</h2>
<div class="flex" id="fabric"></div>
<p id="component"></p>
<details><summary>Configuration and counters</summary><pre id="config"></pre></details>
</section>
<section class="split">
<div>
<h2>Instruction timeline</h2>
<p>PC · Operation · <span style="color:#ffbf78">DMA</span> /
<span style="color:#7ee9cc">compute</span> · Duration in cycles</p>
<div class="scroll" id="trace"></div>
</div>
<div>
<h2 id="op"></h2>
<pre id="access"></pre>
<label>Register after instruction <select id="reg"></select></label>
<pre class="scroll" id="values"></pre>
</div>
</section>
<section>
<h2>Architecture search</h2>
<label><input id="front" type="checkbox"> Global Pareto frontier only · minimize cycles and total lanes</label>
<div class="scroll" id="search"></div>
<details><summary>Historical A1 dimensions · speculative family sensitivity</summary>
<p>Fastest first. Rankings ignore feasibility. D uses the frozen family in the nominal scenario.</p>
<div class="scroll" id="sensitivity"></div></details>
</section>
<section>
<h2>Evidence boundaries</h2>
<p>CPU and GPU comparison unavailable for this fixture. All four historical phase models
missed the p90 target (C-0077). Next steps include real layer validation, resource calibration
and physical feasibility checks before candidate selection.</p>
<details><summary>Speculative physical scenarios</summary><pre id="physical"></pre></details>
<details><summary>Full discovery record</summary><pre class="scroll" id="raw"></pre></details>
</section>
<script type="application/json" id="run">@REPORT@</script>
<script>
const $ = id => document.getElementById(id);
function add(parent,tag,text=''){
  const el=document.createElement(tag);
  el.textContent=text;
  parent.append(el);
  return el;
}
const report=JSON.parse($('run').textContent);
const {timing:t,rows,discovery:d}=report;
const {events,...counters}=t,c=t.config;
const fmt=x=>JSON.stringify(x,null,2);
for(const [title,value] of Object.entries({
  'Simulated cycles':t.cycles,'External bytes':t.external_bytes,'SRAM bytes moved':t.sram_bytes,
  'Queue stall cycles':t.queue_stalls,
  'Reference error':typeof report.error==='number'?report.error.toExponential(3):fmt(report.error)
})){
  const tile=add($('stats'),'div',title);
  tile.className='tile';
  add(tile,'strong',value);
}
$('config').textContent=fmt(counters);
$('physical').textContent=fmt(report.physical);
$('raw').textContent=fmt(d);
const blocks=[
  ['External memory',t.payload_bytes+' payload bytes in '+c.burst+' B bursts at '+c.bandwidth+' B/cycle.'],
  [c.dma+' DMA',c.latency+' cycles of latency per transfer. External transfers share one bus.'],
  [c.banks+' SRAM banks',t.allocated_bytes+' / '+c.capacity+' B allocated. Bank waits total '+t.bank_wait+' cycles across accesses.'],
  [c.units+' compute × '+c.lanes+' lanes',t.work+' scalar operations. Peak dispatch queue occupancy '+t.peak_queue+' / '+c.queue+'.']
];
blocks.forEach(([label,info],i)=>{
  if(i) add($('fabric'),'span','↔');
  const btn=add($('fabric'),'button',label);
  btn.onclick=()=>{
    for(const b of $('fabric').querySelectorAll('button')) b.setAttribute('aria-pressed',b===btn);
    $('component').textContent=info;
  };
  if(!i) btn.click();
});
function selectEvent(i){
  const e=events[i],r=rows[i];
  Array.from($('trace').children).forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
  $('op').textContent=e.pc+' / '+e.op;
  $('access').textContent=[
    e.engine+' '+e.unit+'   issue '+e.issue+'   ready '+e.dependency,
    'cycles ['+e.start+', '+e.end+')   external '+e.external_bytes+' B',
    ...e.accesses.map(([kind,reg,bank,a,b,n])=>kind+' R'+reg+'  bank '+bank+'  ['+a+', '+b+')  '+n+' B')
  ].join('\n');
  const regs=new Map();
  for(const row of rows.slice(0,i+1)) if(row.dst>=0) regs.set(row.dst,row.values);
  const menu=$('reg');
  menu.replaceChildren();
  for(const key of regs.keys()) add(menu,'option','R'+key).value=key;
  if(regs.size) menu.value=r.dst>=0?r.dst:(r.src[0]??menu.value);
  menu.onchange=()=>$('values').textContent=JSON.stringify(regs.get(Number(menu.value))??[]).replaceAll(',',', ');
  menu.onchange();
}
events.forEach((e,i)=>{
  const b=add($('trace'),'button');
  b.className='trace';
  b.onclick=()=>selectEvent(i);
  add(b,'span',e.pc+' '+e.op);
  const rail=add(b,'div');
  rail.className='rail';
  const bar=add(rail,'div');
  bar.className='bar '+e.engine;
  bar.style.marginLeft=100*e.start/t.cycles+'%';
  bar.style.width=100*(e.end-e.start)/t.cycles+'%';
  add(b,'span',e.end-e.start).style.textAlign='right';
});
if(events.length) selectEvent(0);
function table(id,headers,data){
  $(id).replaceChildren();
  const grid=add($(id),'table');
  [headers,...data].forEach((line,i)=>{
    const row=add(grid,'tr');
    for(const cell of line) add(row,i?'td':'th',cell);
  });
}
$('front').onchange=()=>table('search',['Method','Seed','Trial','Lanes','Cycles','Pareto','Configuration'],
  d.points.filter(p=>!$('front').checked||p.pareto).map(p=>[
    p.method,p.seed,p.generation+1,p.lanes,p.invalid||p.cycles,p.pareto?'Yes':'—',JSON.stringify(p.config)
  ]));
$('front').onchange();
table('sensitivity',['Scenario','Phase','Rank order','Pair reversals'],
  d.sensitivity.map(s=>[s.scenario,s.phase,s.ranking,s.flips.length]));
</script></html>"""
