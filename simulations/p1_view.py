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
#mix{scroll-margin:20px}#mix h2{margin:6px 0}#mix label{display:block;margin:10px 0}
#mix input{display:block;width:100%;margin:12px 0;accent-color:#7ee9cc}
#mix output{float:right;color:#7ee9cc;font-weight:600}
.mixlayout{display:grid;grid-template-columns:1fr 1.65fr;gap:24px}
#mix svg{width:100%;display:block}#mixResult{font-size:1.55rem;font-weight:650}
#mix details{overflow:auto}#mix summary{cursor:pointer;color:#7ee9cc}
@media(max-width:700px){.mixlayout{grid-template-columns:1fr;gap:4px}#mixResult{font-size:1.2rem}#mixPlot text{font-size:17px}}
</style><a href="index.html">ISA 1 / Synthetic fixture</a>
<a href="#mix" style="float:right">Pipeline trade-offs</a><h1>Qwen3-4B · P1 replay</h1>
<small>FUNCTIONALLY VERIFIED · FOUR POSITIONS / SIMULATED CYCLES · UNCALIBRATED</small>
<p>36 layers · FP32 KV · 16 rows per tile · 4 MiB SRAM budget · 32 external bytes/cycle</p>
<label>Position <select id="pos"></select></label>
<label>Buffers <select id="mode"><option value="1">Two</option><option value="0">One</option></select></label>
<label>Instruction <select id="filter"><option>All</option></select></label>
<section id="summary"></section>
<main><table><thead><tr><th>PC<th>Instruction<th>Start<th>Cycles<th>Weights B<th>KV B<th>Local B</thead><tbody id="rows"></tbody></table></main>
<p>Cycles restart at each position. The second buffer overlaps DMA and compute within a matrix. Traffic is logical payload. Probe copies, host I/O, cache lines, control wiring and silicon costs are excluded.</p>
<section id="close">
<small>P1 CLOSE &nbsp; / &nbsp; C-0128 &middot; C-0129 &nbsp; / &nbsp; <a href="../../docs/PHASE-II-CLOSE.md">Read the phase review</a> &nbsp; / &nbsp; <a href="discovery.html">Explore P1-P7</a></small>
<h2>Does a registered input pay for its area?</h2>
<p>Four matched variants &middot; Intermittent input and issue &middot; DMA 128 B/cycle &middot; Zero offsets</p>
<label>Output load <select id="loadChoice"><option value="2">2 fF</option><option value="10">10 fF</option></select></label>
<label>Compare with <select id="compareChoice"></select></label>
<div id="closeTable" style="overflow:auto;margin-top:16px"></div>
<p id="closeDelta" aria-live="polite"></p>
<p><b>Area efficiency prediction failed.</b> Registered ingress shortened the modeled D arrival relative to R8 turnover. At equal clock it delivered only <strong id="efficiency"></strong> of R4 throughput per buffered subset area.</p>
<small>Cycles are simulated. Area uses mapped library units. D is the maximum modeled arrival at a register input. These structural estimates omit arithmetic, placement, wiring, setup and skew. One service pattern cannot establish a physical clock or throughput.</small>
</section>
<section id="mix">
<small>DERIVED FROM SIMULATED TILES &nbsp; / &nbsp; C-0110 &middot; C-0111</small>
<h2>When does local control save time?</h2>
<p>Compare local stage enables with a global pipeline that stops only when its output is blocked. Adjust the tile mix and the assumed clock penalty for local control.</p>
<div class="mixlayout"><div>
<label>Intermittent tiles <output id="stallLabel"></output><input type="range" id="stallShare" value="50"></label>
<label>Q tiles &middot; 4 rows <output id="qLabel"></output><input type="range" id="qShare" value="50"></label>
<label>Local clock loss <output id="lossLabel"></output><input type="range" id="clockLoss" max="20" value="5"></label>
<button id="resetMix">Reset scenario</button>
</div><div>
<div id="mixResult" aria-live="polite"></div>
<small>Time saved by local control</small><svg id="mixPlot" role="img" aria-label="Local time saved by intermittent tile share" viewBox="0 0 510 206"></svg>
<div id="mixTie"></div></div></div>
<p id="mixMean"></p>
<details><summary>Logic cost and assumptions</summary><div id="mixLogic"></div>
<p>Only enable logic is counted. Gate depth excludes fanout and routing. The clock loss is hypothetical. Both local networks produce identical enables.</p>
<p>The remaining tiles are V with 8 rows. Each tile covers 16 output rows of one projection. Intermittent tiles have source and issue pauses. Both conditions have periodic retirement stalls. Each condition weights its tested phases equally. Times use serial mean cycles with no overlap and fixed cycle-relative pauses. These controls are independent of the instruction replay above.</p>
</details></section>
<section id="requestRun">
<small>SIMULATED REQUEST &nbsp; / &nbsp; C-0112</small>
<h2>How much survives DMA overlap?</h2>
<p>Three prompt positions and one feedback position, four row contexts throughout. Compare the same two policies at equal clock. These controls are independent of the tile calculator.</p>
<label>Projection DMA (B/cycle) <select id="requestBus"><option>32</option><option>64</option><option>128</option></select></label>
<label>Input and issue <select id="requestPattern"><option value="1">Intermittent</option><option value="0">Continuous</option></select></label>
<h3 id="requestSavings" aria-live="polite"></h3>
<div id="requestTable" style="overflow:auto"></div>
<p id="requestBytes"></p>
<small>Injected pauses repeat from each tile boundary. Non-projection service stays fixed. Activation delivery is assumed available. The clock margin assumes pauses fixed in cycles.</small>
</section>
<section id="joint">
<small>SIMULATED REQUEST &nbsp; / &nbsp; C-0113</small>
<h2>Four or eight row contexts?</h2>
<p>Use the projection DMA and input pattern above. Here the activation path has a finite width. Each register supplies the same 128 FP32 values to all active rows.</p>
<label>Activation B/cycle <select id="jointPath"><option>64</option><option>128</option><option>256</option><option>512</option></select></label>
<label>Control <select id="jointPolicy"><option value="elastic">Local</option><option value="occupied">Global</option></select></label>
<h3 id="jointLead" aria-live="polite"></h3>
<div id="jointTable" style="overflow:auto"></div>
<p id="jointCost"></p>
<small>Frontier compares both request patterns, storage and activation width at the same DMA rate. It excludes logic cost and clock differences. Activation bytes are internal copies across four positions.</small></section>
<h2>KV capacity and numerical quality</h2>
<p>Designs 137 and 167, 4 MiB SRAM. The long sequences test one synthetic attention layer. Only four positions were checked on the full Qwen model.</p>
<label>Positions <select id="length"></select></label>
<section id="cache"></section>
<h2>Where should attention execute?</h2>
<p>FP32, one synthetic layer and one step. Select positions above. Payload includes the new KV append. Full backing reads still take place behind the link.</p>
<label>Link B/cycle <select id="wire"><option>16</option><option selected>32</option><option>64</option></select></label>
<label>Backing B/cycle <select id="back"><option>32</option><option selected>128</option></select></label>
<label>Remote lanes <select id="lanes"><option>32</option><option selected>64</option><option>96</option><option>128</option></select></label>
<label>Service <select id="pipe"><option value="0">Blocking</option><option value="1">Two slots</option></select></label>
<section id="transport"></section>
<h2>Whole decode step under a lane budget</h2>
<p>36 layers, one request. Link fixed at 32 B/cycle and backing at 128 B/cycle. Central lanes also execute projections. Only the attention path changes with sequence length.</p>
<label>Positions <select id="context"></select></label>
<label>Service <select id="overlap"><option value="0">Blocking</option><option value="1">Two slots</option></select></label>
<section id="costs"></section>
<p>Area margin is the maximum relative area change for equal throughput per area at the same clock. A negative margin requires a smaller design. Extra bytes count remote working storage only. These are break-even conditions, not silicon measurements.</p>
<h2>Installed resources and active schedules</h2>
<p>Choose a legal allocation. Each row optimizes a separate invocation. The first and last finish targets use two simultaneous requests. The single request includes three prompt positions and one feedback step.</p>
<label>Design <select id="design"></select></label>
<label>Tile switch cost <select id="switch"><option value="0">0 cycles</option><option value="1">100,000 cycles</option></select></label>
<section id="allocation"></section>
<h2>Reuse across prompt positions</h2>
<p>Same three input IDs, then one feedback step. Select where the key and value history is stored.</p>
<label>KV <select id="kv"><option value="0">External</option><option value="1">Local</option></select></label>
<section id="reuse"></section>
<h2>Two independent decode requests</h2>
<p>Two private one-token histories with a simultaneous feedback step. The first result takes longer in lockstep. These service times exclude queueing.</p>
<section id="pair"></section>
<h2>When should a context wait?</h2>
<p>Independent requests ready for one decode step. Each bar starts at dispatch and ends at completion. Vertical marks show arrivals. Values are simulated cycles.</p>
<label>Arrivals <select id="pattern"></select></label>
<label>Dispatch overhead <select id="fee"><option value="0">Zero</option><option value="1">5,391,101 cycles</option></select></label>
<section id="queue"></section><div id="tracks"></div>
<h2>Does a second buffer help?</h2>
<p>Four positions combined. These controls charge an extra compute latch in every configuration. The shared port blocks DMA until the previous packed read completes.</p>
<section id="controls"></section>
<h2>Exhaustive frontier</h2>
<p>56 configurations · 12 exceed capacity. Each row represents a distinct trade-off. The optimizer minimizes cycles, allocated bytes and packed ports.</p>
<main id="frontier"></main>
<h2>Budgeted searches</h2>
<label>Method and seed <select id="trial"></select></label>
<section id="coverage"></section><main id="history"></main>
<script>
const [check,timing,events,names,ports,search,groups,pair,dispatch,composition,profiles,residency,precision,half,traffic,service,budget,mix,requestRun,joint,matched]=DATA;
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
function grid(labels,rows){
 return '<table><thead><tr>'+labels.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+fmt(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
for(const [i,row] of matched.entries()) $('compareChoice').add(new Option(row.name,i));
function closeView(){
 const load=Number($('loadChoice').value),base=matched[Number($('compareChoice').value)];
 const arrival=row=>row.times.find(t=>t.load_ff===load).d_ps;
 const delta=(x,y)=>(x>y?'+':'')+(100*(x/y-1)).toFixed(2)+'%';
 $('closeTable').innerHTML=grid(['Variant','Request cycles','Buffered subset area','D arrival (ps)','Cycles vs reference','Area vs reference','D vs reference'],
   matched.map(row=>[row.name,row.cycles,row.area.toFixed(3),arrival(row).toFixed(2),
     delta(row.cycles,base.cycles),delta(row.area,base.area),delta(arrival(row),arrival(base))]));
 $('closeDelta').textContent='Reference for all three changes at '+load+' fF: '+base.name+'. Lower values are better in each column.';
 $('efficiency').textContent=(100*matched[0].cycles*matched[0].area/(matched[3].cycles*matched[3].area)).toFixed(3)+'%';
}
$('loadChoice').onchange=$('compareChoice').onchange=closeView;
closeView();
$('controls').innerHTML=grid(['Ports','Release','One slot','Two slots','Cycles saved'],ports.filter((_,i)=>!(i%2)).map((r,i)=>{
 const b=ports[i*2+1];return [r.shared?'Shared':'Separate',r.early?'After read':'After writeback',r.total,b.total,r.total-b.total]
}));
function describe(g){return [g[0],g[1]?'Shared':'Separate',g[2]?'Early':'Late',g[3]]}
const labels=['Slots','Mode','Release','Rows','Cycles','Bytes','Ports'];
$('frontier').innerHTML=grid(labels,search.verified.map(([v,g])=>[...describe(g),...v]));
search.runs.forEach((r,i)=>$('trial').add(new Option(r.method+' / '+r.seed,i)));
function historyView(){
 const r=search.runs[+$('trial').value];
 $('coverage').textContent=r.covered+' / '+search.verified.length+' frontier points · '+r.invalid+' invalid · '+r.duplicates+' repeated · '+r.seconds.toFixed(3)+' host seconds';
 $('history').innerHTML=grid(['Step',...labels],r.history.map(([g,v],i)=>[i+1,...describe(g),...(v||['Overflow','—','—'])]));
}
function reuseView(){
 const i=2*Number($('kv').value);
 $('reuse').innerHTML=grid(['Schedule','Prompt cycles','Feedback cycles','External B (prompt)','SRAM B'],groups.slice(i,i+2).map(r=>[r.grouped?'Shared rows':'Serial',r.prompt.cycles,r.feedback.cycles,r.prompt.external,Object.values(r.allocation).reduce((a,b)=>a+b,0)]));
}
const one=pair.serial_cycles_per_request,two=pair.lockstep_cycles_per_pair;
$('pair').innerHTML=grid(['Schedule','First completion','Both complete','Model B'],[['Serial',one,2*one,pair.serial_feedback_bytes],['Lockstep',two,two,pair.lockstep_feedback_bytes]]);
const cases=dispatch.filter(r=>!r.overhead);
cases.forEach((r,i)=>$('pattern').add(new Option(r.name,i)));
$('pattern').value=cases.findIndex(r=>r.name==='staggered');
function queueView(){
 const r=dispatch[+$('pattern').value+cases.length*Number($('fee').value)];
 const entries=Object.entries(r.runs),scale=Math.max(...entries.map(([,x])=>x.last));
 $('queue').innerHTML=grid(['Policy','Sum response','Worst','Waiting','Last finish'],entries.map(([key,x])=>[key,x.response_sum,x.maximum,x.waiting,x.last]))+
 '<p>Offline FIFO minima, optimized separately: '+fmt(r.bounds.response_sum)+' summed response and '+fmt(r.bounds.last)+' last finish.</p>';
 $('tracks').innerHTML=entries.map(([key,x])=>'<p>'+key+'</p><div style="background:#1b3348;position:relative;height:28px">'+
 x.events.map(([ids,a,b])=>'<span title="Requests '+ids.join(', ')+' / '+a+' to '+b+'" style="position:absolute;text-align:center;color:#102332;background:'+(ids.length===2?'#7ee9cc':'#ffbf78')+';left:'+100*a/scale+'%;width:'+100*(b-a)/scale+'%;height:100%;border-right:1px solid #102332">'+ids.join('+')+'</span>').join('')+
 r.arrivals.map(t=>'<span title="Ready '+t+'" style="position:absolute;top:-6px;background:white;height:10px;width:2px;left:'+100*t/scale+'%"></span>').join('')+'</div>').join('');
}
for(const r of profiles[0].records){
 const g=composition.rows[r.index].genes;
 $('design').add(new Option('#'+r.index+' / '+g.contexts+' ctx / '+g.rows+' rows / '+g.slots+' slots / '+(g.resident?'local':'external')+' KV',r.index));
}
$('design').value=profiles[0].common[0];
function allocationView(){
 const i=Number($('design').value),summary=profiles[Number($('switch').value)],p=summary.records.find(x=>x.index===i),d=composition.rows[i],g=d.genes;
 const [a,b,c]=p.prompt_policy;
 const view=(name,key,how)=>[name,d[key],p[key],summary.minima[key],how];
 const pairPolicy=x=>x[2]+' rows / '+x[3]+' active';
 $('allocation').innerHTML=fmt(d.allocated)+' B reserved / '+d.ports+' packed port(s) / '+(g.early?'early':'late')+' release'+
 grid(['Target','Fixed','Programmable','Grid best','Selected schedule'],[
 view('Request','request',a+' to '+b+' rows / '+c+' active'),
 view('First','first',pairPolicy(p.first_policy)),view('Last','last',pairPolicy(p.last_policy))])+
 '<p>All three minima in separate profiles: '+summary.common.map(x=>'#'+x).join(', ')+'. Fixed-policy Pareto membership for this design: '+(d.pareto?'yes':'no')+'.</p>';
}
residency.ledger.forEach((v,i)=>$('length').add(new Option(fmt(v.length),i)));
$('length').value=6;
function cacheView(){
 const i=Number($('length').value),v=residency.ledger[i],n=v.length;
 const capacity=precision.capacity;
 const halfBytes=precision.position_bytes*(Math.max(0,n-capacity)+Number(n>capacity));
 $('cache').innerHTML=grid(['Backing','Local positions','External KV B, last step','Attention max error'],[
 ['FP32',Math.min(n,residency.capacity),v.external_last_read+v.external_last_write,residency.checks[i].max_abs.toExponential(3)],
 ['FP16',Math.min(n,capacity),halfBytes,precision.checks[i].max_abs.toExponential(3)]])+
 '<p>Modeled prefix retention. Both modes use '+fmt(residency.scratch)+' B scratch. FP16 passed all four logit checks. Strict FP32 comparisons failed for '+half.strict_failures.join(', ')+'.</p>';
}
function transportView(){
 const n=residency.ledger[+$('length').value].length;
 const t=service.find(x=>x.n===n&&x.link===+$('wire').value&&x.backing===+$('back').value&&Number(x.pipeline)===+$('pipe').value);
 const remote=t.nearby[+$('lanes').value/32-1];
 const costs={central:t.central,nearby:remote,pinned:'Unavailable'};
 $('transport').innerHTML=grid(['Route','Link B','Backing read B','Simulated cycles'],traffic.filter(x=>!x.real&&x.positions===n).map(x=>[x.route,x.link,x.backing_read,costs[x.route]]))+
 '<p>Central engine: 128 lanes. Both engines assume eight exponentials per cycle. Staging and command overhead included. Weight reads, clock conversion, energy and board costs excluded.</p>';
}
for(const n of new Set(budget.map(x=>x.n)))$('context').add(new Option(fmt(n),n));
$('context').value=4096;
function costsView(){
 const rows=budget.filter(x=>x.n===+$('context').value&&Number(x.pipeline)===+$('overlap').value);
 const base=rows[0].cycles;
 $('costs').innerHTML=grid(['Central + remote','Cycles','Cycles saved','Area margin','Extra B'],rows.map(r=>[
 r.central_lanes+' + '+r.remote_lanes,r.cycles,(100*r.saved/base).toFixed(2)+'%',(100*r.area_headroom_ratio).toFixed(2)+'%',r.storage.additional]))+
 '<p>Net link payload saved per offloaded step: '+fmt(rows[1].energy_headroom_link_bytes)+' B. Extra non-link energy must stay below this saving times energy per link byte.</p>';
}
function jointView(){
 const group=joint.rows.filter(x=>x.bus===+$('requestBus').value && x.path===+$('jointPath').value && x.policy===$('jointPolicy').value).sort((a,b)=>a.r-b.r);
 const i=+$('requestPattern').value,[a,b]=group.map(x=>x.total[i]);
 $('jointLead').textContent=a===b?'Equal request cycles':(a<b?'Four':'Eight')+' rows save '+(100*(1-Math.min(a,b)/Math.max(a,b))).toFixed(3)+'% of request cycles';
 $('jointTable').innerHTML=grid(['Rows','Prefill','Decode','Activation B','Frontier'],group.map(x=>[x.r,x.total[i]-x.decode[i],x.decode[i],x.activation_bytes,x.pareto?'Yes':'No']));
 $('jointCost').textContent='Eight rows add '+fmt(group[1].storage-group[0].storage)+' B of packed storage. External traffic stays at '+fmt(joint.external)+' B.';
}
for(const id of ['jointPath','jointPolicy'])$(id).onchange=jointView;
function requestView(){
 jointView();
 const r=requestRun.rows.find(x=>x.bus===+$('requestBus').value && Number(x.stalled)===+$('requestPattern').value);
 $('requestSavings').textContent=r.margin===0?'Equal request cycles':(100*r.margin).toFixed(3)+'% fewer request cycles with local control';
 $('requestTable').innerHTML=grid(['Phase','Global cycles','Local cycles','Saved'],['prefill','decode','total'].map(k=>[k,...r[k],r[k][0]-r[k][1]]));
 $('requestBytes').textContent=fmt(requestRun.external.reduce((a,b)=>a+b))+' external bytes in either case. Break-even local clock loss '+(100*r.margin).toFixed(3)+'%.';
}
for(const id of ['requestBus','requestPattern'])$(id).onchange=requestView;
requestView();
function mixView(){
 const q=+$('qShare').value,s=+$('stallShare').value,loss=+$('clockLoss').value;
 for(const [id,v] of [['q',q],['stall',s],['loss',loss]])$(id+'Label').textContent=v+'%';
 const [a,b,c,d]=mix.totals;
 function mean(p,i){return (q*((100-p)*a[i]+p*b[i])+(100-q)*((100-p)*c[i]+p*d[i]))/6930000}
 function saving(p){return 100*(1-mean(p,1)/mean(p,0)*100/(100-loss))}
 const delta=saving(s),color=delta>=0?'#7ee9cc':'#ffb784';
 $('mixResult').textContent=Math.abs(delta)<1e-8?'Equal modeled time':'Local takes '+Math.abs(delta).toFixed(2)+'% '+(delta>0?'less':'more')+' time';
 $('mixResult').style.color=color;
 const margin=p=>mean(p,0)*(100-loss)-mean(p,1)*100;
 const cross=-100*margin(0)/(margin(100)-margin(0));
 $('mixTie').textContent=cross>=100?'Local never leads in this range.':'Local leads above '+cross.toFixed(2)+'% intermittent tiles.';
 $('mixMean').textContent='Mean cycles per tile  /  Global '+mean(s,0).toFixed(2)+'  ·  Local '+mean(s,1).toFixed(2)+'  ·  Break-even clock loss '+(100*(1-mean(s,1)/mean(s,0))).toFixed(2)+'%';
 const x=p=>60+4.25*p,y=v=>74-3.6*v;
 const points=Array.from({length:101},(_,p)=>x(p)+','+y(saving(p))).join(' ');
 $('mixPlot').innerHTML='<g fill="#c6d9e8" font-size="13">'+[15,0,-10,-25].map(v=>'<text x="50" y="'+(y(v)+4)+'" text-anchor="end">'+v+'%</text><path d="M60 '+y(v)+'h425" stroke="'+(v?'#325069':'#aac1cc')+'"/>').join('')+
 '<text x="60" y="193">0%</text><text x="273" y="193" text-anchor="middle">Intermittent tiles</text><text x="485" y="193" text-anchor="end">100%</text></g>'+
 '<polyline fill="none" stroke="#7ee9cc" stroke-width="3" points="'+points+'"/><path stroke="#aac1cc" stroke-dasharray="4 4" d="M'+x(s)+' 14V170"/><circle cx="'+x(s)+'" cy="'+y(delta)+'" r="6" fill="'+color+'" stroke="#132a3c" stroke-width="2"/>';
}
$('mixLogic').innerHTML=grid(['Enable network','Generic cells','Gate levels'],mix.networks.map((n,i)=>[['Global','Local ripple','Local balanced'][i],n.cells,n.depth]));
for(const id of ['qShare','stallShare','clockLoss'])$(id).oninput=mixView;
$('resetMix').onclick=()=>{$('qShare').value=$('stallShare').value=50;$('clockLoss').value=5;mixView()};
mixView();
document.onchange=()=>{costsView();transportView();cacheView();draw();historyView();reuseView();queueView();allocationView()};document.onchange()
</script>"""


def matched_variants(root):
    cone = json.loads((root / "cone.json").read_text())
    ingress = json.loads((root / "ingress.json").read_text())
    if any(ingress[key][:3] != cone[key] for key in ("designs", "cycles")):
        raise ValueError("unmatched P1 controls")
    if ingress["designs"] != ["R4", "R8", "R8 without turnover", "R8 ingress"]:
        raise ValueError("unexpected P1 variant order")
    rows = []
    for name, cycles, row in zip(
        ingress["designs"], ingress["cycles"], [*cone["rows"], ingress["row"]], strict=True
    ):
        if sorted(t["load_ff"] for t in row["times"]) != [2, 10]:
            raise ValueError("missing P1 output load")
        rows.append(dict(name="R8 turnover" if name == "R8" else name,
                         cycles=cycles, area=row["area"], times=row["times"]))
    return rows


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
    data = json.dumps(
        [
            check,
            timing,
            events,
            names,
            json.loads((folder / "ports.json").read_text()),
            json.loads((folder / "search.json").read_text()),
            json.loads((folder.parent / "reuse/timing.json").read_text()),
            json.loads((folder.parent / "contexts/summary.json").read_text()),
            json.loads((folder.parent / "contexts/dispatch.json").read_text()),
            json.loads((folder.parent / "composition.json").read_text()),
            json.loads((folder.parent / "profiles.json").read_text()),
            json.loads((folder.parent / "residency.json").read_text()),
            json.loads((folder.parent / "precision.json").read_text()),
            json.loads((folder.parent / "half/check.json").read_text()),
            json.loads((folder.parent / "memory-side.json").read_text()),
            json.loads((folder.parent / "service.json").read_text()),
            json.loads((folder.parent / "step-budget.json").read_text()),
            json.loads((folder.parent / "mix.json").read_text()),
            json.loads((folder.parent / "request-enable.json").read_text()),
            json.loads((folder.parent / "joint.json").read_text()),
            matched_variants(folder.parent),
        ],
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    return PAGE.replace("=DATA;", "=" + data + ";")


if __name__ == "__main__":
    Path("dashboard/processor/p1.html").write_text(
        render(Path("experiments/phase2/p1")), encoding="utf8"
    )
