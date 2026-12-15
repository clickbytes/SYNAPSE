"""Rebuild the offline SYNAPSE report from the reviewed mission exports."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments" / "mission"


def build():
    data = {}
    hashes = {}
    for name in ("summary", "search/population", "search/best", "search/optimization"):
        path = SOURCE / (name + ".json")
        if not path.exists():
            continue
        raw = path.read_bytes()
        data[path.stem] = json.loads(raw.decode("utf-8-sig"))
        hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
    if "summary" not in data:
        raise FileNotFoundError(SOURCE / "summary.json")
    import sys
    sys.path.insert(0,str(ROOT))
    from simulations.search import describe, predict
    options = []
    for channels in (2,4,6,8):
        for units in (4,8,12,16):
            for local in (256,512,1024,2048):
                g=describe(dict(data["best"],channels=channels,units=units,local_kib=local))
                rates={}
                if not g["invalid"]:
                    for row in data["summary"]["designs"]:
                        n=row["context"]
                        pp,tg=predict(g,n)
                        rates[n]=[1000*n/pp,32000/tg]
                options.append([channels*64,units,local,g["invalid"],g["area"],g["power"],rates])
    data["options"]=options
    data["hashes"] = hashes
    content = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    page = ROOT / "dashboard" / "index.html"
    page.parent.mkdir(exist_ok=True)
    page.write_text(HTML.replace("__EXPORT__", content), encoding="utf-8")


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SYNAPSE · Inference lab</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f2;color:#132e35;font:15px/1.5 system-ui,sans-serif}
header{background:#102e36;color:white;padding:28px 0 42px}main,header>div,nav>div{max-width:1220px;margin:auto;padding:0 4vw}
nav{background:#19414b}nav>div, .bar{display:flex;align-items:center;gap:15px;flex-wrap:wrap}
a{color:#cbf8ec;text-decoration:none;padding:12px 0;font-size:14px}a:hover{text-decoration:underline}
h1{font-size:clamp(34px,5vw,63px);letter-spacing:-.05em;line-height:1.04;margin:26px 0 12px}
header p{color:#c2d7d9;margin-bottom:0}small,.tag{font:bold 12px/1.5 monospace;letter-spacing:.07em;color:#007569;text-transform:uppercase}
header small{color:#76e5cb}h2{font-size:28px;letter-spacing:-.035em;margin:4px 0 14px}
h3{margin:0 0 12px;font-size:18px}section{margin:36px 0}article{padding:20px;background:white;border:1px solid #dfe6e2;border-radius:12px;min-width:0;overflow:auto}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(415px,100%),1fr));gap:14px;margin:14px 0}
p,summary{color:#48616b}p:last-child{margin-bottom:0}summary{cursor:pointer}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;padding:10px 8px;border-bottom:1px solid #e6eceb}
td:first-child,th:first-child{text-align:left}th{font-size:13px;color:#516970}
select{font:inherit;border:1px solid #bbcfc8;background:white;color:inherit;padding:6px;border-radius:6px}
.note{background:#fff3df;color:#874216;padding:12px 16px;border-left:4px solid #c66828}
svg{display:block;width:100%;overflow:visible;font:12px system-ui;fill:#3e5861}
figure{margin:0}.key{font-size:13px;display:inline-flex;align-items:center;margin-right:14px;gap:6px}
i{width:10px;height:10px;border-radius:50%}code{overflow-wrap:anywhere}pre{white-space:pre-wrap}
output{display:block;min-height:22px;font:13px/1.5 monospace;color:#007569}
.machine rect{fill:#e2f5ee;stroke:#81bfac}.machine text{text-anchor:middle;font-weight:600;fill:#143b3c}
@media(max-width:600px){article{padding:12px}nav>div{gap:10px}td,th{padding:8px 6px}}
</style>
<header><div><small>SYNAPSE &nbsp; / &nbsp; Research notebook &nbsp; · &nbsp; 01</small>
<h1>Where inference spends time</h1><a style="color:white" href="processor/index.html">Open ISA 1 layer inspector</a>
<p>Qwen3-4B · Q4_K_M weights · FP16 KV · One sequence · 32 teacher-forced decode steps</p>
<p>Windows 10 &nbsp; / &nbsp; Core i5-12600K · 6P + 4E · 128 GiB &nbsp; / &nbsp; GeForce RTX 3070 Ti · 8 GiB · Driver 595.71 · CUDA 13.4</p></div></header>
<nav><div><a href="#compare">Inference</a><a href="#validation">Prediction error</a><a href="#memory">Memory</a><a href="#search">Design space</a><a href="#record">Evidence</a></div></nav>
<main>
<section id="compare"><small>01 / Matched workload</small><h2>Physical references and simulated rates</h2>
<div class="bar"><label>Prompt tokens <select id="context"></select></label><b id="split"></b></div>
<p class="note">SYNAPSE-A1 is exploratory. Its resource costs, numerical equivalence and performance remain speculative. No silicon speedup has been established.</p>
<article id="results"></article>
<details><summary>Try a hypothetical A1 variant</summary>
<p>Exploration only. This calculation holds the clock, cluster count and mapping fixed. Every setting uses the same speculative queue equations and proxy cost limits. It does not change the frozen design or results.</p>
<div class="bar"><label>GB/s <select id="bw"></select></label><label>Engines per cluster <select id="engines"></select></label><label>KiB per cluster <select id="sram"></select></label></div>
<article id="variant"></article></details><div class="grid" id="rates"></div>
<p>Observed rate ranges span repetitions. Rates and per-step times are derived. A1 ranges span 0.70× to 1.15× service assumptions. Neither range gives statistical confidence. Time excludes model loading, sampling and user-facing request handling.</p>
</section>
<section id="validation"><small>02 / Model audit</small><h2>Can the model predict a new prompt?</h2>
<div class="grid"><article id="errors"></article><article id="roof"></article></div>
<p id="notes"></p></section>
<section id="memory"><small>03 / Physical measurements</small><h2>Working set and parallelism</h2>
<div class="grid" id="curves"></div>
<p>Read bandwidth counts useful bytes. The pointer chain reports elapsed time per dependent link. Scaling uses one aggregate 64 MiB scan across P cores. These rates cannot identify physical DRAM traffic. Select a chart point for its range.</p>
</section>
<section id="search"><small>04 / Speculative designs</small><h2>Explore the candidate population</h2>
<p>Lower scores indicate shorter worst-case phase time relative to the anchor. Only a subset receives queue simulation. L1 filtering omits unevaluated designs.</p>
<div class="bar"><label>Family <select id="family"></select></label><label>Score <select id="fidelity"><option value="score">L0 analytical</option><option value="queue_score">L1 queue</option></select></label>
<label>Horizontal axis <select id="axis"><option value="area">Area · mm²</option><option value="power">Power · W</option><option value="bandwidth">Bandwidth · GB/s</option><option value="sram_mib">SRAM · MiB</option><option value="clusters">Clusters</option></select></label></div>
<div class="grid"><article id="cloud"></article><article id="inspector"></article></div>
<article id="optimization"></article></section>
<section id="record"><small>05 / Provenance</small><h2>Evidence and reproduction</h2>
<article>
<h3>I-0001 · CPU pilot</h3>
<p>C-0070 reports small-to-large useful read ratios of 4.452× and 5.401× on logical CPU 2. Compilation ran concurrently. These derived ratios refer only to the two pilot blocks.</p>
<p>Q-0004 covers CUDA primitives. Q-0003 compares paired inference using frozen input IDs (C-0069). Q-0039 tested a frozen specialist on three unseen shapes. A1 lost three of six adverse phase comparisons with the GPU. All eight held-out reference groups missed their p90 target. The original 1152-token pair failed its numerical gate. S3 stopped during the 704-token CPU run after a new resource limit.</p>
<p>MEASURED identifies physical observations. DERIVED covers summaries, rates and residuals. CALIBRATED_SIMULATION requires independent validation within the evaluated domain. EXTRAPOLATED_SIMULATION extends beyond that domain. THEORETICAL_BOUND depends on explicit assumptions. SPECULATIVE covers designs with unverified costs.</p>
<p>N/A marks missing or unsupported estimates. Comparable energy, power, physical traffic and end-to-end first-token latency require additional instrumentation. Input IDs follow 1000 + (position mod 997), starting at zero.</p>
<details><summary>Rebuild and verify embedded inputs</summary>
<p>Run <code>python analysis/dashboard.py</code> from the project root. Compare SHA-256 digests with these exports before interpreting results.</p>
<div id="hashes"></div></details></article></section></main>
<script type="application/json" id="payload">__EXPORT__</script>
<script>
const $=id=>document.getElementById(id), D=JSON.parse($('payload').textContent),
 {cpu=[],gpu=[],rows=[],designs=[],errors=[],model_label,notes}=D.summary,
 pop=D.population||[], best=D.best, runs=D.optimization?.runs||[];
const ok=Number.isFinite, f=x=>ok(x)?x.toLocaleString('en-US',{maximumSignificantDigits:4}):'N/A',
 score=x=>ok(x)?x.toFixed(8):'N/A',
 esc=x=>String(x??'N/A').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;'),
 range=(a,b)=>ok(a)&&ok(b)?' ['+f(a)+' – '+f(b)+']':'',
 table=(headers,records)=>'<table><thead><tr>'+headers.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+
 records.map(r=>'<tr>'+r.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table>',
 palette=['#007b71','#375bc4','#c6521d','#82389f','#7a6700','#ab2b55'],
 unique=a=>[...new Set(a)], options=(id,a)=>a.forEach(x=>$(id).add(new Option(x,x)));
function plot(title,series,scatter=false,log=false){
 const pts=series.flatMap(s=>s.p).filter(p=>ok(p.x)&&ok(p.y));
 if(!pts.length)return '<h3>'+esc(title)+'</h3>N/A';
 const tx=x=>log?Math.log2(x):x, xs=pts.map(p=>tx(p.x)), xmin=Math.min(...xs), xmax=Math.max(...xs),
 ymax=Math.max(...pts.map(p=>p.y),1e-8)*1.06, X=x=>62+401*(tx(x)-xmin)/(xmax-xmin||1),Y=y=>221-198*y/ymax;
 let html='<figure><h3>'+esc(title)+'</h3><svg viewBox="0 0 490 260" role="img" aria-label="Interactive data chart">';
 for(let i=0;i<=4;i++){
  const y=ymax*i/4, x=xmin+(xmax-xmin)*i/4;
  html+='<path stroke="#e0e9e5" d="M62 '+Y(y)+'h401"/><text x="54" y="'+(Y(y)+4)+'" text-anchor="end">'+f(y)+'</text>';
  if(i===0||xmax>xmin)html+='<text x="'+(62+i*401/4)+'" y="243" text-anchor="middle">'+f(log?2**x:x)+'</text>';
 }
 series.forEach((s,i)=>{
  const c=palette[i%palette.length], valid=s.p.filter(p=>ok(p.x)&&ok(p.y)).sort((a,b)=>a.x-b.x);
  if(!scatter)html+='<polyline stroke="'+c+'" stroke-width="2" fill="none" points="'+valid.map(p=>X(p.x)+','+Y(p.y)).join(' ')+'"/>';
  for(const p of valid){
   const label=esc(s.name+' · '+f(p.x)+' → '+(p.idx!=null||p.history?score(p.y):f(p.y))+range(p.lo,p.hi));
   html+='<circle cx="'+X(p.x)+'" cy="'+Y(p.y)+'" r="'+(scatter?(i?4:2.6):4)+'" fill="'+c+'" opacity="'+(scatter && !i ? 0.45 : 1)+'" data-idx="'+(p.idx??-1)+'"><title>'+label+'</title></circle>';
  }
 });
 return html+'</svg>'+series.map((s,i)=>'<span class="key"><i style="background:'+palette[i%palette.length]+'"></i>'+esc(s.name)+'</span>').join('')+'<output></output></figure>';
}
function point(e){
 const t=e.target.closest('circle');
 if(!t)return;
 t.closest('figure').querySelector('output').textContent=t.textContent;
 if(e.type==='click'&&+t.dataset.idx>=0)inspect(pop[+t.dataset.idx],false);
}
document.addEventListener('pointerover',point);document.addEventListener('click',point);
const contexts=unique([...rows,...designs].map(r=>r.context)).sort((a,b)=>a-b);
options('context',contexts);$('context').value=rows.find(r=>r.split==='test')?.context??contexts[0]??'';
const backends=['cpu','gpu'];
for(const [id,index,value] of [['bw',0,best.bandwidth],['engines',1,best.units],['sram',2,best.local_kib]]){
 options(id,unique(D.options.map(x=>x[index]))); $(id).value=value; $(id).onchange=variant;
}
function variant(){
 const n=+$('context').value;
 const v=D.options.find(x=>x[0]===+$('bw').value&&x[1]===+$('engines').value&&x[2]===+$('sram').value);
 const rates=v[6][n]||[];
 $('variant').innerHTML='<small>SPECULATIVE · hypothetical</small>'+table(['Proxy legality','mm²','W','Prefill tok/s','Decode tok/s'],[[v[3]?'Rejected · '+v[3]:'Within proxy',f(v[4]),f(v[5]),f(rates[0]),f(rates[1])]]);
}
function compare(){
 variant();
 const n=+$('context').value,[c,g]=backends.map(b=>rows.find(r=>r.context===n&&r.backend===b)),
 d=designs.find(r=>r.context===n);
 $('split').textContent=c?.split??g?.split??'N/A';
 const rates=k=>[...[c,g].map(r=>f(r?.[k])+range(r?.[k+'_lo'],r?.[k+'_hi'])),
 f(c?.[k+'_sim']),f(g?.[k+'_sim']),f(d?.[k])+range(d?.['slow_'+k],d?.['fast_'+k])];
 $('results').innerHTML=table(['Metric','CPU observed','GPU observed','CPU model','GPU model','A1 model'],[
 ['Prefill · tok/s',...rates('pp')],['Decode · tok/s',...rates('tg')],
 ['Prefill · ms',...[c?.pp,g?.pp,c?.pp_sim,g?.pp_sim,d?.pp].map(x=>x>0?f(1000*n/x):'N/A')],
 ['Decode share of phase time',...[c,g,{pp:c?.pp_sim,tg:c?.tg_sim},{pp:g?.pp_sim,tg:g?.tg_sim},d].map(r=>r?.pp>0&&r?.tg>0?f(3200/(32+n*r.tg/r.pp))+'%':'N/A')],
 ['Decode · ms/step',...[c?.tg,g?.tg,c?.tg_sim,g?.tg_sim,d?.tg].map(x=>x>0?f(1000/x):'N/A')],
 ['Peak working set · MiB',f(c?.peak_mib),f(g?.peak_mib),'N/A','N/A','N/A'],
 ['Pair logit RMSE',f(c?.rmse),f(g?.rmse),'N/A','N/A','N/A'],
 ['Decode / observed GPU',...[c?.tg,g?.tg,c?.tg_sim,g?.tg_sim,d?.tg].map(x=>g?.tg>0&&x>0?f(x/g.tg)+'×':'N/A')],
 ['Energy per token','N/A','N/A','N/A','N/A','N/A'],
 ['Physical traffic per token','N/A','N/A','N/A','N/A','N/A']])+
 '<p>Reference prediction status · '+esc(model_label||'Unverified estimates')+'. Peak working set counts host memory only.</p>';
 const bw=gpu.find(r=>r.op==='d2d'),gemm=gpu.find(r=>r.op==='sgemm');
 const B=/GB/i.test(bw?.unit)?bw.value:null, F=/TFLOP/i.test(gemm?.unit)?gemm.value*1000:/GFLOP/i.test(gemm?.unit)?gemm.value:null;
 const p=['pp','tg'].map(k=>g?.['ai_'+k]);
 $('results').innerHTML+='<details><summary>Phase service estimates</summary>'+table(['Backend','Phase','Compute ms','Memory ms','Residual ms'],[c,g].flatMap(r=>['pp','tg'].map(k=>[r?.backend,k==='pp'?'Prefill':'Decode',f(r?.[k+'_services_ms']?.[0]),f(r?.[k+'_services_ms']?.[1]),f(r?.[k+'_residual_ms'])])))+'<p>Complete overlap uses the longer service. Residual is predicted time minus observed median. These are fitted demands, not operator timings.</p></details>';
 $('roof').innerHTML=B&&F&&p.every(x=>x>0)?plot('CUDA proxy · GFLOP/s vs FLOP/byte',[
 {name:'Primitive envelope',p:[0,F/B,Math.max(...p,F/B)*1.15].map(x=>({x,y:Math.min(B*x,F)}))},
 ...p.map((x,i)=>({name:i?'Decode':'Prefill',p:[{x,y:Math.min(B*x,F)}]}))])+
 table(['Phase','FLOP/byte','Proxy limiter'],p.map((x,i)=>[i?'Decode':'Prefill',f(x),x*B<F?'Memory':'Compute']))+
 '<p>Derived crossover '+f(F/B)+' FLOP/byte. Device copy and FP32 GEMM medians illustrate a roofline. Markers project workload intensity onto this proxy. Quantized inference uses different kernels.</p>':'<h3>CUDA roofline proxy</h3>N/A';
}
$('context').onchange=compare;compare();
$('rates').innerHTML=['pp','tg'].map(k=>'<article>'+plot((k==='pp'?'Prefill':'Decode')+' · tok/s vs prompt tokens',
 [false,true].flatMap(sim=>backends.map(b=>({name:b.toUpperCase()+(sim?' model':' observed'),p:rows.filter(r=>r.backend===b).sort((a,b)=>a.context-b.context).map(r=>({x:r.context,y:r[k+(sim?'_sim':'')]}))}))))+'</article>').join('');
$('errors').innerHTML='<h3>Absolute error · %</h3>'+table(['Backend','Split','Phase','Median','P90','Max'],errors.map(r=>[r.backend,r.split,r.phase,f(r.mape),f(r.p90),f(r.maximum)]))+
 '<p>Validation targets require median ≤20% and P90 ≤35%. Training errors describe fit only.</p>';
$('notes').textContent=notes||'';
$('curves').innerHTML=['read','chase','scale'].map((op,i)=>'<article>'+plot(
 ['Read · GB/s vs KiB','Latency · ns/hop vs KiB','Read · GB/s vs P cores'][i],
 (i===2?[0]:[2,12]).map(id=>({name:i===2?'P cores':'Logical CPU '+id,p:cpu.filter(r=>r.op===op&&(i===2||r.cpu===id)).map(r=>({...r,x:i===2?r.threads:r.bytes/1024,y:r.value}))})),false,i!==2)+'</article>').join('')+
 '<article><h3>CUDA primitives</h3>'+plot('Transfers · GB/s',[{name:'D2D, H2D, D2H',p:['d2d','h2d','d2h'].map((op,i)=>({x:i+1,y:gpu.find(r=>r.op===op)?.value}))}])+table(['Operation','Median','Min','Max','Unit'],gpu.map(r=>[r.op,f(r.value),f(r.lo),f(r.hi),r.unit]))+'<p>Device event timing. H2D and D2H use pinned host buffers. Launch reports amortized time for a minimal counter kernel.</p></article>';
options('family',['All',...unique(pop.map(r=>r.family)).sort()]);
function explore(){
 const axis=$('axis'), k=$('fidelity').value, filter=$('family').value;
 const points=pop.map((r,idx)=>({x:r[axis.value],y:r[k],idx,r})).filter(p=>(filter==='All'||p.r.family===filter)&&ok(p.y)&&ok(p.x));
 $('cloud').innerHTML=plot('Score vs '+axis.selectedOptions[0].text,[false,true].map(a=>({name:a?'Recorded Pareto':'Other',p:points.filter(p=>!!p.r.pareto===a)})),true)+
 '<p>'+points.length+' of '+pop.length+' designs shown. Select a point to inspect it. Pareto labels follow the search export across objectives and stay fixed when the axes change.</p><button id="reset">Inspect frozen candidate</button>';
 $('reset').onclick=()=>inspect(best,true);
}
for(const id of ['family','axis','fidelity'])$(id).onchange=explore;
function inspect(r,frozen){
 if(!r){$('inspector').textContent='N/A';return}
 $('inspector').innerHTML='<small>'+(frozen?'A1 · exploratory':'Population selection')+'</small><h3>'+esc(r.family)+' · '+esc(r.name)+'</h3>'+
 '<svg class="machine" viewBox="0 0 480 138" role="img" aria-label="Logical memory and compute organization">'+
 '<path d="M90 62H390 M90 68H390" stroke="#007569"/>'+
 [[1,'External memory',f(r.bandwidth)+' GB/s'],[166,'On-chip SRAM',f(r.sram_mib)+' MiB'],[331,f(r.clusters)+' clusters',f(r.lanes)+' lanes']].map(([x,a,b])=>
 '<g transform="translate('+x+' 28)"><rect width="146" height="74" rx="8"/><text x="73" y="32">'+a+'</text><text x="73" y="52">'+b+'</text></g>').join('')+
 '<text x="240" y="127">Logical view · '+f(r.link_bytes)+' link bytes / cluster / cycle</text></svg>'+
 table(['Speculative estimate','Value'],[['Area · mm²',f(r.area)],['Power · W',f(r.power)],['Local KiB per cluster',f(r.local_kib)],['Clock · MHz',f(r.mhz)],['L0 nominal',score(r.score)],['L1 nominal',score(r.queue_score)],['L1 pessimistic / optimistic',score(r.pessimistic)+' / '+score(r.optimistic)]])+
 '<details><summary>Full exported record</summary><pre>'+esc(JSON.stringify(r,null,2))+'</pre></details>';
}
explore();inspect(best,true);
$('optimization').innerHTML=plot('Cumulative best score vs legal evaluations',runs.map(r=>({name:r.method+' · '+r.seed,p:(r.history||[]).map((y,i)=>({x:(i+1)*25,y,history:true}))})))+
 table(['Method','Seed','Evaluations','Rejected','Seconds','Best'],runs.map(r=>[r.method,r.seed,r.evaluations,r.rejected,f(r.seconds),score(r.best)]))+
 '<p>Extra digits distinguish near ties in the scoring function. They do not measure physical accuracy.</p>';
$('hashes').innerHTML=Object.entries(D.hashes).map(([k,v])=>'<p>'+esc(k)+'<br><code>'+v+'</code></p>').join('');
</script></html>"""


if __name__ == "__main__":
    build()
