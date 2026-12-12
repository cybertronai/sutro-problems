"use strict";

// Profiles come from the Rust verifier. All totals and differences here
// use the integer common denominator until the final presentation.
const matrixView = (() => {
  const scaleLabel = ["A copies", "B copies", "A reads", "B reads", "Additions", "Output", "Sum copies"];
  const files = new Map();
  let selected = -1, kind = "C", compare = true, current = null, base = null, parked = "";
  let inFlight = "", terms = [], generation = 0, slice = 0, cachedSelector = "";
  const number = (n, digits=1) => n.toLocaleString("en-US",{minimumFractionDigits:0,maximumFractionDigits:digits});
  const signed = n => (n>0?"+":n<0?"−":"")+(n!==0&&Math.abs(n)<.005?"<0.01":number(Math.abs(n),2));
  const symbol = i => kind+"["+Math.floor(i/16)+", "+(i%16)+"]";
  const sumInts = ns => ns.reduce((a,b)=>a+b,0);
  const start = () => document.querySelector("#matrix");
  const fields = () => kind==="A"?[0,2]:kind==="B"?[1,3]:[0,1,2,3,4,5,6];
  const index = (i,k) => kind==="C"?16*i+k:kind==="A"?(i>>4)*256+16*k+(i%16):k*256+(i%16)*16+(i>>4);
  function cell(profile,i){
    const bill = Array(7).fill(0);
    const entries=[];
    for (let k=0;k<16;k++) {
      const j=index(i,k);
      const amounts=profile.terms[j];
      let total=0;
      for (const f of fields()){bill[f]+=amounts[f];total+=amounts[f];}
      entries.push({value:total,time:profile.ticks[j],id:j,amounts});
    }
    return {total:sumInts(bill),bill,entries};
  }
  async function get(key) {
    if(!files.has(key)) {
      if(files.size>=8)files.delete(files.keys().next().value);
      const req=await fetch("/api/profile/"+key,{signal:AbortSignal.timeout(7000)});
      if(!req.ok)throw Error("profile");
      const data=await req.json();
      if(data.sha!==key||!data.unit||data.terms.length!==4096||data.ticks.length!==4096||
         sumInts(data.totals)!==data.unit*data.score)throw Error("inconsistent profile");
      files.set(key,data);
    }
    return files.get(key);
  }
  function options(model,preferred) {
    const select=$("#mapSource");
    const refs=[{...model.best,name:"Best · live"}, {...model.seed,name:"Seed"}];
    if(model.controls.independent)refs.push({...model.controls.independent,name:"Independent"});
    const pub=model.refs.find(x=>x.score===63026);
    if(pub)refs.push({...pub,name:"Public reference"});
    if(preferred && !refs.slice(1).some(r=>r.sha===preferred))refs.push({sha:preferred,name:"Selected · "+preferred.slice(0,8)});
    const signature=JSON.stringify([preferred,refs.map(x=>[x.name,x.sha])]);
    if(signature===cachedSelector)return;
    cachedSelector=signature;
    select.replaceChildren();
    refs.forEach((v,i)=>select.add(new Option(v.name+(v.score?" · "+fmt(v.score):""),i?v.sha:"")));
    select.value=preferred;
  }
  async function update(m){
    $("#matrixNav").hidden=!m.profiles;
    if(start().hidden||!m.profiles)return;
    const match=/^#matrix\/([a-f0-9]{64})$/.exec(location.hash);
    parked=match?match[1]:"";
    options(m,parked);
    const key=parked||m.best.sha;
    if(key===inFlight)return;
    if(key===current?.sha&&base?.sha===m.seed.sha){
      // An earlier network response cannot overwrite a cached selection.
      if(inFlight){generation++;inFlight="";}
      $("#mapLoading").hidden=true;
      $("#mapPanel").hidden=false;
      return;
    }
    const serial=++generation;
    inFlight=key;
    $("#mapLoading").hidden=false;
    $("#mapLoading").textContent="Tracing reads through 4,096 products…";
    try{
      const data=await Promise.all([get(key),get(m.seed.sha)]);
      if(serial!==generation)return;
      if(data[0].unit!==data[1].unit)throw Error("incompatible limits");
      current=data[0];base=data[1];
      if(current.sha===base.sha)compare=false;
      $("#mapLoading").hidden=true;$("#mapPanel").hidden=false;
      paint(true);
    }catch{
      if(serial===generation){
        $("#mapLoading").textContent="This program’s cost breakdown is unavailable. Select another program or retry.";
        $("#mapPanel").hidden=true;
      }
    }finally{
      if(serial===generation)inFlight="";
    }
  }
  function mix(a,b,x){
    const rgb=a.map((t,i)=>Math.round(t+(b[i]-t)*x));
    const lum=rgb.map(v=>v/255).map(v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4);
    const l=.2126*lum[0]+.7152*lum[1]+.0722*lum[2];
    return {fill:"rgb("+rgb.join(",")+")",ink:l<.22?"#fff":"#101d35"};
  }
  function paint(reset) {
    if(!current||!base)return;
    const denom=current.unit;
    terms=Array.from({length:256},(_,i)=>{
      const now=cell(current,i),before=cell(base,i);
      const change=now.total-before.total;
      return {i,now,before,change,value:compare?change:now.total};
    });
    const data=terms.map(t=>t.value);
    const low=Math.min(...data),high=Math.max(...data);
    const extent=Math.max(1,Math.abs(low),Math.abs(high));
    const color=x=>compare?mix([242,245,249],x<0?[3,106,108]:[186,74,14],Math.sqrt(Math.abs(x)/extent)):
                         mix([232,241,255],[26,54,164],Math.pow((x-low)/Math.max(1,high-low),.82));
    const total=sumInts(terms.map(x=>x.now.total));
    const before=sumInts(terms.map(x=>x.before.total));
    if(kind==="C"&&(total!==current.score*denom||before!==base.score*denom))throw Error("Output totals disagree");
    const caption=kind==="C"?"All 256 outputs":kind==="A"?"All 256 entries of A":"All 256 entries of B";
    $("#mapTotal").innerHTML=caption+' <b>'+number(total/denom,0)+'</b><span class="'+(total<before?"good":"quiet")+'">'+signed((total-before)/denom)+' vs. seed</span>';
    $("#mapProgram").innerHTML=link(current.sha,"Inspect "+fmt(current.score)+" →");
    $$("[data-map]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.map===kind)));
    $$("[data-delta]").forEach(b=>b.setAttribute("aria-pressed",String((b.dataset.delta==="yes")===compare)));
    $("#mapCaption").textContent=kind==="C"?"Rows i and columns j · all read costs":kind==="A"?"Rows i and inner indices k · copies and A reads":"Inner indices k and columns j · copies and B reads";
    const nodes=[];
    const axis=t=>{const span=document.createElement("span");span.textContent=t;return span;};
    nodes.push(axis(kind));for(let j=0;j<16;j++)nodes.push(axis(j));
    if(reset||selected<0)selected=compare?data.indexOf(low):data.indexOf(high);
    for(const t of terms){
      if(t.i%16===0)nodes.push(axis(t.i>>4));
      const b=document.createElement("button"),v=t.value/denom;
      const title=symbol(t.i)+" · "+number(t.now.total/denom,2)+" reads · "+signed(t.change/denom)+" vs. seed";
      b.className="tile";b.dataset.cell=t.i;b.title=title;b.setAttribute("aria-label",title);
      b.setAttribute("aria-pressed",String(t.i===selected));b.tabIndex=t.i===selected?0:-1;
      const shade=color(t.value);
      b.style.background=shade.fill;b.style.color=shade.ink;
      const label=compare&&v!==0?(v<0?"−":"+")+(Math.abs(v)<.05?"<.1":Math.abs(v)<.5?
        Math.abs(v).toFixed(1).slice(1):Math.round(Math.abs(v))):Math.round(v);
      b.append(axis(label));nodes.push(b);
    }
    $("#heatmap").replaceChildren(...nodes);
    const bar=$("#mapScale");
    bar.style.background=compare?"linear-gradient(90deg,#036a6c,#f2f5f9,#ba4a0e)":"linear-gradient(90deg,#e8f1ff,#1a36a4)";
    $("#scaleLow").textContent=compare?"Lower · −"+number(extent/denom):number(low/denom);
    $("#scaleHigh").textContent=compare?"+"+number(extent/denom)+" · Higher":number(high/denom);
    $("#mapNote").textContent=compare?fmt(terms.filter(t=>t.change<0).length)+" cheaper · "+fmt(terms.filter(t=>t.change===0).length)+" unchanged · "+fmt(terms.filter(t=>t.change>0).length)+" costlier":"Grid values are rounded. Select an entry to see its cost.";
    $("#mapExplain").textContent=kind==="C"?"Each output includes its products, additions and final read. Each copy is split evenly among the products that use it, including through later copies.":"Each input includes the reads that make its copies and the reads that supply multiplications. Addition and output reads appear only on C.";
    selectCell(selected,false);
  }
  function highlight(j){
    const a=terms[selected],p=a.now.entries[j],prior=a.before.entries[j];
    const role=kind==="C"?"k":kind==="A"?"j":"i";
    const dt=p.value-prior.value;
    $$("#perTerm button").forEach((b,k)=>b.setAttribute("aria-pressed",String(k===j)));
    const n=p.id, i=n>>8, k=n%16, col=(n>>4)%16;
    $("#mapTerm").innerHTML='<div class="row"><strong>'+role+" = "+j+" · "+number(p.value/current.unit,2)+'</strong><span class="'+(dt<0?"good":"quiet")+'">'+signed(dt/current.unit)+' vs. seed</span></div>'+
      '<div class="termLine">A['+i+', '+k+'] × B['+k+', '+col+'] · instruction '+fmt(p.time)+'</div>';
  }
  function selectCell(i,focus){
    const a=terms[i];if(!a)return;
    const old=$("#heatmap [aria-pressed=true]");
    if(old){old.tabIndex=-1;old.setAttribute("aria-pressed","false");}
    selected=i;
    const n=$('[data-cell="'+i+'"]');n.tabIndex=0;n.setAttribute("aria-pressed","true");if(focus)n.focus({preventScroll:true});
    const d=current.unit;
    $("#mapKey").textContent=symbol(i);
    $("#mapValue").textContent=number(a.now.total/d,2);
    $("#mapDelta").textContent=signed(a.change/d)+" vs. seed";
    $("#mapDelta").className=a.change<0?"good":"muted";
    $("#mapAddress").textContent=kind==="C"?"Final address "+fmt(current.addresses[i]):"16 product reads";
    const bill=kind==="C"?[[0,1,6],[2,3],[4],[5]]:fields().map(f=>[f]);
    const labels=kind==="C"?["Copies","Multiplications","Additions","Output read"]:fields().map(f=>scaleLabel[f]);
    const roll=(r,g)=>sumInts(g.map(f=>r.bill[f]))/d;
    $("#mapBreakdown").innerHTML='<b>Read cost</b><b>Seed</b><b>Now</b><b>Change</b>'+bill.map((g,j)=>{
      const v=roll(a.now,g),prev=roll(a.before,g);
      return '<span>'+labels[j]+'</span><span>'+number(prev,2)+'</span><span>'+number(v,2)+'</span><span class="'+(v<prev?"good":"")+'">'+signed(v-prev)+'</span>';
    }).join("");
    const list=a.now.entries.map(e=>e.value);
    const highest=Math.max(...list);
    const role=kind==="C"?"k":kind==="A"?"j":"i";
    $("#termHeading").textContent="Product costs by "+role;
    $("#perTerm").innerHTML=list.map((v,k)=>'<button data-term="'+k+'" aria-label="'+role+' '+k+', '+number(v/d,2)+' reads"><i style="height:'+Math.max(2,Math.round(v*100/highest))+'%"></i><span>'+k+'</span></button>').join("");
    slice=list.indexOf(highest);highlight(slice);
  }
  function bind(){
    $("#mapSource").onchange=e=>{location.hash=e.target.value?"matrix/"+e.target.value:"matrix";};
    $("#heatmap").onkeydown=e=>{
      const key=e.key, steps={ArrowLeft:-1,ArrowRight:1,ArrowUp:-16,ArrowDown:16};
      if(!(key in steps))return;
      e.preventDefault();selectCell(Math.max(0,Math.min(255,selected+steps[key])),true);
    };
    start().addEventListener("click",e=>{
      const b=e.target.closest("button");if(!b)return;
      if(b.dataset.map){kind=b.dataset.map;paint(true);}
      if(b.dataset.delta){compare=b.dataset.delta==="yes";paint(true);}
      if(b.dataset.cell!==undefined)selectCell(+b.dataset.cell,false);
      if(b.dataset.term!==undefined){slice=+b.dataset.term;highlight(slice);}
      if(b.dataset.extreme){const costs=terms.map(t=>t.value);selectCell(costs.indexOf((b.dataset.extreme==="min"?Math.min:Math.max)(...costs)),false);}
    });
  }
  return {bind,update};
})();
