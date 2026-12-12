"use strict";
// Compare complete raw-input histories in a common arithmetic clock.
function inputEffects(run) {
  const panel = $("#inputEffects");
  const effects = run.inputs;
  panel.hidden = !effects?.changes.length;
  if (panel.hidden) return;
  const {changes, fee_delta, beyond_two} = effects;
  const index = new Map(changes.map(r => [r.input, r]));
  const name = i => (i < 256 ? "A" : "B") + "[" + (i >> 4 & 15) + ", " + (i & 15) + "]";
  const change = v => (v < 0 ? "−" : v > 0 ? "+" : "") + fmt(Math.abs(v));
  const color = r => (r.delta < 0 ? "saved" : r.delta > 0 ? "spent" : "flat");
  $("#inputHeading").textContent = fmt(changes.length) + " input schedules changed";
  const rest = run.best - run.score - fee_delta;
  const raw = fee_delta ? "changed by " + change(fee_delta) : "stayed flat";
  $("#inputSummary").textContent = "Across both matrices, the cost of reading raw inputs for copies and products " + raw +
    ". Reads of partial sums and outputs changed by " + change(rest) + ". " +
    (beyond_two.length ? fmt(beyond_two.length) + " highlighted inputs need new copy times and more than two live copies. " : "") +
    "Choose a colored cell to compare its schedules.";
  const grid = start => {
    let cells = "";
    for(let i = start; i < start + 256; i++){
      const row = index.get(i);
      if (!row) {
        cells += '<i aria-hidden="true"></i>';
        continue;
      }
      const special = beyond_two.includes(i);
      const title = name(i) + " · " + change(row.delta) + (special ? " · new timing with 3+ copies" : "");
      cells += '<button type="button" class="' + color(row) + (special ? " wide" : "") +
         '" aria-pressed="false" aria-label="' + title + '" title="' + title + '" data-input="' + i + '"></button>';
    }
    const label = start ? "B · k × column" : "A · row × k";
    return '<div><h4>' + label + '</h4><div class="inputGrid" role="group" aria-label="' + label + '">' + cells + '</div></div>';
  };
  $("#inputMaps").innerHTML = grid(0) + grid(256);
  const menu = $("#inputSelect");
  menu.innerHTML = changes.map(r => '<option value="' + r.input + '">' + name(r.input) + ' · ' + change(r.delta) + '</option>').join("");
  const pick = i => {
    const row = index.get(i);
    menu.value = String(i);
    for(const b of $$("#inputMaps button")) b.setAttribute("aria-pressed", String(Number(b.dataset.input) === i));
    const {before, after} = row;
    const metric = (label,key) => '<div class="minor"><span>' + label + '</span><b>' +
        fmt(before[key]) + ' → ' + fmt(after[key]) + '</b></div>';
    $("#inputCosts").innerHTML = metric("First tier", "start") + metric("Peak live copies", "peak") + metric("Weighted reads", "fee");
    $("#inputLimit").textContent = beyond_two.includes(i)
        ? "This schedule needs " + row.new_slots + (row.new_slots === 1 ? " new copy slot" : " new copy slots") +
          " and reaches " + after.peak + " live copies."
        : row.new_slots ? "This schedule uses new copy times within the two-copy limit."
        : "The input can use the original copy times.";
    const dates = (data, old) => {
      const remaining = old.copies.map(c => c[0]);
      const rows = data.copies.map(c => {
        const [at, from, to, source, retired] = c, j = remaining.indexOf(at);
        if (j >= 0) remaining.splice(j, 1);
        const description = (source ? "Copy " + source : "Initial input") +
            (retired ? " retired after this read" : " retained after this read");
        return '<li title="' + description + '"' + (j < 0 ? ' class="different"' : '') +
            '><span>' + fmt(at) + '</span><b>' + from + ' → ' + to + '</b></li>';
      });
      return '<ol>' + (rows.join("") || "<li>None</li>") + '</ol>';
    };
    const history = (title, data, old) => '<div><h4>' + title + ' · ' + data.copies.length + ' copies</h4>' +
        '<div class="inputKeys"><span>After</span><span>Tiers</span></div>' + dates(data,old) + '</div>';
    $("#inputSchedule").innerHTML = history("Before",before,after) + history("After",after,before);
    $("#inputReads").innerHTML = before.muls.map(([step,first],j) => {
      const second = after.muls[j][1];
      return '<tr' + (first === second ? '' : ' class="different"') +
        '><td>' + fmt(step) + '</td><td>' + first + '</td><td>' + second + '</td></tr>';
    }).join("");
  };
  $("#inputMaps").onclick = e => {
    const b = e.target.closest("button[data-input]");
    if (b) pick(Number(b.dataset.input));
  };
  menu.onchange = () => pick(Number(menu.value));
  // Start with a new copy date and a large visible price change.
  const sorted = [...changes].sort((a,b) => Math.abs(b.delta)-Math.abs(a.delta));
  pick((sorted.find(r=>beyond_two.includes(r.input)) || sorted[0]).input);
}

function conflictStudy() {
  const panel = $("#conflict"), data = model.controls.conflict;
  panel.hidden = !data;
  if (!data || panel.dataset.key === data.source) return;
  panel.dataset.key = data.source;
  const tabs = $("#conflictTabs"), slider = $("#conflictRange");
  const names = ["Original", "Blocked proposal", "First repair", "Best repair"];
  const description = [
    "The original schedule costs 61,567. A[10,1] starts in tier 19. The solver tried moving it to tier 17, where its first read would cost less.",
    "At step 3,243 the proposed schedule loads A[10,1] before moving C[6,2] out of tier 1. Reversing the two copies would overflow tier 17. This proposal has no physical addresses and does not count as a score.",
    "The first repair loads A[10,1] at step 3,239 and finishes C[6,2] later. It keeps a copy of the sum and recovers the predicted one-point saving.",
    "A[10,1] now leaves tier 17 ten steps before C[6,2] is written there. The final addition writes directly to the result, saving one further read."
  ];
  const targets = [data.step, data.step, 3250, 3249];
  let selected = 1;
  slider.min = data.start;
  slider.max = data.end;
  tabs.innerHTML = names.map((name,i) => '<button type="button" data-choice="' + i + '">' +
      name + '<b>' + (i===1 ? "Infeasible" : fmt(data.programs[i].score)) + '</b></button>').join("");
  const capacity = (tier, n) => {
    const max = 2*tier-1;
    const dots = Array.from({length:Math.max(n,max)},(_,i) =>
      '<i class="' + (i>=max?"overflow":i<n?"used":"free") + '"></i>').join("");
    return '<div class="slotBlock"><div class="row"><span>Tier ' + tier + '</span><b>' + n + ' / ' + max +
        (n>max ? ' · over capacity' : n===max ? ' · full' : ' · available') + '</b></div><div class="slots" aria-hidden="true">' + dots + '</div></div>';
  };
  const show = step => {
    slider.value = step;
    const value = Number(slider.value), r = data.programs[selected], entry = r.trace[value - data.start];
    $("#conflictStep").textContent = "Step " + fmt(value);
    $("#conflictOp").textContent = {add:"Addition",mul:"Product",copy:"Copy"}[entry.op];
    $("#conflictPrev").disabled = value === data.start;
    $("#conflictNext").disabled = value === data.end;
    const operands = entry.sources.map(([label, tier])=>esc(label)+"<sub>"+tier+"</sub>").join(entry.op==="add"?" + ":" × ");
    $("#conflictStorage").innerHTML =
      '<div class="stepFormula" title="Subscripts show storage tiers">' + operands + ' → ' + esc(entry.name) +
      '<sub>' + entry.tier + '</sub>' + (entry.output ? ' <span>output</span>' : '') + '</div>' +
      capacity(1, entry.slots[0]) + capacity(17, entry.slots[1]);
  };
  const choose = i => {
    selected = i;
    const r = data.programs[i], first = data.programs[0];
    for (const b of tabs.children) b.setAttribute("aria-pressed", String(Number(b.dataset.choice)===i));
    const metric = (name,val) => '<div class="minor"><span>' + name + '</span><b>' + val + '</b></div>';
    $("#conflictFacts").innerHTML = metric(r.sha ? "Verified score" : "Predicted cost", r.sha ? link(r.sha,fmt(r.score)) : fmt(r.score)) +
      metric("Copy instructions",fmt(r.copies)) + metric("Arithmetic positions changed",fmt(data.positions[i]));
    const change = [...r.cost,r.score].map((v,j)=>v-[...first.cost,first.score][j]);
    $("#conflictCosts").innerHTML = ["Copy","Mul","Add","Output","Total"].map((k,j) => '<span>' + k + '<b class="' +
       (change[j]<0?"good":"") + '">' + (change[j]<0?"−":change[j]>0?"+":"") + fmt(Math.abs(change[j])) + '</b></span>').join("");
    $("#conflictCaption").textContent = description[i];
    show(targets[i]);
  };
  tabs.onclick = e => {const b=e.target.closest("button"); if (b) choose(Number(b.dataset.choice));};
  slider.oninput = () => show(slider.value);
  $("#conflictPrev").onclick = () => show(Number(slider.value)-1);
  $("#conflictNext").onclick = () => show(Number(slider.value)+1);
  choose(1);
}

function slotStudy() {
  const panel=$("#swaps"), data=model.controls.swaps;
  panel.hidden=!data;
  if(data)groupProgress(data.local);
  adjacentStudy(data?.adjacent||[]);
  windowStudy(data?.windows||[],data?.window_search);
  rotateStudy(data?.rotations||[]);
  if (!data || panel.dataset.key===data.after.sha) return;
  panel.dataset.key=data.after.sha;
  const {parent,after,unit,target}=data;
  const span=$("#swapSpan"), flip=$("#swapFlip");
  const sum=row=>row.reduce((x,y)=>x+y,0);
  const number=x=>x<0?"−"+Math.abs(x).toFixed(2):x>0?"+"+x.toFixed(2):"0";
  $("#swapIntro").textContent="The Rust search priced "+fmt(data.tested)+" swaps between different outputs. It let each input and sum choose its cheapest storage plan, then tested the best-looking swap in a real program.";
  function bars() {
    const rows=["Two products","Product and addition","Two additions"];
    let cheaper=0,total=0;
    $("#swapBars").innerHTML=rows.map((name,i)=>{
      const counts=[0,0,0];
      for(const line of data.groups.slice(0,Number(span.value)))line[i].forEach((v,j)=>counts[j]+=v);
      const n=sum(counts);
      cheaper+=counts[0];total+=n;
      const widths=counts.map(v=>n?100*v/n:0);
      return '<div class="swapGroup"><div class="row"><strong>'+name+'</strong><span>'+fmt(n)+'</span></div>'+
        '<div class="swapBand" aria-hidden="true">'+widths.map(v=>'<i style="width:'+v+'%"></i>').join("")+'</div>'+
        '<div class="swapLabels">'+["Cheaper","Tied","Higher"].map((kind,j)=>'<span>'+kind+' <b>'+fmt(counts[j])+'</b></span>').join("")+'</div></div>';
    }).join("");
    $("#swapTotal").textContent=fmt(cheaper)+" of "+fmt(total)+" swaps looked cheaper under these prices. Each still has to fit in the available memory.";
  }
  function show(changed) {
    flip.setAttribute("aria-pressed",String(changed));
    flip.textContent=changed?"Show original":"Show new order";
    $("#swapOrder").innerHTML=target.arithmetic.map((rank,i)=>{
      const [c,k]=target.labels[changed?1-i:i], r=Math.floor(c/16), j=c%16;
      const op=k===16?"Add terms for C["+r+","+j+"]":"A["+r+","+k+"] × B["+k+","+j+"]";
      return '<div class="swapOp '+(k===16?'sum':'product')+'"><span>'+fmt(rank)+'</span><b>'+op+'</b></div>';
    }).join("");
  }
  const stat=(label,n)=>'<div><span>'+label+'</span><b>'+n+'</b></div>';
  $("#swapMetrics").innerHTML=stat("Priced change",number(target.ticks/unit))+stat("Scored change",number(after.score-parent.score));
  $("#swapMeaning").textContent="Prices suggested "+number(target.input/unit)+" on inputs and "+number(target.sum/unit)+" on sums. Both valid orders cost "+fmt(parent.score)+" after assigning physical addresses.";
  $("#swapLinks").innerHTML=link(parent.sha,"Original program")+link(after.sha,"Verified swap");
  $("#swapNote").textContent="Positions count arithmetic instructions, starting at 1. Copies can move between them. The estimates use the original program’s storage prices and never count as records.";
  show(false); bars();
  flip.onclick=()=>show(flip.getAttribute("aria-pressed")!=="true");
  span.onchange=bars;
}

function groupProgress(data) {
  const panel=$("#nearChecks");
  panel.hidden=!data;
  if (!data) return;
  const {groups,width,unit}=data;
  const done=groups.filter(r=>r.length>3);
  const marker=groups.length+"."+done.length+"."+groups.filter(r=>r.length===7).length;
  if(panel.dataset.key===marker)return;
  panel.dataset.key=marker;
  const states=["Waiting","Below one point","Full solve","Unresolved","No candidate"];
  const colors=["waiting","screened","complete","limit","blank"];
  const rows=Array(7936/width).fill(null);
  for (const r of groups) rows[r[0]/width]=r;
  const kind=r=>r?r[3]??0:4;
  const count=i=>rows.filter(r=>kind(r)===i).length;
  const pairs=a=>a.reduce((s,r)=>s+r[1],0);
  $("#nearCount").textContent=fmt(done.length)+" / "+fmt(groups.length)+" groups";
  const retried=done.filter(r=>r[6]===true).length;
  const split=done.filter(r=>Array.isArray(r[6])).length;
  $("#nearCaption").textContent=split===2&&retried===3&&done.length===groups.length?
    "The Rust solver checked all "+fmt(pairs(groups))+" promising swaps, including combinations. Three groups needed a second pass. Two suggested a one-point saving by performing half a swap. Checking each choice separately left both below one point.":
    fmt(pairs(done))+" of "+fmt(pairs(groups))+" promising swaps reviewed together, including pairs that can be combined. The Rust filter stops early if it estimates that even one point is out of reach.";
  $("#nearKey").innerHTML=states.map((s,i)=>count(i)?'<span class="'+colors[i]+'">'+s+' <b>'+count(i)+'</b></span>':"").join("");
  const map=$("#nearMap"),slider=$("#nearSlider"),jump=$("#nearNext");
  const range=i=>fmt(i*width+1)+"–"+fmt((i+1)*width);
  map.innerHTML=rows.map((r,i)=>'<i data-idx="'+i+'" title="'+range(i)+' · '+states[kind(r)]+'" class="'+colors[kind(r)]+'"></i>').join("");
  function pick(i) {
    slider.value=String(i);
    slider.setAttribute("aria-valuetext","Positions "+range(i));
    map.querySelector(".current")?.classList.remove("current");
    map.children[i].classList.add("current");
    const r=rows[i], type=kind(r);
    let note="Positions "+range(i)+" · ";
    if(!r) note+="No swap looked cheaper.";
    else {
      note+=fmt(r[1])+(r[1]===1?" pair":" pairs")+" · Best initial estimate "+(-r[2]/unit).toFixed(2)+" points. ";
      if(type===0) note+="Waiting for this group.";
      if(type===1) note+=(r[6]===true?"The second pass":"The filter")+" estimated "+Math.max(0,r[4]).toFixed(2)+" points after "+fmt(r[5])+" rounds.";
      if(Array.isArray(r[6])){
        const [slots,weight,yes,no]=r[6];
        note+="The solve assigned "+Math.round(weight*100)+"% to the exchange at slots "+slots.map(fmt).join(" and ")+" including input copies. The estimate fell to "+yes.toFixed(2)+" points with the swap and "+no.toFixed(2)+" without it.";
      }else if(type===2) note+="The full relaxation estimated "+Math.max(0,r[4]).toFixed(2)+" points after "+fmt(r[5])+" rounds. Fractions can still prevent a valid assignment.";
      if(type===3) note+="This search ended without a conclusion.";
    }
    $("#nearReadout").textContent=note;
  }
  slider.max=String(rows.length-1);
  slider.oninput=()=>pick(Number(slider.value));
  map.onclick=e=>{if(e.target.dataset.idx!==undefined)pick(Number(e.target.dataset.idx))};
  const solved=rows.flatMap((r,i)=>kind(r)===2?[i]:[]);
  jump.hidden=!solved.length;
  jump.onclick=()=>pick(solved.find(i=>i>Number(slider.value))??solved[0]);
  pick(Number(slider.value));
}

function rotateStudy(rows) {
  const panel=$("#rotations"),span=$("#cycleSpan"),flip=$("#cycleFlip");
  panel.hidden=!rows.length;
  if (!rows.length) return;
  const ids=rows.map(r=>r.distance).join(",");
  if(span.dataset.ids!==ids){
    span.dataset.ids=ids;
    span.replaceChildren(...rows.map(r=>new Option(r.distance===4?"2 to 4 positions":"5 to 8 positions",r.distance)));
    const total=key=>rows.reduce((n,r)=>n+r[key],0);
    $("#cycleIntro").textContent="The Rust search found "+fmt(total("tested"))+" legal rotations. Of these, "+fmt(total("cheaper"))+" looked cheaper at the starting prices. Each rotation moves the first instruction to a second position, the second to a third and the third back to the first.";
  }
  function draw(){
    const r=rows.find(item=>item.distance===Number(span.value))||rows[0];
    const [delta,,change,labels,ranks]=r.top;
    const moved=flip.getAttribute("aria-pressed")==="true";
    const signature=[r.distance,moved].join("-");
    if($("#cycleOrder").dataset.view!==signature){
      $("#cycleOrder").dataset.view=signature;
      const stat=(s,n)=>'<div><span>'+s+'</span><b>'+fmt(n)+'</b></div>';
      $("#cycleCounts").innerHTML=stat("Legal rotations",r.tested)+stat("Initially cheaper",r.cheaper);
      flip.textContent=moved?"Show original":"Rotate";
      $("#cycleOrder").innerHTML=ranks.map((rank,i)=>{
        const id=moved?(i+2)%3:i, value=labels[id], cell=Math.floor(value/17), k=value%17;
        const a=Math.floor(cell/16),b=cell%16;
        const op=k===16?"Sum for C["+a+","+b+"]":"A["+a+","+k+"] × B["+k+","+b+"]";
        const route=fmt(ranks[id])+" → "+fmt(ranks[(id+1)%3]);
        return [rank,'<div class="swapOp '+(k===16?"sum":"product")+'"><span>'+route+'</span><b>'+op+'</b></div>'];
      }).sort((a,b)=>a[0]-b[0]).map(x=>x[1]).join("");
      const price=x=>(x<0?"−":x>0?"+":"")+(Math.abs(x)/r.unit).toFixed(2);
      $("#cyclePrice").textContent="Initial estimate "+price(delta)+" points. Inputs contribute "+price(change[0])+" and sums "+price(change[1])+". Arrows track arithmetic positions in the original and rotated order.";
    }
    const bar=(name,a,b)=>'<div class="checkRow"><div class="row"><span>'+name+'</span><b>'+fmt(a)+' / '+fmt(b)+'</b></div><div class="checkTrack" role="progressbar" aria-label="'+name+'" aria-valuenow="'+a+'" aria-valuemin="0" aria-valuemax="'+b+'"><i style="width:'+(100*a/b).toFixed(2)+'%"></i></div></div>';
    $("#cycleProgress").innerHTML=bar("Groups tested",r.checked,r.groups)+bar("Below one point",r.resolved,r.cheaper);
    $("#cycleSummary").textContent=fmt(r.rounds)+" pricing rounds. "+fmt(r.split)+" groups needed closer inspection. Rust has run "+fmt(r.cases)+" separate cases so far.";
  }
  span.onchange=()=>{flip.setAttribute("aria-pressed","false");draw()};
  flip.onclick=()=>{flip.setAttribute("aria-pressed",String(flip.getAttribute("aria-pressed")!=="true"));draw()};
  draw();
}

const nextBounds = new Map();
function adjacentStudy(rows){
  const panel=$("#adjacent"),scope=$("#adjScope"),slider=$("#adjSelect");
  panel.hidden=!rows.length;
  const revision=rows.map(r=>[r.sha,r.tag,r.closed].join("-")).join("/");
  if (!rows.length||scope.dataset.revision===revision)return;
  scope.dataset.revision=revision;
  const sum=key=>rows.reduce((n,r)=>n+r[key],0);
  $("#adjCovered").textContent=fmt(sum("closed"))+" of "+fmt(sum("legal"))+" ruled out";
  const far=rows[rows.length-1].distance?.[1]||1;
  $("#adjLead").textContent=sum("closed")===sum("legal")
    ? "Rust checked all "+fmt(sum("neighbors"))+" pairs "+(far===1?"of adjacent instructions":"up to "+far+" arithmetic positions apart")+". None can save a point in the "+fmt(rows[0].score)+" program. "+fmt(sum("illegal"))+" pairs would break a reduction and "+fmt(sum("unchanged"))+" have identical labels."
    : "Each check gives the lowest cost a swap could still reach. "+fmt(sum("legal")-sum("closed"))+" pairs remain open.";
  const prior=scope.value;
  scope.innerHTML=rows.map(r=>'<option value="'+r.tag+'">'+(r.distance?r.distance.join("–")+" apart":"Adjacent")+(r.same?" · same output":" · different outputs")+'</option>').join("");
  if(rows.some(r=>r.tag===prior))scope.value=prior;
  async function render(){
    const r=rows.find(item=>item.tag===scope.value);
    const limit=(r.score-1)*r.unit;
    const steps=["Original prices","Move two positions","Include neighbors","Revise prices"];
    const selected=r.distance?[0,1,3]:[0,1,2,3];
    const stats=(name,value)=>'<div><span>'+name+'</span><b>'+fmt(value)+'</b></div>';
    $("#adjCounts").innerHTML=stats("Legal swaps",r.legal)+stats("Ruled out",r.closed);
    $("#adjStages").innerHTML=[r.eligible,r.placed,r.expanded,r.open.length].map((n,i)=>!selected.includes(i)?"":
      '<div class="row"><span>'+steps[i]+'</span><b>'+fmt(n)+'</b></div><div class="adjTrack"><i style="width:'+(100*n/Math.max(1,r.eligible)).toFixed(3)+'%"></i></div>').join("");
    $("#adjPartition").textContent=r.same
      ? "This group includes "+fmt(r.placements+r.windows)+" alternative placements for the instructions in the new order. Each bound allows storage choices to change."
      : "Rust tried "+fmt(r.placements+r.windows)+" ways to place the instructions on a virtual timeline. Their order never changes during this step.";
    $("#adjFiles").innerHTML=link(r.sha,"Starting program")+'<a href="/proof/'+r.sha+'.json" download>Base prices ↓</a><a href="/adjacent/'+r.tag+'.json" download>Price changes ↓</a><a href="/adjacent/'+r.tag+'.report.json" download>Checked bounds ↓</a>';
    $("#adjPair").textContent="Loading pairs…";
    $("#adjReason").textContent="";
    $("#adjDecision").textContent="";
    const controls=[slider,$("#adjPrev"),$("#adjNext"),$("#adjTight")];
    controls.forEach(el=>{el.disabled=true;});
    let positions;
    const key=revision+"/"+r.tag;
    try{
      if(!nextBounds.has(key)){
        const res=await fetch("/adjacent/"+r.tag+".report.json");
        if(!res.ok)throw new Error("Missing bounds");
        const detail=await res.json();
        if(detail.sha!==r.sha||detail.closed!==r.closed||detail.bounds.length!==r.cheaper)throw new Error("Stale bounds");
        nextBounds.set(key,detail.bounds);
      }
      positions=nextBounds.get(key);
    }catch{
      if(scope.value===r.tag)$("#adjPair").textContent="Reload to fetch the latest pairs";
      return;
    }
    if(scope.value!==r.tag||revision!==scope.dataset.revision)return;
    const choose=cost=>positions.reduce((idx,row,i)=>cost(row)<cost(positions[idx])?i:idx,0);
    const cheapest=choose(row=>row[1][0]);
    const tight=choose(row=>row[1][3]-limit);
    // Truncate downward so the displayed decimal lower bound is valid.
    const price=t=>fmt(Math.floor(t/r.unit))+"."+String(Math.floor(1e7*(t%r.unit)/r.unit)).padStart(7,"0");
    controls.forEach(el=>{el.disabled=false;});
    $("#adjTight").textContent= r.open.length?"Open pair":"Tightest bound";
    slider.max=positions.length-1;
    function inspect(idx){
      const [key,values]=positions[idx];
      const [rank,next]=Array.isArray(key)?key:[key,key+1];
      $("#adjPair").textContent="Ranks "+fmt(rank)+" and "+fmt(next);
      slider.value=idx;
      slider.setAttribute("aria-valuetext","Ranks "+fmt(rank)+" and "+fmt(next));
      $("#adjPrev").disabled=idx===0;
      $("#adjNext").disabled=idx===positions.length-1;
      const names=["Starting bound","Two positions","With neighbors","Final bound"];
      $("#adjReason").innerHTML=values.map((v,i)=>!selected.includes(i)?"":'<div class="row'+(v>limit?" done":"")+'"><span>'+names[i]+'</span><b>≥ '+price(v)+'</b></div>').join("");
      const min=Math.ceil(values[3]/r.unit);
      $("#adjDecision").textContent="Pair "+fmt(idx+1)+" of "+fmt(positions.length)+" that looked cheaper. "+
        (min>=r.score?"The score is an integer, so this order must cost at least "+fmt(min)+".":"The bound still allows a cost of "+fmt(min)+". No program has reached it.");
    }
    slider.oninput=()=>inspect(Number(slider.value));
    $("#adjNext").onclick=()=>inspect(Number(slider.value)+1);
    $("#adjPrev").onclick=()=>inspect(Number(slider.value)-1);
    $("#adjTight").onclick=()=>inspect(tight);
    inspect(cheapest);
  }
  scope.onchange=render;
  render();
}

const orderTables=new Map();
function windowStudy(rows,queue){
  const panel=$("#orders"), selector=$("#orderWidth"), status=$("#orderQueue");
  panel.hidden=!rows.length&&!queue;
  if(panel.hidden)return;
  status.hidden=!queue;
  if(queue){
    const percent=(100*queue.done/queue.total).toFixed(1), open=queue.done-queue.priced;
    const title=queue.active?"Checking "+queue.width+" instructions":queue.done===queue.total?queue.width+" instructions · first pass complete":queue.width+" instructions · search";
    status.innerHTML='<div class="row"><b>'+title+'</b><span>'+fmt(queue.done)+' / '+fmt(queue.total)+' · '+percent+'%</span></div>'+
      '<div class="checkTrack" role="progressbar" aria-label="Four instruction search" aria-valuenow="'+queue.done+'" aria-valuemax="'+queue.total+'"><i style="width:'+percent+'%"></i></div>'+
      '<div class="muted">Of '+fmt(queue.legal)+' further legal orders, '+fmt(queue.total)+' needed new prices. '+fmt(open)+' needed a second pass. Each bound gets a separate integer check.</div>';
  }
  $("#orderResults").hidden=!rows.length;
  if(!rows.length){
    $("#ordersIntro").textContent="Rearranging several operations can free storage at a different time. Rust is testing every order of consecutive instructions in the 61,565 program.";
    return;
  }
  const revision=rows.map(r=>r.digest).join("/");
  if(selector.dataset.revision===revision)return;
  selector.dataset.revision=revision;
  selector.replaceChildren(...rows.map(r=>new Option(r.width+" instructions",r.width)));
  selector.value=rows[rows.length-1].width;
  async function load(){
    const row=rows.find(r=>r.width===Number(selector.value));
    const {sha,width,unit,score,digest}=row;
    const current=()=>selector.value===String(width)&&selector.dataset.revision===revision;
    const count=width===3?6:width===4?24:120;
    const title=$("#ordersTitle"),intro=$("#ordersIntro");
    title.textContent="Checking every order of "+width+" instructions";
    intro.textContent="Loading the checked bounds…";
    $("#orderResults .policyGrid").hidden=true;
    $("#orderScope").textContent="";
    $("#orderFiles").replaceChildren();
    let data;
    try{
      if(!orderTables.has(digest)){
        const res=await fetch("/orders/"+width+"/table.json");
        if(!res.ok)throw Error("Missing table");
        const t=await res.json();
        if(t.sha!==sha||t.score!==score||t.prices!==row.prices||t.width!==width||t.matrix.length!==row.windows||t.perms.length!==count)throw Error("Mismatched table");
        orderTables.set(digest,t);
      }
      data=orderTables.get(digest);
    }catch{
      if(current()){
        intro.textContent="The table is unavailable. Try reloading this page.";
        delete selector.dataset.revision;
      }
      return;
    }
    if(!current())return;
    $("#orderResults .policyGrid").hidden=false;
    const {order,perms,matrix,prices_by_move:costs,base}=data;
    const grid=$("#orderGrid"),seek=$("#orderSeek"),rank=$("#orderRank");
    const symbol=i=>"ABCDE"[i];
    const label=a=>a.map(symbol).join(" ");
    const amount=v=>fmt(Math.floor(v/unit))+"."+String(Math.floor(1e6*(v%unit)/unit)).padStart(6,"0");
    const bestCost=id=>id===0?score*unit:id===1?base:costs[id-2][1];
    let best=[Infinity,1,0],tight=[Infinity,1,0];
    for(let i=0;i<matrix.length;i++)matrix[i].forEach((id,j)=>{
      if(id<2)return;
      const [old,after]=costs[id-2];
      if(old<best[0])best=[old,i+1,j];
      if(after<tight[0])tight=[after,i+1,j];
    });
    title.textContent="No cheaper order of "+width+" consecutive instructions";
    intro.textContent="All "+fmt(row.windows)+" blocks in the "+fmt(score)+" program were checked in "+count+" orders each. Across overlapping blocks there are "+fmt(row.unique)+" distinct legal changes. None can save a point.";
    $("#orderScope").textContent="Ranks count products and additions only. Each test allows new copies, storage locations and ways of grouping sums. The bound applies to the selected block with all other arithmetic kept in order.";
    const links=rows.filter(r=>r.width<=width).map(r=>'<a href="/orders/'+r.width+'/report.json" download>'+r.width+'-slot bounds ↓</a><a href="/orders/'+r.width+'/prices.json" download>Price changes ('+r.width+') ↓</a>');
    $("#orderFiles").innerHTML=link(sha,"Starting program")+'<a href="/proof/'+sha+'.json" download>Base prices ↓</a>'+links.join("")+'<a href="/orders/'+width+'/table.json" download>All orders ↓</a>';
    seek.max=rank.max=matrix.length;
    grid.classList.toggle("four",width>=4);
    let at;
    function inspect(n,choice,scroll=true){
      at=Math.min(matrix.length,Math.max(1,Math.trunc(n)||1));
      seek.value=rank.value=at;
      seek.setAttribute("aria-valuetext","Starting rank "+fmt(at));
      $("#orderPrev").disabled=at===1;
      $("#orderNext").disabled=at===matrix.length;
      const row=matrix[at-1],tags=order.slice(at-1,at+width-1);
      const nValid=row.filter(x=>x>=0).length;
      $("#orderCount").textContent=nValid+" of "+count+" allowed";
      // Changing the number field can fire between pointer down and
      // click. Keep the buttons in place as their values change.
      if(grid.children.length!==perms.length){
        grid.innerHTML=perms.map(p=>'<button type="button" aria-pressed="false"><b>'+label(p)+'</b><span></span></button>').join("");
      }
      Array.from(grid.children).forEach((b,j)=>{
        const id=row[j];
        b.classList.toggle("early",id<0);
        b.lastElementChild.textContent=id<0?"Too early":id===0?"Original":"≥ "+fmt(Math.ceil(bestCost(id)/unit));
      });
      function choose(index,reveal){
        const id=row[index],p=perms[index],selected=grid.children[index];
        Array.from(grid.children).forEach(b=>b.setAttribute("aria-pressed",b===selected?"true":"false"));
        if(reveal&&width>=4)grid.scrollTop=selected.offsetTop-grid.children[0].offsetTop;
        $("#orderHeading").textContent="Ranks "+fmt(at)+"–"+fmt(at+width-1);
        $("#orderList").innerHTML=p.map((q,i)=>{
          const tag=tags[q],out=Math.floor(tag/17),k=tag%17,rr=out>>4,c=out&15;
          const name=k===16?"Add two partial sums":"A["+rr+","+k+"] × B["+k+","+c+"]";
          return '<div class="swapOp'+(k===16?" sum":"")+'"><span>'+symbol(q)+' · '+fmt(at+i)+'</span><div><b>'+name+'</b><small>For C['+rr+','+c+'] · from rank '+fmt(at+q)+'</small></div></div>';
        }).join("");
        const stat=(l,v)=>'<div><span>'+l+'</span><b>'+v+'</b></div>';
        const prices=$("#orderCosts"),note=$("#orderNote");
        if(id===-1){
          prices.innerHTML=stat("Order",label(p))+stat("Status","Too early");
          note.textContent="An addition for one output would run before it had two partial sums available.";
        }else if(id===0){
          prices.innerHTML=stat("Verified cost",fmt(score))+stat("Lower bound",amount(base));
          note.textContent=index===0?"The original order reaches the minimum for this sequence. Choose another order to see its lower bound.":"These additions contribute to the same output. Exchanging their labels leaves the same arithmetic order.";
        }else{
          const values=id===1?[base,base]:costs[id-2];
          prices.innerHTML=stat("Starting bound","≥ "+amount(values[0]))+stat("Checked bound","≥ "+amount(values[1]));
          const cost=Math.ceil(values[1]/unit);
          const why=id===1?"The original prices suffice. ":values[0]===values[1]?"The initial bound already excludes a one-point saving. ":"Rechecking the storage costs raised the bound. ";
          note.textContent=why+"Scores are integers, so this order must cost at least "+fmt(cost)+". A bound alone does not establish that the order can attain it.";
        }
      }
      Array.from(grid.children).forEach((b,i)=>b.onclick=()=>choose(i,false));
      choose(choice??row.reduce((best,id,i)=>id>1&&(row[best]<2||costs[id-2][0]<costs[row[best]-2][0])?i:best,0),scroll);
    }
    rank.onchange=()=>{if(rank.valueAsNumber!==at)inspect(rank.valueAsNumber);};
    rank.onkeydown=e=>{if(e.key==="Enter"){e.preventDefault();inspect(rank.valueAsNumber);}};
    seek.oninput=()=>inspect(Number(seek.value));
    $("#orderPrev").onclick=()=>inspect(at-1);
    $("#orderNext").onclick=()=>inspect(at+1);
    $("#orderCheapest").onclick=()=>inspect(best[1],best[2]);
    $("#orderClose").onclick=()=>inspect(tight[1],tight[2]);
    inspect(best[1],best[2]);
  }
  selector.onchange=load;
  load();
}
