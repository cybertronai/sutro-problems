"use strict";
const layoutView=(()=>{
  let data,fetching=false,chosen,pass=18,last=18,page=0;
  let group="geometryC";
  const pageSize=10;
  const names={null:"Build and assign addresses",flow:"Reassign neighboring tiers",wide:"Reassign tiers up to four levels apart",raw:"Rebuild input copies",small:"Repair 13-instruction windows",medium:"Repair 20-instruction windows",large:"Repair 30-instruction windows",stages:"Search paired regions",joint:"Move products and rebuild their sums"};
  const relay=["Selective relays","Direct copies","Relay every group","Early relays","Fewer relays"];
  const describe=d=>relay[d.relay]+" · "+(d.serial?"serial":"pairwise");
  const score=(c,i=pass)=>c.path[i][1];
  const split=d=>d.split+" + "+(16-d.split);
  const number=c=>"#"+String(c.number).padStart(3,"0");
  function plot(cases,candidate){
    const x=i=>i/last*100;
    let low=Infinity,high=0;
    for(const c of cases){
      low=Math.min(low,score(c,last));
      high=Math.max(high,score(c,0));
    }
    const pad=Math.max(1,(high-low)*.055);
    low=Math.floor((low-pad)/100)*100;
    high=Math.ceil((high+pad)/100)*100;
    const y=n=>(high-n)/(high-low)*100;
    const path=c=>c.path.slice(0,last+1).map((p,i)=>x(i).toFixed(3)+","+y(p[1]).toFixed(3)).join(" ");
    const ticks=[high,(high+low)/2,low].map(n=>'<span style="top:'+y(n)+'%">'+fmt(n)+'</span>').join("");
    const lines=cases.filter(c=>c!==candidate).map(c=>'<polyline points="'+path(c)+'"/>').join("");
    const chart=$("#layoutTrend");
    chart.innerHTML=ticks+'<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">'+
      '<g class="layoutPeers">'+lines+'</g><polyline class="layoutMain" points="'+path(candidate)+'"/>'+
      '<path class="layoutGuide" d="M'+x(pass)+' 0 V100"/></svg><i style="left:'+x(pass)+'%;top:'+y(score(candidate))+'%"></i>';
    chart.setAttribute("aria-label","Cost at each pass for "+number(candidate)+". "+candidate.path.slice(0,last+1).map((p,i)=>i+" at "+fmt(p[1])).join(", "));
  }
  function diagram(d){
    const shape=$("#layoutShape");
    let html="",index=1;
    for(const right of [false,true]){
      const groups=right?d.right:d.left;
      const start=right?d.split+1:1,width=right?16-d.split:d.split;
      let pos=0;
      for(const rows of groups){
        const line=right?17-pos-rows:pos+1;
        html+='<div class="'+(right?"second":"first")+'" style="grid-column:'+start+' / span '+width+';grid-row:'+line+' / span '+rows+'"><span>'+index+++'</span></div>';
        pos+=rows;
      }
    }
    shape.innerHTML=html;
    shape.setAttribute("aria-label","Column split "+split(d)+". First panel rows "+d.left.join(", ")+". Second panel rows "+d.right.join(", ")+".");
    $("#layoutGroups").textContent=split(d)+" columns  ·  "+d.left.join("/")+" and "+d.right.join("/")+" rows";
  }
  function render(reset=false,keepPage=false){
    if(!data)return;
    const available=data.cases.filter(c=>c.group===group&&c.path.length>last);
    available.sort((a,b)=>score(a)-score(b)||a.number-b.number);
    if(reset||!available.includes(chosen))chosen=available[0];
    const rank=available.indexOf(chosen);
    if(!keepPage)page=Math.floor(rank/pageSize);
    const d=chosen.design;
    $("#layoutCode").textContent="Case "+number(chosen);
    $("#layoutRank").textContent="Rank "+(rank+1)+" of "+available.length;
    diagram(d);
    plot(available,chosen);
    $("#layoutStep").textContent=pass?"Cost at pass "+pass:"Initial read cost";
    $("#layoutScore").innerHTML=link(chosen.path[pass][0],fmt(score(chosen)));
    $("#layoutSaved").textContent=fmt(score(chosen,0)-score(chosen));
    $("#layoutAction").textContent=names[data.passes[pass]]||data.passes[pass];
    $("#layoutPass").textContent=pass+" / "+last;
    $("#layoutFinal").textContent="Pass "+last;
    const slider=$("#layoutCursor");
    slider.max=last;slider.value=pass;
    slider.setAttribute("aria-valuetext",$("#layoutStep").textContent+" of "+last+", "+fmt(score(chosen))+" weighted reads");
    const groups=d.inner.every(n=>n===d.inner[0])?d.inner.length+" groups of "+d.inner[0]:d.inner.join(" + ");
    $("#layoutCaption").textContent=describe(d)+" sums. The inner dimension uses "+groups+". "+
      (group==="walksA"?"Visit order "+d.order+", row variant "+d.weave+". ":"")+
      "Blue shows this case. Gray shows the other "+fmt(available.length-1)+" in this comparison. Lower is better.";
    $("#layoutCount").textContent=(page*pageSize+1)+"–"+Math.min((page+1)*pageSize,available.length)+" of "+available.length;
    $("#layoutRows").innerHTML=available.slice(page*pageSize,(page+1)*pageSize).map(c=>{
      const shape=c.design;
      return '<div class="layoutItem'+(c===chosen?" selected":"")+'" data-example="'+c.number+'">'+
        '<button aria-label="Select case '+c.number+'" aria-pressed="'+(c===chosen)+'">'+number(c)+'</button>'+
        '<span>'+split(shape)+'</span><span>'+shape.left.join("/")+"  ·  "+shape.right.join("/")+'</span><span>'+describe(shape)+'</span>'+
        link(c.path[pass][0],fmt(score(c)))+'<span>'+fmt(score(c,0)-score(c))+'</span></div>';
    }).join("");
    $("#layoutPrev").disabled=page===0;
    $("#layoutNext").disabled=(page+1)*pageSize>=available.length;
    $$("#layoutLength button").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.length)===last));
  }
  function jumpToTrials(){
    if(location.hash==="#layouts/trials"&&!$("#layoutTrials").hidden)requestAnimationFrame(()=>{
      if(location.hash==="#layouts/trials")$("#layoutTrials").scrollIntoView();
    });
  }
  function comparison(previous=null){
    const stats=data.comparison;
    if(!stats)return;
    $("#layoutTrials").hidden=false;
    $("#comparisonLink").hidden=false;
    const {series,trials,phases}=stats;
    const range=$("#trialCursor"),chart=$("#trialChart");
    range.max=trials;
    range.value=previous==null?trials:Math.min(previous,trials);
    $("#trialCount").textContent=fmt(trials)+" trials each";
    const low=Math.floor((Math.min(...series.map(x=>x.path.at(-1)[2]))-25)/200)*200;
    const high=Math.ceil((Math.max(...series.map(x=>x.path[0][2]))+25)/200)*200;
    const x=t=>100*t/trials,y=cost=>100*(high-cost)/(high-low);
    const dots=series.map((r,j)=>'<i class="track'+j+'"></i>').join("");
    const ticks=[0,25,50,75,100].map(yy=>'<span style="top:'+yy+'%">'+fmt(high-(high-low)*yy/100)+'</span>').join("");
    const lines=series.map((r,j)=>{
      const points=r.path.map(([t,key,score],i)=>(i?"H"+x(t).toFixed(3)+" V":"M0 ")+y(score).toFixed(3)).join("");
      return '<path class="track'+j+'" d="'+points+' H100"/>';
    }).join("");
    const boundaries=phases.slice(0,-1).map(p=>'<path class="trialBreak" d="M'+x(p.stop)+' 0 V100"/>').join("");
    chart.innerHTML=ticks+'<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">'+boundaries+lines+'<path id="trialGuide"/></svg>'+dots;
    const stages=[{stop:0,name:"Start"},...phases];
    $("#trialTime").textContent="The 7 + 9 search took "+fmt(Math.round(series[0].seconds/60))+" minutes of recorded trial time. The 8 + 8 search took "+fmt(Math.round(series[1].seconds/60))+" minutes. Each layout follows one sequence of decisions, so the results may depend on the seeds.";
    $("#trialPhases").innerHTML=stages.map(p=>'<button type="button" class="outline" data-trial="'+p.stop+'">'+(p.stop?'Trial '+fmt(p.stop):"Start")+'</button>').join("");
    function draw(){
      const at=Number(range.value);
      const nearest=series.map(r=>r.path.findLast(entry=>entry[0]<=at));
      $("#trialLeaders").innerHTML=series.map((r,j)=>{
        const [,key,score]=nearest[j];
        const diff=r.path[0][2]-score;
        return '<div class="track'+j+'"><span>'+(r.split===7?"7 + 9":"8 + 8")+' columns</span>'+link(key,fmt(score))+'<span class="muted">'+fmt(diff)+' saved</span></div>';
      }).join("");
      const d=nearest[1][2]-nearest[0][2];
      $("#trialDifference").textContent=!d?"Tied at "+fmt(nearest[0][2]):(d>0?"7 + 9":"8 + 8")+" leads by "+fmt(Math.abs(d));
      $("#trialPosition").textContent=fmt(at)+" / "+fmt(trials);
      $("#trialPhase").textContent=stages.find(p=>p.stop>=at).name;
      const a11y="Trial "+at+". 7 plus 9 at "+fmt(nearest[0][2])+". 8 plus 8 at "+fmt(nearest[1][2])+".";
      chart.setAttribute("aria-label",a11y);
      range.setAttribute("aria-valuetext",a11y);
      $("#trialGuide").setAttribute("d","M"+x(at)+" 0 V100");
      chart.querySelectorAll("i").forEach((el,j)=>{
        el.style.top=y(nearest[j][2])+"%";
        el.style.left=x(at)+"%";
      });
      $$("#trialPhases button").forEach(b=>b.setAttribute("aria-pressed",String(Number(b.dataset.trial)===at)));
    }
    range.oninput=draw;
    $("#trialPhases").onclick=e=>{
      const b=e.target.closest("[data-trial]");
      if(b){range.value=b.dataset.trial;draw()}
    };
    chart.onclick=e=>{
      const box=chart.getBoundingClientRect();
      range.value=Math.round((e.clientX-box.left)/box.width*trials);
      draw();
    };
    draw();if(previous===null)jumpToTrials();
  }
  function bind(){
    $("#layoutLength").onclick=e=>{
      const b=e.target.closest("[data-length]");if(!b)return;
      pass=last=Number(b.dataset.length);render(true);
    };
    $("#layoutGroup").onchange=e=>{group=e.target.value;render(true)};
    $("#layoutCursor").oninput=e=>{pass=Number(e.target.value);render()};
    $("#layoutRows").onclick=e=>{
      const row=e.target.closest("[data-example]");
      if(!row||e.target.closest("[data-open]"))return;
      chosen=data.cases.find(c=>c.group===group&&c.number===Number(row.dataset.example));
      render();
      if(e.detail===0)$('#layoutRows [aria-pressed="true"]').focus({preventScroll:true});
      if($("#layoutShape").getBoundingClientRect().bottom<64)$("#layouts").scrollIntoView();
    };
    $("#layoutPrev").onclick=()=>{page--;render(false,true)};
    $("#layoutNext").onclick=()=>{page++;render(false,true)};
  }
  let live=null;
  function refreshCounts(){
    const region=$("#trialNow");
    if(!live||!region)return;
    const buttons=[...region.querySelectorAll("button")];
    let running=false;
    for(const button of buttons){
      const lane=button.dataset.lane;
      const run=live.lanes.find(r=>r.lane===lane);
      const stats=live.stats.find(r=>r.lane===lane);
      const progress=button.querySelector("progress");
      const partial=run?.note.match(/(\d+) of (\d+) branches finished/);
      const finished=run?.note.match(/Completed (\d+) branches/);
      const count=Number(partial?.[1]??finished?.[1]??0);
      const total=Number(partial?.[2]??finished?.[1]??0);
      const active=run?.status==="active"&&live.now-Math.max(stats?.last??0,run.ts)<300;
      running||=active;
      button.querySelector("span").textContent=total?fmt(count)+" / "+fmt(total):"Waiting";
      progress.max=total||1;progress.value=count;
      const state=active?"Running":finished?"Complete":"Last report";
      button.querySelector("small").textContent=state+(stats?.best!=null?" · best "+fmt(stats.best):"")+" ↗";
    }
    region.hidden=!running;
  }
  function update(snapshot){
    live=snapshot;
    if($("#layouts").hidden)return;
    refreshCounts();
    if(data&&live.layout_revision&&live.layout_revision!==data.revision)show(true);
  }
  async function show(background=false){
    refreshCounts();
    if(data&&!background){jumpToTrials();return}
    if(fetching)return;
    fetching=true;
    if(!data)$("#layoutCaption").textContent="Loading verified layouts…";
    try{
      const res=await fetch("/api/layouts",{signal:AbortSignal.timeout(9000)});
      if(!res.ok)throw Error();
      const study=await res.json();
      if(!study.cases?.length)throw Error();
      if(background&&data){
        const position=Number($("#trialCursor").value);
        const wasLast=position===data.comparison?.trials;
        data.comparison=study.comparison;data.revision=study.revision;
        comparison(wasLast?study.comparison?.trials:position);
      }else{
        data=study;render(true);comparison();
      }
    }catch{
      if(background&&data)return;
      data=null;
      $("#layoutCaption").textContent="This archive does not have the full layout study. Reopen Layouts to retry.";
    }finally{fetching=false}
  }
  return {bind,show,update};
})();
