"use strict";
// This explorer follows the primary parent. A combined program can
// point to additional parents, which remain available in the drawer.
const pathView=(()=>{
  let series=[], endpoint="",current=0,zoom=false,source="best",range=[0,0],request=0,remote="",loadedSource="";
  function change(index){
    return index?series[index].score-series[index-1].score:0;
  }
  function rise(index){
    for(let i=index-1;i>0;i--) if(change(i)>0)return i;
    return -1;
  }
  function plot(){
    if(!series.length || $("#path").hidden)return;
    const host=$("#pathPlot"),w=host.clientWidth,h=w<530?166:194;
    if(!w)return;
    const n=series.length-1,span=zoom?Math.min(n,48):n;
    const first=Math.min(Math.max(0,current-Math.floor(span/2)),n-span),last=first+span;
    range=[first,last];
    const visible=series.slice(first,last+1);
    const lo=Math.min(...visible.map(p=>p.score)),hi=Math.max(...visible.map(p=>p.score),lo+1);
    const x=i=>span?54+(i-first)*(w-64)/span:w/2, y=v=>h-12-(h-24)*(v-lo)/(hi-lo);
    const grid=[hi,Math.floor((hi+lo)/2),lo].filter((v,i,a)=>a.indexOf(v)===i);
    const axis=grid.map(v=>'<text x="0" y="'+(y(v)+4)+'">'+fmt(v)+'</text><path d="M50 '+y(v)+' H'+w+'" stroke="var(--grid)"/>').join("");
    const points=visible.map((p,i)=>x(first+i).toFixed(2)+","+y(p.score).toFixed(2)).join(" ");
    const marks=visible.map((p,i)=>change(first+i)>0?'<circle cx="'+x(first+i)+'" cy="'+y(p.score)+'" r="3" fill="var(--output)"><title>Step '+fmt(first+i)+' · '+amount(change(first+i))+'</title></circle>':"").join("");
    const cx=x(current),cy=y(series[current].score);
    host.innerHTML='<svg style="width:100%;height:'+h+'px;stroke:none" aria-hidden="true">'+axis+
      '<polygon points="'+x(first)+','+(h-8)+' '+points+' '+x(last)+','+(h-8)+'" fill="var(--area)"/>'+
      '<polyline points="'+points+'" fill="none" stroke="var(--blue)" stroke-width="2" stroke-linejoin="round"/>'+marks+
      '<path d="M'+cx+' 3 V'+(h-3)+'" stroke="var(--axis)" stroke-dasharray="3 4"/>'+
      '<circle cx="'+cx+'" cy="'+cy+'" r="7" stroke="var(--blue)" stroke-width="2" fill="var(--paper)"/>'+
      '<circle cx="'+cx+'" cy="'+cy+'" r="4" fill="var(--blue)"/></svg>';
    host.setAttribute("aria-label","Cost at step "+current+" is "+fmt(series[current].score)+". Visible costs range from "+fmt(lo)+" to "+fmt(Math.max(...visible.map(p=>p.score)))+".");
    $("#pathBounds").textContent=span?"Steps "+fmt(first)+"–"+fmt(last):"Start";
  }
  function compare(){
    const prev=series[$("#pathCompare").value==="prior"?Math.max(0,current-1):0],p=series[current];
    const names={copy:"Copies",mul:"Products",add:"Sums",sub:"Subtract",output:"Outputs",total:"Total"};
    const row=(k,b,a)=>{
      const tag=k==="total"?"strong":"span",d=a-b;
      return '<'+tag+'>'+names[k]+'</'+tag+'><'+tag+'>'+fmt(b)+'</'+tag+'><'+tag+'>'+fmt(a)+'</'+tag+'><'+tag+' class="'+(d<0?"good":d>0?"riseCost":"muted")+'">'+amount(d)+'</'+tag+'>';
    };
    $("#pathTable").innerHTML='<div class="compare"><b>Reads</b><b>'+($("#pathCompare").value==="prior"?"Prior":"Start")+'</b><b>Selected</b><b>Δ</b>'+
      Object.keys(names).filter(k=>p.costs[k]||prev.costs[k]).map(k=>row(k,prev.costs[k]||0,p.costs[k]||0)).join("")+
      row("total",prev.score,p.score)+'</div>';
  }
  function select(index){
    if(!series.length)return;
    const last=series.length-1;
    current=Math.min(last,Math.max(0,index));
    const p=series[current],prev=series[current-1],d=change(current);
    $("#pathRange").max=last;
    $("#pathRange").value=current;
    $("#pathRange").disabled=!last;
    $("#pathRange").setAttribute("aria-valuetext","Step "+current+" of "+last+", cost "+fmt(p.score));
    $("#pathPrev").disabled=!current;
    $("#pathNext").disabled=current===last;
    $("#pathRise").disabled=rise(current)<0;
    $("#pathZoom").textContent=zoom?"Full path":"Zoom in";
    $("#pathZoom").disabled=last<=48;
    $("#pathStep").textContent="Step "+fmt(current)+" of "+fmt(last);
    $("#pathLane").innerHTML=label(p.lane);
    $("#pathTag").innerHTML=status(d<0?"rec":d>0?"riseCost":"",current?(d?amount(d):"Same cost"):"Start");
    $("#pathPair").innerHTML=(prev?link(prev.sha,fmt(prev.score))+" → ":"")+link(p.sha,fmt(p.score));
    $("#pathNote").textContent=p.note;
    let message=p.combined?"This step uses more than one parent. ":"";
    if(d>0){
      const offset=series.slice(current+1).findIndex(r=>r.score<prev.score);
      message+=offset<0?"No later step on this path beats the previous cost.":"The path first beats "+fmt(prev.score)+" after "+fmt(offset+1)+" more step"+(offset?"s":"")+".";
      $("#pathRecovery").innerHTML=message+(offset>=0?' <button id="pathJump">Go to '+fmt(series[current+offset+1].score)+' →</button>':"");
      if(offset>=0)$("#pathJump").onclick=()=>select(current+offset+1);
    }else $("#pathRecovery").textContent=message;
    $("#pathActions").innerHTML='<button data-open="'+p.sha+'" class="outline">Inspect program</button>'+($("#matrixNav").hidden?"":'<a class="outline" href="#matrix/'+p.sha+'">Cost map</a>');
    plot();compare();
  }
  async function update(data){
    if($("#path").hidden)return;
    const pin=/^#path\/([a-f0-9]{64})$/.exec(location.hash)?.[1];
    if(pin)source="pin";
    else if(source==="pin" || (source==="fresh" && !data.controls.independent))source="best";
    const choices={best:["Current best",data.best.sha]};
    if(data.ties)choices.compact=["Fewest copies at best cost",data.ties.ranges.copies[0].sha];
    if(data.controls.independent)choices.fresh=["Independent start",data.controls.independent.sha];
    if(pin)choices.pin=["Program "+pin.slice(0,8),pin];
    if(!choices[source])source="best";
    const list=$("#pathSource");
    if(list.length!==Object.keys(choices).length || list.dataset.pin!==(pin||"")){
      list.innerHTML=Object.entries(choices).map(([v,[s]])=>'<option value="'+v+'">'+s+'</option>').join("");
      list.dataset.pin=pin||"";
    }
    list.value=source;
    const key=choices[source][1];
    if(remote===key)return;
    remote=key;
    const token=++request;
    if(key===endpoint){$("#pathBody").hidden=$("#pathPanels").hidden=false;$("#pathMessage").hidden=true;plot();return;}
    const changingSource=loadedSource!==source;
    if(changingSource||pin||!series.length){
      $("#pathBody").hidden=$("#pathPanels").hidden=true;
      $("#pathMessage").hidden=false;$("#pathMessage").textContent="Loading ancestors…";
    }
    try{
      const response=await fetch("/api/node/"+key);
      if(!response.ok)throw Error(response.status);
      const result=await response.json();
      if(token!==request)return;
      if(!result.path?.length)throw Error("no path");
      const old=current<series.length-1?series[current]?.sha:null;
      series=result.path.reverse();
      endpoint=key;
      loadedSource=source;
      let next=old?series.findIndex(p=>p.sha===old):-1;
      if(next<0||pin||changingSource){next=series.length-1;zoom=false;}
      let a=0,b=0,c=0;
      for(let i=1;i<series.length;i++){const d=change(i);if(d<0)a++;else if(d>0)c++;else b++;}
      const delta=series.at(-1).score-series[0].score;
      $("#pathMetrics").innerHTML=[["Lower",fmt(a)],["Same cost",fmt(b)],["Higher",fmt(c)],["Net change",amount(delta)]].map(([title,value])=>'<div><span>'+title+'</span><strong>'+value+'</strong></div>').join("");
      $("#pathMessage").hidden=true;
      $("#pathBody").hidden=$("#pathPanels").hidden=false;
      select(next);
    }catch(error){
      if(token!==request)return;
      remote="";
      $("#pathMessage").hidden=false;
      $("#pathBody").hidden=$("#pathPanels").hidden=true;
      $("#pathMessage").textContent="This path is unavailable. Try another program.";
    }
  }
  function bind(){
    $("#pathSource").onchange=e=>{source=e.target.value;if(location.hash!=="#path")location.hash="#path";else update(model);};
    $("#pathCompare").onchange=compare;
    $("#pathRange").oninput=e=>select(Number(e.target.value));
    $("#pathPrev").onclick=()=>select(current-1);
    $("#pathNext").onclick=()=>select(current+1);
    $("#pathRise").onclick=()=>select(rise(current));
    $("#pathZoom").onclick=()=>{zoom=!zoom;select(current);};
    $("#pathPlot").onclick=e=>{
      const r=$("#pathPlot").getBoundingClientRect();
      select(Math.max(range[0],Math.min(range[1],Math.round(range[0]+(e.clientX-r.left-54)*(range[1]-range[0])/(r.width-64)))));
    };
    new ResizeObserver(plot).observe($("#pathPlot"));
  }
  return {bind,update};
})();
