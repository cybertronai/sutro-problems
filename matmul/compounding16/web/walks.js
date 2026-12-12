"use strict";
// Detailed matched runs are fetched once when Evidence is first opened.
const walkStudies = (() => {
  let data, pending=false;
  const labels=["Final 768","Earlier 768","All products"];
  const omissions=[
    ["neutral carry","Keep neutral repairs"],
    ["ordinary","Ordinary changes"],
    ["parity","Line exchanges"],
    ["parity flow","Match storage on lines"],
    ["tier exchanges","Exchange storage tiers"],
    ["secondary score","Break ties by preference"],
    ["ranked assignment","Rank assignments"],
    ["sum relays","Move partial sums"],
    ["terminal pricing","Price final choices"],
    ["final tier pass","Last tier adjustment"]
  ];
  const minor=(name,value)=>'<div class="minor"><span>'+name+'</span>'+value+'</div>';
  const total=a=>a.reduce((s,n)=>s+n,0);
  const runs=()=>data.batches[Number($("#regionBatch").value)];
  const range=a=>fmt(a[0]+1)+'–'+fmt(a[1]);
  const option=(id,name)=>'<option value="'+id+'">'+esc(name)+'</option>';

  function editReplay(){
    const which=Number($("#editTrial").value),type=$("#editType").value;
    const r=data.edits.trials[which],records=data.edits.programs;
    const source=records[r.precursor],target=records[r.child],hit=r.recheck.hit;
    $("#editStamp").textContent="Step "+hit.pass+" · products "+fmt(hit.start+1)+"–"+fmt(hit.start+hit.width);
    $("#editFinding").textContent=[
      "B[10,1] went straight from tier 9 to 2. B[6,1] took the tier 1 slot. This removed one copy while keeping the total cost of arithmetic reads unchanged.",
      "A change to the order of the products let one copy of B[5,14] serve in place of three.",
      "Making a new copy of A[1,3] allowed several reads to use tier 1. The cheaper arithmetic offset its cost."
    ][which];
    $("#editExpenses").innerHTML=[["copy","Copies"],["mul","Multiplies"],["add","Additions"],["output","Results"],["total","Total"]].map(([key,title])=>{
      const v=key==="total"?target.score-source.score:target.read_costs[key]-source.read_costs[key];
      return "<div><span>"+title+'</span><b class="'+(v<0?"good":"")+'">'+(v>0?"+":v<0?"−":"")+fmt(Math.abs(v))+"</b></div>";
    }).join("");
    const name=term=>{
      const [m,mask]=term[0].split("/");
      if(!mask)return m;
      const bits=parseInt(mask,16);
      return m+(bits&&(bits&(bits-1))===0?" · k"+Math.log2(bits):" · "+mask);
    };
    function print(rows,key,label){
      const selected=rows.map((op,i)=>[op,r.start+i+1]).filter(([[kind]])=>type==="all"||type===kind);
      const cost=total(selected.map(([[, ,a,b]])=>a[1]+(b?b[1]:0)));
      const title='<div class="row"><h3>'+label+" · "+fmt(selected.length)+"</h3>"+link(key,fmt(records[key].score))+"</div>";
      const html=selected.map(([[code,out,x,y],index])=>{
        const expr=y?x[1]+" + "+y[1]:String(x[1]);
        const label=name(out);
        const description=(code==="copy"?"Copy ":code==="mul"?"Multiply ":"Add ")+name(x)+(y?" and "+name(y):"")+" to get "+label+" in tier "+out[1];
        return '<div title="'+esc(description)+'"><span>'+fmt(index)+'</span><strong>'+esc(label)+'</strong><span>'+expr+' → '+out[1]+'</span><b>'+fmt(x[1]+(y?y[1]:0))+"</b></div>";
      }).join("");
      return title+'<div class="editList"><div><span>Step</span><span>Value</span><span>Tiers</span><span>Cost</span></div>'+html+'</div>'+minor("Shown read cost","<b>"+fmt(cost)+"</b>");
    }
    $("#editBefore").innerHTML=print(r.before,r.precursor,"Before");
    $("#editAfter").innerHTML=print(r.after,r.child,"After");
    $("#editGuide").textContent="Instruction numbers start at 1. Each arrow goes from the read tiers to the destination tier. Only reads cost points. "+(type==="copy"?"A and B use zero-based row and column indices.":"A single k identifies a product. Four hexadecimal digits identify the k values already added, with bit 0 for k = 0.");
    $("#editMethod").innerHTML="From "+link(r.parent,fmt(records[r.parent].score))+", the "+r.steps+"-step walk alone reached "+link(r.baseline,fmt(records[r.baseline].score))+". The recheck won "+(hit.phase==="edited"?"before tier changes":"after tier changes")+" at step "+hit.pass+". Seed "+r.seed+". "+(which?"This replay uses a previously successful seed.":"This was the first search to reach this cost.");
  }
  function editStudies(){
    if(!data.edits?.trials.length)return;
    const picker=$("#editTrial");
    picker.innerHTML=data.edits.trials.map((r,i)=>option(i,fmt(data.edits.programs[r.child].score)+(i?" · replay":" · discovery"))).join("");
    picker.onchange=editReplay;
    $("#editType").onchange=editReplay;
    editReplay();
    $("#earlyEdits").hidden=false;
  }
  const baseNames=["Baseline","Group","Copy","Group + copy","Price","Group + price","Copy + price","All three"];
  let factorRows,factorNames;
  function factorSet(){
    const row=factorRows[Number($("#factorSet").value)];
    $("#factorRuns").innerHTML=minor("Starting program",link(row.parent,fmt(row.cost)))+row.arms.map(([key,cost,steps,windows],i)=>
      minor(factorNames[i]+" · "+fmt(windows)+" windows",link(key,fmt(cost)))).join("");
    const hits=row.arms.map(([,cost,step],i)=>cost<row.cost?factorNames[i]+" at step "+step:"").filter(Boolean);
    $("#factorDetail").textContent="Seed "+row.seed+". "+(hits.length?"Wins from "+hits.join(", ") + ".":"All runs reached the step limit at the original score.");
  }
  function factorGroup(){
    const id=Number($("#factorParent").value);
    const group=factorRows.map((r,i)=>({...r,i})).filter(r=>id<0||r.parent===factorRows[id].parent);
    const pick=$("#factorSet"),prev=Number(pick.value||-1);
    const hits=group.filter(r=>r.arms.some(x=>x[1]<r.cost));
    const split=hits.filter(r=>r.arms.some(a=>a[1]!==r.arms[0][1]));
    $("#factorCount").textContent=fmt(group.length)+" matched sets · "+fmt(group.length*factorNames.length)+" results";
    const pooled=factorNames===baseNames&&$("#factorMode").value==="bits";
    const lines=(pooled?[1,2,4]:factorNames.map((_,i)=>i)).map(index=>{
      const pairs=[];
      for(const row of group){
        for(let i=0;i<factorNames.length;i++){
          if(pooled?(i&index)===0:i!==index)continue;
          pairs.push([row.arms[i][1],row.arms[pooled?i-index:0][1],row.cost]);
        }
      }
      const wins=pairs.filter(([score,,cost])=>score<cost).length;
      const better=pairs.filter(([score,ref])=>score<ref).length;
      const worse=pairs.filter(([score,ref])=>score>ref).length;
      return {name:factorNames[index],wins,better,worse,total:pairs.length};
    });
    let high=Math.max(1,...lines.map(x=>x.wins));
    $("#factorTable").innerHTML="<b>Options</b><b>Improved</b><b>Better</b><b>Worse</b>"+
      lines.map(({name,wins,better,worse},i)=>"<span>"+name+"</span>"+'<span class="priorityHit"><i style="width:'+100*wins/high+'%;background:'+(i===0&&!pooled?"var(--muted)":"var(--blue)")+'"></i><strong>'+fmt(wins)+'</strong></span><span>'+(i||pooled?fmt(better):"–")+"</span><span>"+(i||pooled?fmt(worse):"–")+"</span>").join("");
    $("#factorSummary").textContent=fmt(hits.length)+" sets improved the starting cost. The options led to different scores in "+fmt(split.length)+" sets. "+
      (pooled?"Each row compares "+fmt(lines[0].total)+" pairs with one option on and off. Improved counts wins over the start with that option on.":"Improved counts wins over the start. Better and worse compare each result with the baseline using the same seed.");
    pick.innerHTML=group.map(r=>option(r.i,"Set "+(r.i+1)+" · "+fmt(r.cost)+(hits.includes(r)?" ↓":""))).join("");
    pick.value=String(group.some(r=>r.i===prev)?prev:(split[0]||hits[0]||group[0]).i);
    factorSet();
  }
  function factors(){
    if(!data.factors?.length)return;
    $("#factorBatch").hidden=!data.ramps?.length;
    const select=$("#factorGroup");
    select.onchange=factors;
    const ramps=select.value==="ramps"&&data.ramps?.length;
    factorRows=ramps?data.ramps:data.factors;
    factorNames=ramps?["Baseline","Smooth","Best of six"]:baseNames;
    const starts=ramps?28:24;
    for(const id of ["#factorOverview","#factorDesign","#factorComparison"])$(id).hidden=!!ramps;
    for(const id of ["#rampOverview","#rampDesign"])$(id).hidden=!ramps;
    $("#factorMode").value="arms";
    $("#factorSet").innerHTML="";
    const pick=$("#factorParent");
    pick.innerHTML=option(-1,"All "+starts+" programs")+factorRows.slice(0,starts).map((r,i)=>option(i,fmt(r.cost)+(i%2?" · fewest copies":" · first"))).join("");
    pick.onchange=factorGroup;
    $("#factorMode").onchange=factorGroup;
    $("#factorSet").onchange=factorSet;
    factorGroup();
    $("#factors").hidden=false;
  }
  function rechecks(id,names,starts,ends=false){
    const rows=data[ends?"ends":id];
    if(!rows?.length)return;
    const early=id==="turns";
    const el=name=>$("#"+id+name);
    const probes=a=>early?total(a[2]):a[2];
    const phaseName=p=>early?({edited:"after the edit",priced:"after repricing",after:"after repairs"})[p]:(p==="priced"?"before repairs":"after repairs");
    function run(){
      const row=rows[Number(el("Set").value)],base=row.arms[0][1],detail=[];
      el("Runs").innerHTML=minor("Starting program",link(row.parent,fmt(row.cost)))+row.arms.map((arm,i)=>{
        const [key,cost,,hit]=arm;
        if(hit){
          const [step,phase,start,width]=hit;
          detail.push(names[i]+" saved "+fmt(base-cost)+" at step "+step+" "+phaseName(phase)+" on products "+fmt(start+1)+"–"+fmt(start+width)+".");
        }
        return minor(names[i]+(i?" · "+fmt(probes(arm))+" windows":""),link(key,fmt(cost)));
      }).join("");
      el("Detail").textContent="Seed "+row.seed+" · "+row.steps+" steps. "+(detail.length?detail.join(" "):"Every second pass retained the shared result.");
      if(early){
        const byPhase=[0,1,2].map(j=>total(row.arms.map(a=>a[2][j])));
        el("Phases").textContent="Across the four passes, "+fmt(byPhase[0])+" checks followed an edit, "+fmt(byPhase[1])+" followed repricing and "+fmt(byPhase[2])+" followed repairs.";
      }
    }
    function selectGroup(){
      const which=Number(el("Parent").value);
      const group=rows.map((r,i)=>({...r,i})).filter(r=>which<0||r.parent===rows[which].parent);
      const wins=group.filter(r=>r.arms.some(x=>x[1]<r.arms[0][1]));
      const hits=names.map((name,i)=>group.filter(r=>r.arms[i][1]<r.cost).length);
      const high=Math.max(1,...hits);
      el("Count").textContent=fmt(group.length)+" matched sets · "+fmt(group.length*names.length)+" results";
      el("Table").innerHTML="<b>Method</b><b>Improved</b><b>Extra</b><b>Windows</b>"+
        names.map((name,i)=>{
          const added=group.filter(r=>r.arms[i][1]<r.arms[0][1]).length;
          const count=total(group.map(r=>probes(r.arms[i])));
          return "<span>"+name+"</span>"+'<span class="priorityHit"><i style="width:'+100*hits[i]/high+'%;background:'+(i===0?"var(--muted)":"var(--blue)")+'"></i><strong>'+fmt(hits[i])+"</strong></span><span>"+(i?fmt(added):"–")+"</span><span>"+fmt(count)+"</span>";
        }).join("");
      el("Summary").textContent=fmt(wins.length)+" of "+fmt(group.length)+" sets had at least one extra win. The window count includes only the second pass.";
      const pick=el("Set");
      pick.innerHTML=group.map(r=>option(r.i,"Set "+(r.i+1)+" · "+fmt(r.cost)+(wins.includes(r)?" ↓":""))).join("");
      pick.value=String((wins[0]||group[0]).i);
      run();
    }
    const select=el("Parent");
    select.innerHTML=option(-1,"All "+starts+" programs")+rows.slice(0,starts).map((r,i)=>option(i,fmt(r.cost)+(ends?(i%2?" · fewest copies":" · first"):""))).join("");
    select.onchange=selectGroup;
    el("Set").onchange=run;
    selectGroup();
    el("").hidden=false;
  }
  function regionCase(){
    const row=runs()[Number($("#regionSet").value)];
    $("#regionDetail").innerHTML=minor("Starting program",link(row.parent,fmt(row.cost)))+
       row.arms.map((a,i)=>{
         const [lo,hi]=a.region;
         return '<div class="rankLine"><div><b>'+labels[i]+'</b> · '+range(a.region)+'</div>'+link(a.sha,fmt(a.score))+
           '<div class="extent"><i style="left:'+(100*lo/4096)+'%;width:'+(100*(hi-lo)/4096)+'%"></i></div></div>';
       }).join("");
    $("#regionInfo").textContent='Seed '+row.seed+'. The three runs checked '+row.arms.map(x=>fmt(x.windows)).join(' / ')+' windows respectively. Storage changes can extend beyond a target region.';
  }
  function regionParent(){
    const all=runs(),id=Number($("#regionParent").value);
    const group=all.map((r,i)=>({...r,i})).filter(r=>id<0||r.parent===all[id].parent);
    const n=group.length;
    const counts=labels.map((name,i)=>{
      const savings=group.map(r=>r.cost-r.arms[i].score);
      return {name,hits:savings.filter(x=>x>0).length,save:total(savings),windows:total(group.map(r=>r.arms[i].windows))};
    });
    const high=Math.max(1,...counts.map(c=>c.hits));
    $("#regionCount").textContent=fmt(n)+' matched sets';
    $("#regionTable").innerHTML='<b>Target</b><b>Improved</b><b>Saved</b><b>Windows</b>'+
      counts.map((c,i)=>'<span>'+c.name+'</span><span class="priorityHit"><i style="width:'+100*c.hits/high+'%;background:'+(i===0?"var(--blue)":"var(--muted)")+'"></i><strong>'+fmt(c.hits)+'</strong></span><span>'+fmt(c.save)+'</span><span>'+fmt(c.windows)+'</span>').join("");
    const delta=group.map(r=>r.arms[2].score-r.arms[0].score);
    const better=delta.filter(d=>d>0).length,worse=delta.filter(d=>d<0).length;
    $("#regionStats").textContent='Against the full sequence, targeting the final 768 gave '+better+' wins, '+(n-better-worse)+' ties and '+worse+' losses. The savings column adds up separate runs.';
    const pick=$("#regionSet");
    pick.innerHTML=group.map(r=>option(r.i,'Set '+(r.i+1)+' · '+fmt(r.cost)+(r.arms.some(x=>x.score<r.cost)?' ↓':''))).join("");
    const first=group.findIndex(r=>r.arms.some(x=>x.score<r.cost));
    pick.selectedIndex=Math.max(0,first);
    regionCase();
  }
  function regionBatch(){
    const fresh=Number($("#regionBatch").value)===1;
    const p=$("#regionParent");
    p.innerHTML=option(-1,"All 12 programs")+runs().slice(0,12).map((r,i)=>option(i,fmt(r.cost)+(fresh?(i%2===0?' · first':' · fewer copies'):''))).join("");
    $("#regionCaveat").textContent=(fresh?
      'Each of six newer costs has two starting programs, the first to reach that cost and the one with the fewest copies at selection time.':
      'Ten of the 14 wins from targeting the final 768 came from one starting program at 61,586.')+
      ' Each program has 16 seeds. Many programs share ancestors.';
    regionParent();
  }

  function repairCase(){
    const r=data.repairs[Number($("#repairPick").value)],s=r.summary;
    const a=s.outcomes[0],x=r.stats,stage=a.pricing.stages[0];
    $("#repairCount").textContent=fmt(total(data.repairs.map(v=>v.summary.controls)))+" control programs";
    $("#omissionTable").innerHTML='<b>Part removed</b><b>Wins kept</b><b>This run</b>'+omissions.map(([k,label])=>{
      const n=data.repairs.filter(v=>v.summary.omitted[k]<v.cost).length;
      const score=s.omitted[k];
      return '<span>'+label+'</span><span class="omittedCount"><span aria-hidden="true">'+[0,1,2,3,4,5].map(i=>'<i class="'+(i<n?'survived':'')+'"></i>').join('')+'</span>'+n+'/6</span><span class="'+(score<r.cost?'kept':'')+'">'+fmt(score)+'</span>';
    }).join("");
    $("#repairPrograms").innerHTML=minor("Starting program",link(r.parent,fmt(r.cost)))+minor("Winning program",link(r.child,fmt(s.score)));
    $("#repairInputs").textContent="Seed "+x.seed+". "+fmt(x.steps)+" steps, "+fmt(x.carried)+" equal-cost repairs retained and "+fmt(x.focused)+" follow-up windows checked.";
    $("#repairLocation").textContent="Isolated edit at products "+range(a.products);
    $("#repairDelta").innerHTML='<b>Read cost</b><b>Before</b><b>After</b><b>Change</b>'+["Copy","Multiply","Add","Output"].map((name,i)=>{
      const d=a.after[i]-a.before[i];
      return '<span>'+name+'</span><span>'+fmt(a.before[i])+'</span><span>'+fmt(a.after[i])+'</span><span class="'+(d<0?"kept":"")+'">'+(d>0?"+":"")+fmt(d)+'</span>';
    }).join("");
    $("#repairLocal").textContent="Only the winning edit at instructions "+range(a.region)+" is counted here. A wider search could already save "+stage.gain+" before the last mutation. Its limit of "+fmt(a.pricing.beam)+" states per layer was never reached.";
    $("#repairRecheck").innerHTML=x.seed===2252244?minor("Rechecked one step earlier",link(data.early,"61,578")):"";
  }
  function layerStep(){
    const n=Number($("#layerStep").value),beam=Number($("#layerLimit").value);
    const rows=data.layers.rows.filter(r=>r[0]===n&&r[2]===beam);
    const before=rows[0][3],after=rows[1]?.[3];
    const cell=(value)=>value==null?'<span>—</span>':'<span class="'+(value?"layerWin":"muted")+'">'+fmt(value)+'</span>';
    $("#layerTypes").innerHTML='<b>Products</b><b>'+(n?'Before':'Start')+'</b><b>After</b><b>Limited</b>'+
      before.map(([k,count,clipped,hits],i)=>'<span>'+k+'</span>'+cell(hits)+cell(after?.[i][3])+
        '<span>'+fmt(clipped+(after?.[i][2]||0))+' / '+fmt(count+(after?.[i][1]||0))+'</span>').join("");
    $("#layerDetail").textContent=rows.map(([stage,phase,,widths])=>{
      const w=widths.filter(x=>x[3]>0).map(x=>x[0]);
      const first=phase==='start'?'At the start':phase==='priced'?'Before repairs':'After repairs';
      return first+(w.length?', the narrowest win used '+w[0]+' products.':', no tested window won.');
    }).join(' ');
    $$("#layerTimeline button").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.pass)===n?"true":"false"));
  }
  function layerLimit(){
    const beam=Number($("#layerLimit").value),d=data.layers,select=$("#layerStep");
    const chosen=select.value===""?11:Number(select.value);
    const rows=d.rows.filter(r=>r[2]===beam);
    const steps=Array.from(new Set(rows.map(r=>r[0])));
    const label=i=>i===0?"Start":"Step "+i;
    select.innerHTML=steps.map(i=>option(i,label(i))).join("");
    select.value=String(steps.includes(chosen)?chosen:11);
    $("#layerTimeline").innerHTML=steps.map(n=>{
      const hits=total(rows.filter(r=>r[0]===n).flatMap(r=>r[3].map(x=>x[3])));
      return '<button data-pass="'+n+'" aria-label="'+label(n)+', '+hits+' successful windows" class="'+(hits?'activeStep':'')+'">'+n+'</button>';
    }).join("");
    $("#layerTimeline").onclick=e=>{
      const b=e.target.closest('button');
      if(!b)return;
      select.value=b.dataset.pass;
      layerStep();
    };
    const probes=total(rows.flatMap(r=>r[3].map(x=>x[1])));
    const wins=total(rows.flatMap(r=>r[3].map(x=>x[3])));
    $("#layerScope").textContent="Step 0 is the start. Green marks a step with a saving. "+fmt(probes)+" windows tested, "+fmt(wins)+" with a saving."+(beam===220?"":" The larger limit was tested only at the four steps shown and the start.");
    layerStep();
  }
  function layers(){
    const d=data.layers;
    if(!d)return;
    const [p,i,q,f]=d.programs;
    $("#layerPrograms").innerHTML=minor("Original start",link(p,"61,577"))+minor("Original endpoint",link(f,"61,577"))+minor("After step 11",link(i,"61,577"))+minor("After rechecking",link(q,"61,576"));
    $("#layerCount").textContent=fmt(total(d.rows.flatMap(r=>r[3].map(x=>x[1]))))+" probes · "+d.count+" distinct programs";
    $("#layerNote").textContent="In the winning edit, two new copies cost 6 weighted reads. Multiplications saved 9 and additions cost 2 more. Output reads stayed the same.";
    $("#layerLimit").onchange=layerLimit;
    $("#layerStep").onchange=layerStep;
    layerLimit();
    $("#layers").hidden=false;
  }
  return async function walkStudies(){
    if(!model?.walks||$("#evidence").hidden||data||pending)return;
    pending=true;
    try{
      const answer=await fetch("/api/walks",{signal:AbortSignal.timeout(9000)});
      if(!answer.ok)throw Error("No replay dataset");
      data=await answer.json();
      $("#regionBatchRow").hidden=data.batches.length<2;
      $("#regionBatch").onchange=regionBatch;
      $("#regionParent").onchange=regionParent;
      $("#regionSet").onchange=regionCase;
      regionBatch();
      $("#repairPick").innerHTML=data.repairs.map((r,i)=>option(i,fmt(r.cost)+" → "+fmt(r.summary.score))).join("");
      $("#repairPick").onchange=repairCase;
      repairCase();
      if($("#earlyEdits"))editStudies();
      if($("#layers"))layers();
      if($("#factors"))factors();
      if($("#rescan"))rechecks("rescan",["Walk only","Reuse score","Random","Change score","Before only","After only"],15);
      if($("#turns")){
        const select=$("#turnsGroup");
        $("#turnsBatch").hidden=!data.ends?.length;
        select.onchange=()=>{
          const ends=select.value==="ends"&&!!data.ends?.length;
          $("#turnsEnds").hidden=!ends;
          $("#turnsInitial").hidden=ends;
          if(ends)rechecks("turns",["Walk only","Brief changes","Random","Ends","Random ends"],32,true);
          else rechecks("turns",["Walk only","Brief changes","Random","Edit only","Ends only"],18);
        };
        select.onchange();
      }
      $("#regions").hidden=false;
      $("#repairs").hidden=false;
      evidenceMenu();
    }catch{data=null;$("#regions").hidden=true;$("#repairs").hidden=true;}
    finally{pending=false}
  };
})();
