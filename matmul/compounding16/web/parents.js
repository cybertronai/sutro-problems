"use strict";
const parentStudy=(()=>{
  let source,revision,pending=false,method=3;
  const names=["Most recent","Random","Fewest copies","New sequences"];
  const ideas=[
    "Take the newest programs in the archived group, working backwards from the cutoff.",
    "Draw programs at random without replacement, using a fixed seed.",
    "Take the smallest number of copy instructions first. Earlier programs win ties.",
    "At each step, pick the program with the most unseen groups of four consecutive products. Newer programs win ties."
  ];
  const selected=()=>source.find(x=>String(x.score)===$("#populationPick").value)||source[0];
  function progress(){
    const row=selected();
    const state=model.stats.find(a=>a.lane==="rust_parents_"+row.score);
    const count=Math.min(row.evaluations,(state?.total||0)-(state?.rejected||0));
    const status=$("#populationProgress"),out=$("#populationOutcome");
    if(!row.results){
      status.textContent=count?fmt(count)+" of "+fmt(row.evaluations)+" distinct runs verified. The comparison uses all 32 parents and four seeds per group.":"Waiting to test the full groups with four seeds each.";
      out.innerHTML="";
      return;
    }
    const r=row.results;
    status.textContent="Each rule received "+fmt(r.per_policy)+" trials on all 32 parents. The "+fmt(r.count)+" distinct runs include shared results when the same program and seed occur twice.";
    out.innerHTML='<div class="compare"><b>Group</b><b>Wins</b><b>Points saved</b>'+
      names.map((name,i)=>'<span>'+name+'</span><span>'+fmt(r.wins[i].reduce((x,y)=>x+y,0))+'</span><span>'+fmt(r.saved[i])+'</span>').join("")+'</div>';
  }
  function follows(){
    const row=selected();
    const field=(title,value)=>'<div class="minor"><span>'+title+'</span><b>'+value+'</b></div>';
    const joins=row.scans||[], copies=row.compact||[];
    $("#joinStudy").hidden=!joins.length;
    $("#copyStudy").hidden=!copies.length;
    function populate(element, labels, display){
      const select=$(element), labelsKey=labels.join("|");
      if(select.dataset.items!==labelsKey){
        select.replaceChildren(...labels.map((v,i)=>new Option(v,String(i))));
        select.dataset.items=labelsKey;
        select.value=String(labels.length-1);
      }
      select.onchange=()=>display(select.selectedIndex);
      display(select.selectedIndex);
    }
    const axes={none:"Equivalent states",i:"Rename rows",j:"Rename columns",k:"Rename inner indices"};
    if(joins.length)populate("#joinChoice",joins.map(x=>x.symmetry?axes[x.symmetry]:fmt(x.score)+(x.band?"–"+fmt(x.score+x.band):" only")+(x.tier?" · tiers 1 and "+x.tier:" · fixed")),i=>{
      const r=joins[i];
      $("#joinScope").textContent=r.symmetry?
        "Keep the products already computed and the tiers of unfinished sums. Match finished outputs by tier. Inputs awaiting their first read may trade storage.":
        "Switch at any instruction boundary where both programs hold the same values in the same tiers. A switch keeps the work already paid for and follows the other program from there.";
      $("#joinFacts").innerHTML=field("Programs",fmt(r.programs))+field("Boundaries",fmt(r.boundaries))+
        (r.symmetry?field("Shared cuts",fmt(r.shared_hits))+field("Cheaper prefixes",fmt(r.chain.changed)):
        r.tier ? field("Shared placements",fmt(r.common))+field("Cost decreases",fmt(r.chain.updates)) :
        field("Repeated signatures",fmt(r.shared))+field("With different costs",fmt(r.different_prefix)));
      $("#joinTitle").textContent="No path below "+fmt(r.score);
      const e=row.example;
      $("#joinExample").hidden=!e;
      if(e)$("#joinExample").innerHTML="In an earlier test, the best of eight programs cost "+fmt(e.score)+". One switch saved nothing. Combining seven sections from six programs reached "+link(e.winner.sha,fmt(e.winner.score))+".";
      $("#joinResult").textContent=r.symmetry?
        ({none:"The row, column and inner indices stay fixed.",i:"All 16 row labels may be permuted at a switch.",j:"All 16 column labels may be permuted at a switch.",k:"All 16 inner indices may be permuted at a switch."}[r.symmetry])+
        " Among programs costing "+fmt(r.score)+" to "+fmt(r.score+r.band)+", the search found cheaper ways to reach "+fmt(r.chain.changed)+" states. No continuation improved the complete program.":
        r.tier?
        "We let each value in tiers 1 and "+r.tier+" use either tier for its whole lifetime. At a switch the two programs have to agree on which value occupies tier 1, if any. The search lowered the cost of reaching a boundary "+fmt(r.chain.updates)+" times over "+r.chain.passes+" passes. No chain improved the finished program.":
        r.band?
        "Different starting programs sometimes pay different amounts to reach a shared state. The search took the cheapest prefix at each state and tried every continuation. Even repeated switches could not improve the total.":
        "Every prefix ending at the same state had the same cost. Switching programs at any number of these boundaries leaves the total unchanged.";
    });
    if(copies.length)populate("#compactChoice",copies.map(x=>fmt(x.copies)+" copies · "+x.sha.slice(0,8)),i=>{
      const r=copies[i],maximum=r.copies-r.minimum_copies_at_score;
      $("#copyFacts").innerHTML=field("Original program",link(r.sha,r.sha.slice(0,12)))+
        field("Copy instructions",fmt(r.copies))+field("Partial-sum copies",fmt(r.fixed_copies))+
        field("Lower bound at "+fmt(row.score),fmt(r.minimum_copies_at_score))+
        field("Capacity prices",fmt(r.prices));
      $("#copyTitle").textContent=maximum?"At most "+fmt(maximum)+" removable":"All "+fmt(r.copies)+" copies are necessary";
      $("#copyResult").textContent="Two independent checks put the minimum weighted score at "+fmt(r.energy_bound)+". At the current score of "+fmt(row.score)+", this schedule requires at least "+fmt(r.minimum_copies_at_score)+" copies. A one-point change in score outweighs all possible copy savings.";
      $("#copyTable").href="/compact/"+r.proof+".json";
    });
  }
  function draw(){
    const row=selected(),n=Number($("#populationN").value);
    const tiers=$("#populationMetric").value==="tiers";
    const metric=tiers?"new_tiers":"new_windows";
    const unit=tiers?"tier choices":"product sequences";
    const totals=row.panels.map(g=>g.parents.slice(0,n).reduce((a,p)=>a+p[metric],0));
    const scale=Math.max(...totals),group=row.panels[method],add=group.parents[n-1];
    $("#populationSize").textContent=fmt(row.programs)+" programs";
    $("#populationCount").textContent=n+" / "+row.size;
    $("#populationRule").textContent=tiers?
      "Count each combination of a product, its left input tier and its right input tier once.":
      "Count each sequence of four consecutive products once. Copies, additions and memory locations do not affect the count.";
    $$("#populationBars button").forEach((el,i)=>{
      el.querySelector("i").style.width=(100*totals[i]/scale)+"%";
      el.setAttribute("aria-pressed",String(method===i));
      el.querySelector("strong").textContent=fmt(totals[i]);
      el.setAttribute("aria-label",names[i]+", "+fmt(totals[i])+" "+unit);
    });
    $("#populationMethod").textContent=names[method];
    $("#populationDefinition").textContent=ideas[method];
    const field=(title,value)=>'<div class="minor"><span>'+title+'</span><b>'+value+'</b></div>';
    $("#populationInfo").innerHTML=field("Orders in the archive",fmt(row.orders))+
        field("Parent "+n,link(add.sha,add.sha.slice(0,12)))+
        field("Copies in this program",fmt(add.copies))+
        field("New "+unit,"+"+fmt(add[metric]))+
        field("Total "+unit,fmt(totals[method]));
    progress();
    follows();
  }
  function permutations(programs){
    const box=$("#permutations");
    box.hidden=!programs.length;
    if(box.hidden)return;
    const source=$("#permSource"), mode=$("#permMapMode"), board=$("#permMap"), pick=$("#permPair");
    const previous=source.value, selected=Number(board.dataset.cell);
    const pairs=[];
    for(let i=0;i<16;i++)for(let j=i+1;j<16;j++)pairs.push([i,j]);
    source.replaceChildren(...programs.map(r=>new Option(fmt(r.score)+" · "+r.sha.slice(0,8),r.sha)));
    if(programs.some(r=>r.sha===previous))source.value=previous;
    const pos=(a,b)=>pairs.findIndex(([i,j])=>i===a&&j===b);
    const money=(v,u)=>{
      if((Math.abs(v)*10000)%u===0)return new Intl.NumberFormat("en-US",{maximumFractionDigits:4}).format(v/u);
      const whole=Math.trunc(Math.abs(v)/u), remainder=Math.abs(v)%u;
      let a=remainder,b=u;
      while(b)[a,b]=[b,a%b];
      return (v<0?"-":"")+(whole?whole+" ":"")+(remainder/a)+"/"+(u/a);
    };
    let at=Number.isInteger(selected)?selected:0;
    let pair=Number(pick.value)||0;
    let record;
    const cells=Array.from({length:256},(_,c)=>{
      const b=document.createElement("button");
      b.type="button";b.value=String(c);
      b.onclick=()=>{at=c;redraw();};
      b.onkeydown=e=>{
        let next=at;
        if(e.key==="ArrowLeft")next=at%16?at-1:at;
        else if(e.key==="ArrowRight")next=at%16<15?at+1:at;
        else if(e.key==="ArrowUp")next=at>15?at-16:at;
        else if(e.key==="ArrowDown")next=at<240?at+16:at;
        else return;
        e.preventDefault();at=next;redraw();cells[at].focus({preventScroll:true});
      };
      return b;
    });
    const labels=[];
    for(let i=0;i<16;i++){
      for(let side of [0,1]){
        const n=document.createElement("span");
        n.textContent=String(i);
        n.setAttribute("aria-hidden","true");
        n.style.gridColumn=String(side?1:i+2);
        n.style.gridRow=String(side?i+2:1);
        labels.push(n);
      }
    }
    cells.forEach((b,c)=>{
      b.style.gridColumn=String(2+c%16);
      b.style.gridRow=String(2+Math.floor(c/16));
    });
    board.replaceChildren(...labels,...cells);
    function redraw(){
      const r=record,[a,b]=pairs[pair],i=Math.floor(at/16),j=at%16;
      const all=mode.value==="all";
      const grid=r.pairs.map(row=>all?row.filter(d=>d===0).length:row[pair]);
      const maximum=Math.max(...grid);
      const tied=r.pairs[at].filter(d=>d===0).length;
      const delta=r.pairs[at][pair];
      const first=r.first.find(([v,cell,k,d])=>cell===at&&k===a&&d===b);
      board.dataset.cell=String(at);
      labels.forEach((node,k)=>node.classList.toggle("marked",Math.floor(k/2)===(k%2?i:j)));
      cells.forEach((b,c)=>{
        b.style.setProperty("--heat",String(8+Math.round(87*grid[c]/(maximum||1)))+"%");
        b.setAttribute("aria-pressed",at===c?"true":"false");
        b.tabIndex=c===at?0:-1;
        b.title="C["+Math.floor(c/16)+","+c%16+"] · "+(all?grid[c]+" tied swaps":"cost increase ≥ "+money(grid[c],r.unit));
        b.setAttribute("aria-label",b.title);
      });
      $("#permScale span:first-child").textContent="0";
      $("#permScale span:last-child").textContent=all?maximum+" ties":"+"+money(maximum,r.unit);
      $("#permCell").textContent="Output C["+i+","+j+"]";
      $("#permScope").textContent=fmt(r.tied)+" of 30,720 swaps tied";
      $("#permFormula").textContent="A["+i+","+a+"] × B["+a+","+j+"]  ↔  A["+i+","+b+"] × B["+b+","+j+"]";
      pick.replaceChildren(...pairs.map(([x,y],id)=>new Option(x+" ↔ "+y+(r.pairs[at][id]===0?" · tied":""),String(id))));
      pick.value=String(pair);
      const field=(title,value)=>'<div class="minor"><span>'+title+'</span><b>'+value+'</b></div>';
      $("#permDelta").innerHTML=field("Ties at this output",tied+" / 120")+
        (first?field("Initial price change",money(first[0],r.firstUnit)):"")+
        field("Final price change",delta?"+"+money(delta,r.unit):"0")+
        field("Lower bound for this swap",fmt(r.score+Math.ceil(delta/r.unit)));
      $("#permMeaning").textContent=delta?
        "Swapping just these two terms raises the lower bound by "+money(delta,r.unit)+". The program score must be an integer.":
        "This swap ties under the final storage prices. Finding a schedule that fits every address could still cost more.";
      $("#permExplanation").textContent="Initially "+r.first.length+" swaps appeared cheaper. After repricing the shared slots, two Rust checks agreed on every cost. The bound also covers longer permutations.";
      $("#permLinks").innerHTML=link(r.sha,"Inspect "+fmt(r.score))+'<a class="outline" href="/permutation/'+r.proof+'.json" download>Prices ↓</a>';
      $("#permLimit").textContent="Every allowed combination costs at least "+fmt(r.score)+", matching the verified program. Each product stays in the slots assigned to its output. The check allows rerouting or deleting input copies at existing times, regrouping additions at their assigned outputs and transferring partial sums.";
      const wide=$("#wideStudy"),w=r.wider?.at(-1);
      wide.hidden=!w;
      if(w && wide.dataset.proof!==w.charge){
        wide.dataset.proof=w.charge;
        $("#wideTitle").textContent=w.radius===16?"All product orders within each output":"Up to "+w.radius+" moved reads per input";
        $("#wideBound").textContent="Verified lower bound  "+fmt(w.base);
        $("#wideScope").textContent=(w.radius===16?
          "Each output can permute all 16 products, independently of every other output.":
          "Each input can change "+w.radius+" of its 16 read times, including simultaneous changes across the two matrices.")+
          " Two Rust checks agreed on the cost limit for every input. The forward check considered all 256 candidate dates per input.";
        const result=(v,label)=>'<div><strong>'+v+'</strong><span>'+label+'</span></div>';
        $("#wideLower").innerHTML=result(fmt(w.base),"Original score")+result(w.slack?("−"+money(w.slack,w.unit)):"0","Maximum saving before rounding")+result(fmt(w.base),"Minimum integer cost");
        $("#wideResidual").textContent=(w.slack?fmt(w.inputs)+" inputs had a residual. Their total is "+fmt(w.slack)+" / "+fmt(w.unit)+" of a point. Every valid program has an integer score. ":"The assigned charges covered every input exactly. ")+
          "The proof keeps the output of each arithmetic slot fixed. New input copy times and exchanges between outputs remain open.";
        $("#wideLinks").replaceChildren(...(r.wider||[]).flatMap(x=>[["prices","Storage prices"],["charge","Read charges"],["checks","Check results"]].map(([key,title])=>{
          const file=document.createElement("a");
          file.className="outline";file.href="/permutation/"+x[key]+".json";file.download="";
          file.textContent=(r.wider.length>1?x.radius+" reads · ":"")+title+" ↓";
          return file;
        })));
      }
      const q=r.paired, study=$("#pairStudy");
      study.hidden=!q;
      if(q && study.dataset.sha!==r.sha){
        study.dataset.sha=r.sha;
        $("#pairBound").textContent="Lower bound  "+fmt(q.base/q.unit);
        $("#pairCoverage").textContent="The bound holds when all 512 inputs can each change two of their 16 read times. Two Rust solvers checked every pair of changes, one working forward through the program and one backward.";
        const count=(label,n)=>'<div><strong>'+fmt(n)+'</strong><span>'+label+'</span></div>';
        $("#pairCounts").innerHTML=count("Single changes",q.singles)+count("Two-read changes",q.checked)+count("Apparent savings",q.proposed)+count("Verified gains",0);
        $("#pairScope").textContent="Of "+fmt(q.tested)+" linked swaps, "+q.proposed+" looked cheaper until the solver accounted for competition for storage. The new prices cover all combinations of changes within the two-read limit. The map above uses the original one-read prices.";
        const file=(key,title)=>'<a class="outline" href="/permutation/'+key+'.json" download>'+title+' ↓</a>';
        $("#pairLinks").innerHTML=file(q.prices,"Storage prices")+file(q.charge,"Read charges")+file(q.checks,"Check results");
      }
    }
    function reset(){
      const [,c,k,l]=record.first[0];
      at=c;pair=pos(k,l);redraw();
    }
    function loadRecord(){record=programs.find(r=>r.sha===source.value)||programs[0];}
    source.onchange=()=>{loadRecord();reset();};
    pick.onchange=()=>{pair=Number(pick.value);redraw();};
    mode.onchange=redraw;
    $("#permReset").onclick=reset;
    loadRecord();
    if(previous===record.sha)redraw();else reset();
  }
  function bind(){
    const pick=$("#populationPick"),previous=pick.value;
    pick.innerHTML=source.map(row=>'<option value="'+row.score+'">'+fmt(row.score)+'</option>').join("");
    if(source.some(x=>String(x.score)===previous))pick.value=previous;
    pick.onchange=$("#populationMetric").onchange=$("#populationN").oninput=draw;
    const bars=$("#populationBars");
    bars.innerHTML=names.map((name,i)=>'<button type="button" value="'+i+'"><span>'+name+'</span><span class="parentBar"><i></i></span><strong></strong></button>').join("");
    bars.onclick=e=>{
      const button=e.target.closest("button");if(!button)return;
      method=Number(button.value);draw();
    };
    $("#parents").hidden=false;
    permutations(source.flatMap(g=>g.twists||[]));
    draw();
    evidenceMenu();
  }
  return async function parentStudy(){
    if(!model||!$("#parents")||$("#evidence").hidden||pending)return;
    const key=model.parent_revision;
    if(!key)return;
    if(revision===key){if(source?.length)progress();return}
    pending=true;
    try{
      const answer=await fetch("/api/parents",{signal:AbortSignal.timeout(9000)});
      if(!answer.ok)throw Error();
      const groups=await answer.json();
      if(groups.length){source=groups;bind();}
      else $("#parents").hidden=true;
      revision=key;
    }catch{
      if(!source?.length)$("#parents").hidden=true;
    }finally{pending=false}
  };
})();
