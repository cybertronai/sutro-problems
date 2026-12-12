/** Browser smoke tests against a running dashboard with the research archive. */
"use strict";
const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright-core");
const base = process.argv[2] || "http://127.0.0.1:8766";
const out = process.env.SUTRO16_SCREENSHOTS;
if (out) fs.mkdirSync(out,{ recursive:true });
async function smoke(browser, width){
  const page=await browser.newPage({viewport:{width,height:width>800?1000:875},colorScheme:"light"});
  const errors=[];
  page.on("pageerror",err=>errors.push(err.message));
  page.on("console",msg=>{if(msg.type()==="error")errors.push(msg.text())});
  page.setDefaultTimeout(7500);
  await page.goto(base);
  await page.waitForSelector("#state.ok");
  const check=async name=>{
    assert(await page.evaluate(()=>document.documentElement.scrollWidth <= window.innerWidth),name+" overflows at "+width);
    if(out && [320,390,1440].includes(width)) await page.screenshot({path:path.join(out,width+"-"+name+".png")});
  };
  assert.deepEqual(await page.evaluate(()=>[...document.querySelectorAll("[id]")].map(el=>el.id).filter((id,i,all)=>id && all.indexOf(id)!==i)),[]);
  await check("overview");
  if(await page.isVisible("#verificationLive")){
    const checks=await page.locator("#verificationLive [role=progressbar]").evaluateAll(nodes=>nodes.map(node=>[
      node.getAttribute("aria-valuenow"),node.getAttribute("aria-valuemax"),node.getAttribute("aria-label")]));
    assert(checks.length>0);
    for(const [done,total,label] of checks){
      assert(done!==null&&Number(done)>=0&&Number(done)<=Number(total)&&Number(total)>0);
      assert(label&&label!=="undefined");
    }
    await page.locator("#verificationLive").evaluate(node=>node.scrollIntoView({block:"center"}));
    await check("verification");
    await page.evaluate(()=>window.scrollTo(0,0));
  }
  if(await page.isVisible("#pricingLive")){
    await page.click("#pricingLive summary");
    assert(await page.locator("#activeRuns .runningTest").count()>0);
    await page.locator("#pricingLive").evaluate(node=>node.scrollIntoView({block:"center"}));
    await check("pricing");
    await page.click("#pricingLive summary");
    await page.evaluate(()=>window.scrollTo(0,0));
  }
  assert(await page.isVisible("#rustLive"));
  assert.equal(await page.locator(".activityBars i").count(),10);
  await page.click("#pause");
  if(await page.isVisible("#ties")){
    await page.click("#ties summary");
    await page.waitForSelector("#copyHist i");
    await page.locator("#ties").evaluate(n=>n.scrollIntoView({block:"center"}));
    assert.equal(await page.locator("#tieCompare button").count(),2);
    for(const choice of ["copy","mul","add","output","copies"]){
      await page.selectOption("#tieMetric",choice);
      const n=(await page.locator("#tieCompare strong").allTextContents()).map(s=>Number(s.replaceAll(",","")));
      assert(n[0]<=n[1]);
      assert.match(await page.getAttribute("#tieCompare a","href"),/^#path\/[a-f0-9]{64}$/);
    }
    if(await page.isVisible("#copyLimits")){
      const proof=await page.getAttribute("#copyLimitRows a","href");
      const content=await page.request.get(base+proof);
      assert.equal(content.status(),200);
      assert.equal(proof,"/compact/"+crypto.createHash("sha256").update(await content.body()).digest("hex")+".json");
      const c=await content.json();
      const label=await page.textContent("#copyLimitRows .copyLimit b");
      assert.equal(Number(label.replaceAll(",","")),c.result.minimum_copies_at_score);
    }
    await check("ties");
    await page.click("#ties summary");
    await page.evaluate(()=>window.scrollTo(0,0));
  }
  await page.click("#theme");
  await check("dark");
  await page.click("#theme");
  await page.click("#toggleAxis");
  for(const name of ["last","all","recent","near"]){
    await page.click('[data-mode="'+name+'"]');
    assert.equal(await page.getAttribute('[data-mode="'+name+'"]',"aria-pressed"),"true");
    if(name==="recent"){
      assert.match(await page.textContent("#axis"),/Last 12 records/);
      await check("recent");
    }
  }
  await page.click("#inspect");
  await page.waitForSelector("#detail code");
  const sha=await page.textContent("#detail code");
  const [download]=await Promise.all([page.waitForEvent("download"),page.click("#detail .primary")]);
  assert.equal(crypto.createHash("sha256").update(fs.readFileSync(await download.path())).digest("hex"),sha);
  assert.equal(await page.getAttribute('#detail a[target="_blank"]','href'),'#program/'+sha);
  if(width===1440){
    const deep=await browser.newPage();
    await deep.goto(base+'/#program/'+sha);
    await deep.waitForSelector("#detail code");
    assert.equal(await deep.textContent("#detail code"),sha);
    await deep.close();
  }
  await check("drawer");
  await page.click("#close");
  await page.click("nav a[href='#path']");
  await page.waitForSelector("#pathTable .compare");
  assert.equal(await page.textContent("#pathPair button:last-child"),await page.textContent("#best"));
  assert((await page.locator("#pathPlot svg").boundingBox()).height>150);
  await check("path");
  await page.click("#pathZoom");
  await page.click("#pathPrev");
  assert.equal(await page.isDisabled("#pathNext"),false);
  await page.click("#pathNext");
  if(await page.isEnabled("#pathRise")){
    await page.click("#pathRise");
    assert.match(await page.textContent("#pathTag"),/^\+/);
    await page.selectOption("#pathCompare","root");
    await page.click("#theme");
    await check("increase");
    if(await page.isVisible("#pathJump"))await page.click("#pathJump");
    await page.click("#theme");
  }
  await page.selectOption("#pathSource","fresh");
  await page.waitForFunction(()=>document.querySelector("#pathTable").textContent.includes("66,881"));
  await page.focus("#pathRange");
  await page.keyboard.press("Home");
  assert(await page.isDisabled("#pathPrev"));
  assert.equal(await page.textContent("#pathPair button"),"66,881");
  const root=await page.getAttribute("#pathPair button","data-open");
  await page.evaluate(id=>location.hash="#path/"+id,root);
  await page.waitForFunction(()=>document.querySelector("#pathRange").disabled);
  assert.equal(await page.textContent("#pathStep"),"Step 0 of 0");
  await page.selectOption("#pathSource","best");
  await page.waitForFunction(()=>!document.querySelector("#pathRange").disabled);
  await page.click("#matrixNav");
  await page.waitForSelector("#heatmap .tile");
  assert.equal(await page.locator("#heatmap .tile").count(),256);
  assert.equal(await page.locator("#perTerm button").count(),16);
  assert.equal(await page.textContent("#mapTotal b"),await page.textContent("#best"));
  await check("map");
  await page.click('[data-cell="114"]');
  assert.equal(await page.textContent("#mapKey"),"C[7, 2]");
  await page.keyboard.press("ArrowRight");
  assert.equal(await page.textContent("#mapKey"),"C[7, 3]");
  await page.click('[data-term="7"]');
  assert.match(await page.textContent("#mapTerm"),/A\[7, 7\] × B\[7, 3\]/);
  await page.click('[data-delta="no"]');
  await page.click('[data-map="A"]');
  await check("inputs");
  await page.click('[data-map="B"]');
  await page.click('[data-cell="37"]');
  assert.equal(await page.textContent("#mapKey"),"B[2, 5]");
  await page.click("#theme");
  await check("map-dark");
  await page.click("#theme");
  await page.selectOption("#mapSource",{index:1});
  await page.waitForFunction(()=>document.querySelector("#mapProgram").textContent.includes("62,036"));
  await page.click('[data-map="C"]');
  assert.equal(await page.textContent("#mapTotal b"),"62,036");
  await page.click("nav a[href='#overview']");
  if(!(await page.locator('[data-lane="boundary"]').count()))await page.click('#moreLanes');
  await page.click('[data-lane="boundary"]');
  await page.waitForSelector("#history tr[data-open]");
  assert.equal(await page.inputValue("#byLane"),"boundary");
  const first=await page.getAttribute("#history tr[data-open]","data-open");
  await page.click("#older");
  await page.waitForFunction(()=>document.querySelector("#meta").textContent.startsWith("31–"));
  assert.notEqual(await page.getAttribute("#history tr[data-open]","data-open"),first);
  await check("history");
  await page.click("#newer");
  await page.selectOption("#byLane","");
  await page.selectOption("#byState","record");
  await page.waitForFunction(()=>document.querySelector("#history .rec")?.textContent==="New best");
  await page.fill("#query",sha.slice(0,20));
  await page.waitForFunction(key=>document.querySelectorAll("#history tbody tr").length===1 && document.querySelector("#history tr[data-open]")?.dataset.open===key,sha);
  await page.click("#history tr[data-open] button");
  await page.waitForSelector("#detail code");
  await page.click("#close");
  await page.click("nav a[href='#layouts']");
  await page.waitForSelector("#layoutScore button");
  assert.equal(await page.textContent("#layoutScore button"),"63,335");
  assert.equal(await page.locator("#layoutShape div").count(),6);
  assert.equal(await page.locator("#layoutRows button[aria-pressed]").count(),6);
  await check("layouts");
  if(await page.isVisible("#layoutTrials")){
    await page.click("#comparisonLink");
    await page.waitForFunction(()=>location.hash==="#layouts/trials" && document.querySelector("#layoutTrials").getBoundingClientRect().top<280);
    const numbers=page.locator("#trialLeaders button");
    if(await page.locator("#trialPhases [data-trial='3720']").count()){
      await page.click("#trialPhases [data-trial='3720']");
      assert.deepEqual(await numbers.allTextContents(),["61,705","61,741"]);
      assert.match(await page.textContent("#trialDifference"),/leads by 36/);
      if(await page.isVisible("#trialNow")){
        assert.equal(await page.locator("#trialNow progress").count(),2);
        await page.locator("#trialNow").evaluate(n=>n.scrollIntoView({block:"center"}));
        await check("layout-progress");
      }
    }
    if(await page.locator("#trialPhases [data-trial='1735']").count()){
      await page.click("#trialPhases [data-trial='1735']");
      assert.deepEqual(await numbers.allTextContents(),["61,720","61,757"]);
      assert.match(await page.textContent("#trialDifference"),/leads by 37/);
      await check("trajectory-d");
    }
    if(await page.locator("#trialPhases [data-trial='1250']").count()){
      await page.click("#trialPhases [data-trial='1250']");
      assert.deepEqual(await numbers.allTextContents(),["61,796","61,834"]);
      assert.match(await page.textContent("#trialDifference"),/leads by 38/);
      await check("trajectory-c");
    }
    await page.click("#trialPhases [data-trial='740']");
    assert.deepEqual(await numbers.allTextContents(),["61,816","61,847"]);
    assert.match(await page.textContent("#trialDifference"),/leads by 31/);
    await check("trajectory");
    await page.click("#trialPhases [data-trial='320']");
    assert.deepEqual(await numbers.allTextContents(),["62,616","62,685"]);
    await page.fill("#trialCursor","0");
    assert.deepEqual(await numbers.allTextContents(),["63,335","63,414"]);
    await numbers.first().click();
    await page.waitForSelector("#detail code");
    assert.match(await page.textContent("#detail code"),/^57e91aa7/);
    await page.keyboard.press("Escape");
    await page.click("nav a[href='#layouts']");
  }
  await page.fill("#layoutCursor","3");
  assert.equal(await page.textContent("#layoutScore button"),"64,049");
  await page.click("#layoutRows [data-example='0'] button[aria-pressed]");
  assert.equal(await page.textContent("#layoutScore button"),"64,014");
  await page.click("#layoutScore button");
  await page.waitForSelector("#detail code");
  assert.match(await page.textContent("#detail code"),/^b2b3a226b4/);
  await page.keyboard.press("Escape");
  await page.click("#layoutLength [data-length='3']");
  await page.selectOption("#layoutGroup","walksA");
  await page.click("#layoutNext");
  assert.equal(await page.textContent("#layoutCount"),"11–20 of 350");
  await page.click("#layoutPrev");
  await page.click("#theme");
  await page.evaluate(()=>window.scrollTo(0,0));
  await check("layouts-dark");
  await page.click("#theme");
  await page.click("nav a[href='#evidence']");
  await page.waitForSelector("#pairs button");
  assert.equal(await page.locator("#witnessTable button").count(),6);
  assert.equal(await page.locator("#timingTable .good").count(),7);
  if((await page.evaluate(()=>model?.parent_revision))&&await page.evaluate(async()=>(await (await fetch("/api/parents")).json()).length)){
    await page.waitForSelector("#parents");
    if(await page.isVisible("#permutations")){
      assert.equal(await page.locator("#permMap button").count(),256);
      assert.equal(await page.locator("#permMap>span.marked").count(),2);
      assert.equal(await page.locator("#permPair option").count(),120);
      const opts=await page.locator("#permSource option").allTextContents();
      if(opts[0].includes("7347543d")){
        await page.click("#permReset");
        assert.match(await page.textContent("#permCell"),/4,4/);
        assert.match(await page.textContent("#permScope"),/973 of 30,720/);
        assert.match(await page.textContent("#permDelta"),/-4\.5.*change0.*61,572/);
        const price=await page.request.get(await page.evaluate(()=>document.querySelector("#permLinks a").href));
        assert.equal(price.status(),200);
        assert.match((await price.json()).ir_sha256,/^7347543d/);
        assert.ok(await page.isVisible("#wideStudy"));
        assert.match(await page.textContent("#wideBound"),/61,572/);
        assert.match(await page.textContent("#wideLinks"),/Read charges/);
        const summary=await page.request.get(await page.evaluate(()=>document.querySelector("#wideLinks a:last-child").href));
        assert.equal(summary.status(),200);
        const summaries=await summary.json();
        assert.equal(summaries.forward.change,summaries.reverse.change);
        assert.equal(summaries.forward.roots,512);
        assert.equal(summaries.reverse.clipped,0);
        assert.ok(await page.isVisible("#pairStudy"));
        assert.match(await page.textContent("#pairBound"), /61,572/);
        assert.match(await page.textContent("#pairCounts"), /13,824,000/);
        assert.match(await page.textContent("#pairScope"), /15,091,200/);
        const files=await page.locator("#pairLinks a").evaluateAll(nodes=>nodes.map(el=>el.href));
        assert.equal(files.length,3);
        for(const [which,url] of files.entries()){
          const evidence=await page.request.get(url);
          assert.equal(evidence.status(),200);
          const data=await evidence.json();
          if(which===0)assert.match(data.ir_sha256,/^7347543d/);
          if(which===1)assert.equal(data.alpha.length,65536);
          if(which===2)assert.equal(data.forward.paired.checked,13824000);
        }
        await page.locator("#permMap button[aria-pressed=true]").press("ArrowRight");
        assert.match(await page.textContent("#permCell"),/4,5/);
        await page.click("#permMap button[value='255']");
        assert.match(await page.textContent("#permCell"),/15,15/);
        await page.selectOption("#permPair","119");
        assert.match(await page.textContent("#permFormula"),/15,14.*14,15.*15,15/);
        await page.selectOption("#permMapMode","one");
        assert.match(await page.textContent("#permScale"),/\+/);
        if(opts.length>1){
          await page.selectOption("#permSource",{index:1});
          assert.match(await page.textContent("#permScope"),/1,045/);
          assert.ok(!await page.isVisible("#pairStudy"));
          assert.ok(!await page.isVisible("#wideStudy"));
          await page.selectOption("#permSource",{index:0});
        }
        await page.selectOption("#permMapMode","all");
        await page.locator("#permMap").evaluate(n=>n.scrollIntoView({block:"center"}));
        await check("permutations");
        await page.locator("#pairStudy").evaluate(n=>n.scrollIntoView({block:"center"}));
        await check("paired");
        await page.locator("#wideStudy").evaluate(n=>n.scrollIntoView({block:"center"}));
        await check("wider");
      }
    }

    await page.selectOption("#populationPick","61572");
    const bars=page.locator("#populationBars strong");
    await page.fill("#populationN","32");
    assert.deepEqual(await bars.allTextContents(),["69,638","76,529","23,949","109,868"]);
    await page.locator("#populationBars").evaluate(n=>n.scrollIntoView({block:"center"}));
    await check("parents");
    if(await page.isVisible("#joinStudy")){
      await page.click("#joinStudy summary");
      await page.selectOption("#joinChoice","1");
      assert.match(await page.textContent("#joinFacts"),/34,734.*366,023,628.*55,030/);
      await page.selectOption("#joinChoice","0");
      assert.match(await page.textContent("#joinFacts"),/13,946.*147,038,161.*4,611,370.*costs0/);
      await page.selectOption("#joinChoice","2");
      assert.match(await page.textContent("#joinFacts"),/34,734.*54,855,881.*3,913,540/);
      assert.match(await page.textContent("#joinResult"),/1 and 2.*4 passes/);
      if(await page.isVisible("#joinExample")) {
        assert.match(await page.textContent("#joinExample button"),/61,831/);
        assert.match(await page.getAttribute("#joinExample button","data-open"),/^1b7a84573477a9f3/);
      }
      await page.locator("#joinStudy").evaluate(n=>n.scrollIntoView({block:"center"}));
      await check("parents-joins");
      await page.selectOption("#joinChoice", {label:"Rename rows"});
      assert.match(await page.textContent("#joinFacts"),/60,779.*639,523,959.*100,357,214.*3,188/);
      assert.match(await page.textContent("#joinResult"),/16 row labels/);
      await page.locator("#joinStudy").evaluate(n=>n.scrollIntoView({block:"center"}));
      await check("parents-axis");
      await page.selectOption("#joinChoice", {label:"Rename inner indices"});
      assert.match(await page.textContent("#joinFacts"),/100,348,111.*3,184/);
      await page.click("#joinStudy summary");
    }
    if(await page.isVisible("#copyStudy")){
      await page.click("#copyStudy summary");
      const compact=await page.locator("#compactChoice option").allTextContents();
      const index=compact.findIndex(x=>x.includes("c10b8388"));
      if(index!==-1){
        await page.selectOption("#compactChoice",String(index));
        assert.match(await page.textContent("#copyFacts"),/2,505.*61,572.*2,505/);
        const price=await page.request.get(await page.evaluate(()=>document.querySelector("#copyTable").href));
        assert.equal((await price.json()).result.minimum_copies_at_score,2505);
        assert.equal(await page.getAttribute("#copyTable","href"),"/compact/"+crypto.createHash("sha256").update(await price.body()).digest("hex")+".json");
      }
      await page.locator("#copyStudy").evaluate(n=>n.scrollIntoView({block:"center"}));
      await check("parents-copies");
      await page.click("#copyStudy summary");
    }
    if(await page.locator("#populationOutcome .compare").count()){
      assert.match(await page.textContent("#populationOutcome"),/Most recent00Random00Fewest copies00New sequences00/);
    }
    await page.click("#populationBars button[value='2']");
    await page.fill("#populationN","1");
    assert.deepEqual(await bars.allTextContents(),Array(4).fill("4,093"));
    await page.selectOption("#populationMetric","tiers");
    assert.deepEqual(await bars.allTextContents(),Array(4).fill("4,096"));
    await page.fill("#populationN","32");
    assert.match(await page.textContent("#populationInfo"),/5,930/);
    await page.selectOption("#populationPick","61586");
    assert.match(await page.textContent("#populationInfo"),/10,238/);
    await page.locator("#populationInfo").evaluate(n=>n.scrollIntoView({block:"center"}));
    if(await page.locator("#populationOutcome .compare").count()){
      assert.match(await page.textContent("#populationOutcome"),/Most recent2121Random2424Fewest copies2525New sequences2525/);
    }
    await check("parents-tier");
  }
  if(await page.isVisible("#twistBench")){
    await page.click("#twistBench summary");
    assert.equal(await page.locator("#twistCompare meter").count(),4);
    assert.match(await page.textContent("#twistCopy"),/2\.02×/);
    await page.selectOption("#twistPick","cpu");
    assert.match(await page.textContent("#twistCopy"),/1\.95×/);
    await page.selectOption("#twistPick","rate");
    assert.match(await page.textContent("#twistCopy"),/moves\/s/);
    await page.locator("#twistCompare").evaluate(n=>n.scrollIntoView({block:"center"}));
    await check("twist-speed");
    await page.click("#twistBench summary");
  }
  if(await page.isVisible("#nativeBench")){
    await page.click("#nativeBench summary");
    assert.equal(await page.locator("#nativePick option").count(),13);
    assert.equal(await page.locator("#nativeTable strong").count(),3);
    assert.match(await page.textContent("#nativeNote"),/7,866/);
    await page.selectOption("#nativePick","10");
    assert.match(await page.textContent("#nativeNote"),/21707242/);
    await page.locator("#nativeTable").evaluate(n=>n.scrollIntoView({block:"center"}));
    await check("native");
    await page.click("#nativeBench summary");
  }
  await page.click("#scaling summary");
  assert.equal(await page.locator("#scaleTable .compare strong").first().textContent(),"8.67×");
  await page.locator("#scaleTable").evaluate(n=>n.scrollIntoView({block:"center"}));
  await check("scaling");
  await page.click("#scaling summary");
  assert.equal(await page.locator("#policyRun button").count(),4);
  const firstGroup=await page.textContent("#policyParent");
  await page.click("#nextGroup");
  assert.notEqual(await page.textContent("#policyParent"),firstGroup);
  await page.click("#prevGroup");
  assert.equal(await page.textContent("#policyParent"),firstGroup);
  await check("policies");
  if(await page.locator("#evidenceJump").count()){
    await page.selectOption("#evidenceJump","exactStudy");
    await page.waitForFunction(()=>location.hash==="#evidence/exactStudy"&&document.querySelector("#exactStudy").getBoundingClientRect().top<140);
    assert(await page.isVisible("#exactCheck"));
    await page.selectOption("#evidenceJump","policies");
    await page.waitForFunction(()=>document.querySelector("#policies").getBoundingClientRect().top<160);
  }
  await page.waitForSelector("#layers");
  if(await page.isVisible("#earlyEdits")){
    await page.selectOption("#evidenceJump","earlyEdits");
    await page.waitForFunction(()=>location.hash==="#evidence/earlyEdits"&&document.querySelector("#earlyEdits").getBoundingClientRect().top<140);
    assert.deepEqual(await page.locator("#editExpenses b").allTextContents(),["−1","−3","+3","0","−1"]);
    assert.equal(await page.locator("#editBefore .editList strong").count(),7);
    assert.equal(await page.locator("#editAfter .editList strong").count(),6);
    await check("early-copies");
    await page.selectOption("#editType","mul");
    assert.equal(await page.locator("#editBefore .editList strong").count(),13);
    await page.selectOption("#editTrial","1");
    assert.match(await page.textContent("#editFinding"),/B\[5,14\]/);
    await check("early-products");
    await page.selectOption("#editType","all");
    await page.selectOption("#editTrial","2");
    assert.equal(await page.locator("#editAfter .editList strong").count(),29);
    assert.match(await page.textContent("#editMethod"),/after tier changes/);
    await check("early-full");
  }
  await page.selectOption("#evidenceJump","layers");
  await page.waitForFunction(()=>location.hash==="#evidence/layers"&&document.querySelector("#layers").getBoundingClientRect().top<140);
  assert.equal(await page.locator("#layerTimeline button").count(),22);
  assert.equal(await page.locator("#layerStep").inputValue(),"11");
  assert.match(await page.textContent("#layerDetail"),/narrowest win used 12 products/);
  assert.match(await page.textContent("#layerCount"),/12,411/);
  await check("layers");
  await page.click('#layerTimeline button[data-pass="15"]');
  assert.match(await page.textContent("#layerDetail"),/narrowest win used 8 products/);
  await page.selectOption("#layerLimit","16384");
  assert.equal(await page.locator("#layerTimeline button").count(),5);
  assert.equal(await page.locator("#layerStep").inputValue(),"11");
  assert.match(await page.textContent("#layerDetail"),/narrowest win used 11 products/);
  await page.selectOption("#layerStep","21");
  assert.match(await page.textContent("#layerDetail"),/narrowest win used 12 products/);
  await page.selectOption("#layerLimit","220");
  if(await page.isVisible("#factors")){
    await page.selectOption("#evidenceJump","factors");
    await page.waitForFunction(()=>location.hash==="#evidence/factors"&&document.querySelector("#factors").getBoundingClientRect().top<140);
    assert.equal(await page.locator("#factorTable strong").count(),8);
    assert.equal(await page.locator("#factorSet option").count(),288);
    assert.match(await page.textContent("#factorCount"),/2,304 results/);
    await check("factors");
    await page.selectOption("#factorParent","23");
    assert.equal(await page.locator("#factorSet option").count(),12);
    assert.equal(await page.locator("#factorRuns button").count(),9);
    await page.selectOption("#factorMode","bits");
    assert.equal(await page.locator("#factorTable strong").count(),3);
    assert.match(await page.textContent("#factorSummary"),/48 pairs/);
    await page.selectOption("#factorSet","287");
    assert.match(await page.textContent("#factorDetail"),/Seed 231802342/);
    await check("factor-by-option");
    if(await page.isVisible("#factorBatch")){
      await page.selectOption("#factorGroup","ramps");
      assert.equal(await page.locator("#factorTable strong").count(),3);
      assert.equal(await page.locator("#factorSet option").count(),392);
      assert.match(await page.textContent("#factorCount"),/1,176 results/);
      assert.equal(await page.isVisible("#factorComparison"),false);
      await page.selectOption("#factorParent","27");
      assert.equal(await page.locator("#factorSet option").count(),14);
      assert.equal(await page.locator("#factorRuns button").count(),4);
      await page.selectOption("#factorSet","391");
      assert.match(await page.textContent("#factorDetail"),/Seed 765061422/);
      await check("rampStudy");
      await page.selectOption("#factorGroup","factors");
      assert.equal(await page.locator("#factorTable strong").count(),8);
    }
  }
  if(await page.isVisible("#turns")){
    await page.selectOption("#evidenceJump","turns");
    await page.waitForFunction(()=>location.hash==="#evidence/turns"&&document.querySelector("#turns").getBoundingClientRect().top<140);
    assert.deepEqual(await page.locator("#turnsTable strong").allTextContents(),["3","3","3","3","4"]);
    assert.equal(await page.locator("#turnsSet option").count(),252);
    assert.match(await page.textContent("#turnsDetail"),/step 8 after the edit on products 3,646–3,658/);
    await check("turns");
    await page.selectOption("#turnsParent","5");
    assert.equal(await page.locator("#turnsSet option").count(),14);
    assert.equal(await page.locator("#turnsRuns button").count(),6);
    await page.selectOption("#turnsSet","5");
    assert.match(await page.textContent("#turnsPhases"),/checks followed an edit/);
    assert.match(await page.textContent("#turnsDetail"),/Seed 336531384/);
    await check("turns-pick");
    if(await page.isVisible("#turnsBatch")){
      await page.selectOption("#turnsGroup","ends");
      assert.equal(await page.locator("#turnsSet option").count(),640);
      assert.equal(await page.locator("#turnsParent option").count(),33);
      assert.equal(await page.locator("#turnsTable strong").count(),5);
      assert.match(await page.textContent("#turnsCount"),/3,200 results/);
      await page.selectOption("#turnsParent","31");
      assert.equal(await page.locator("#turnsSet option").count(),20);
      await page.selectOption("#turnsSet","639");
      assert.match(await page.textContent("#turnsDetail"),/Seed 610266286/);
      await check("turns-ends");
      await page.selectOption("#turnsGroup","turns");
    }
  }
  if(await page.isVisible("#rescan")){
    await page.selectOption("#evidenceJump","rescan");
    await page.waitForFunction(()=>location.hash==="#evidence/rescan"&&document.querySelector("#rescan").getBoundingClientRect().top<140);
    assert.deepEqual(await page.locator("#rescanTable strong").allTextContents(),["8","9","10","9","9","9"]);
    assert.equal(await page.locator("#rescanSet option").count(),300);
    assert.match(await page.textContent("#rescanDetail"),/step 13 after repairs/);
    await check("rescan");
    await page.selectOption("#rescanParent","8");
    assert.equal(await page.locator("#rescanSet option").count(),20);
    assert.equal(await page.locator("#rescanRuns button").count(),7);
    await page.selectOption("#rescanParent","-1");
    await page.selectOption("#rescanSet","278");
    assert.match(await page.textContent("#rescanDetail"),/step 16 after repairs/);
  }
  await page.waitForSelector("#regions");
  await page.selectOption("#evidenceJump","regions");
  await page.waitForFunction(()=>location.hash==="#evidence/regions"&&document.querySelector("#regions").getBoundingClientRect().top<140);
  assert.equal(await page.locator("#regionSet option").count(),192);
  assert.deepEqual(await page.locator("#regionTable strong").allTextContents(),["14","0","9"]);
  assert.equal(await page.locator("#regionDetail button").count(),4);
  await check("regions");
  await page.selectOption("#regionParent","8");
  assert.equal(await page.locator("#regionSet option").count(),16);
  assert.deepEqual(await page.locator("#regionTable strong").allTextContents(),["10","0","8"]);
  await page.selectOption("#regionSet","8");
  assert.match(await page.textContent("#regionInfo"),/62786328/);
  if(await page.isVisible("#regionBatchRow")){
    await page.selectOption("#regionBatch","1");
    assert.equal(await page.locator("#regionSet option").count(),192);
    assert.deepEqual(await page.locator("#regionTable strong").allTextContents(),["4","1","1"]);
    await check("regions-fresh");
    await page.selectOption("#regionBatch","0");
  }
  await page.selectOption("#regionParent","-1");
  await page.selectOption("#evidenceJump","repairs");
  await page.waitForFunction(()=>location.hash==="#evidence/repairs"&&document.querySelector("#repairs").getBoundingClientRect().top<140);
  assert.equal(await page.locator("#repairPick option").count(),6);
  assert.deepEqual(await page.locator("#repairPrograms button").allTextContents(),["61,579","61,578"]);
  assert.equal(await page.locator("#repairRecheck button").count(),1);
  assert.equal(await page.locator("#omissionTable .omittedCount").first().textContent(),"0/6");
  assert.match(await page.textContent("#repairLocation"),/3,967–3,976/);
  assert.match(await page.textContent("#repairCount"),/93/);
  await check("repairs");
  await page.selectOption("#repairPick","3");
  assert.match(await page.textContent("#repairLocation"),/3,645–3,654/);
  assert.equal(await page.locator("#repairRecheck button").count(),0);
  await page.click("#theme");
  await page.locator("#repairs").evaluate(el=>el.scrollIntoView());
  await check("repairs-dark");
  await page.click("#theme");
  if(await page.isVisible("#priority")){
    await page.selectOption("#evidenceJump","priority");
    await page.waitForFunction(()=>location.hash==="#evidence/priority"&&document.querySelector("#priority").getBoundingClientRect().top<140);
    assert.equal(await page.locator("#priorityCase option").count(),232);
    assert.deepEqual(await page.locator("#priorityTable strong").allTextContents(),["19","7","4"]);
    await check("priority");
    await page.selectOption("#priorityBatch","0");
    assert.equal(await page.locator("#priorityCase option").count(),116);
    assert.deepEqual(await page.locator("#priorityTable strong").allTextContents(),["10","4","2"]);
    assert.deepEqual(await page.locator("#priorityRun button").allTextContents(),["61,604","61,603","61,604","61,604"]);
    await page.locator("#theme").evaluate(btn=>btn.click());
    await page.waitForFunction(()=>document.querySelector("#priority").getBoundingClientRect().top<140);
    await check("priority-dark");
    await page.click("#theme");
    await page.selectOption("#priorityCase","0");
    assert.match(await page.textContent("#priorityInfo"),/84450326/);
    await page.selectOption("#priorityBatch","1");
    assert.equal(await page.locator("#priorityCase option").count(),232);
  }
  if(await page.isVisible("#focusStudy")){
    assert.equal(await page.locator("#focusResult button").count(),4);
    if(await page.locator("#focusCase option").count()>1){
      const original=await page.textContent("#focusSeed");
      await page.selectOption("#focusCase",{index:1});
      assert.notEqual(await page.textContent("#focusSeed"),original);
    }
    await page.locator("#focusStudy").evaluate(node=>node.scrollIntoView({block:"center"}));
    await check("focus");
  }
  if(await page.isVisible("#copyPairs")){
    assert.equal(await page.locator("#copyChoice button").count(),5);
    assert.deepEqual(await page.locator("#copyPairStats .compare button").allTextContents(),["61,631","61,638"]);
    const [download]=await Promise.all([page.waitForEvent("download"),page.locator("#copyPairStats a").first().click()]);
    const bytes=fs.readFileSync(await download.path());
    assert.equal(await page.locator("#copyPairStats a").first().getAttribute("href"),"/study/"+crypto.createHash("sha256").update(bytes).digest("hex")+".json");
    assert.equal(JSON.parse(bytes).input_trees.sites.length,1260);
    await page.locator("#copyChoice button").nth(3).click();
    assert.deepEqual(await page.locator("#copyPairStats .compare button").allTextContents(),["61,628","61,629"]);
    assert.equal(await page.locator("#copyChoice button[aria-pressed=true]").count(),1);
    await page.locator("#copyPairs").evaluate(node=>node.scrollIntoView({block:"center"}));
    await check("placement");
  }
  if(await page.isVisible("#treeStudy")){
    assert(await page.locator("#treeCase option").count()>=8);
    assert.deepEqual(await page.locator("#treeOutcome button").allTextContents(),["61,644","61,642"]);
    assert.equal(await page.textContent("#treeDelta"),"2 saved");
    const [proof]=await Promise.all([page.waitForEvent("download"),page.click("#treeOutcome a")]);
    const contents=fs.readFileSync(await proof.path());
    assert.equal(await page.getAttribute("#treeOutcome a","href"),"/study/"+crypto.createHash("sha256").update(contents).digest("hex")+".json");
    assert.equal(JSON.parse(contents).input_trees.sites.length,1024);
    await page.locator("#treeStudy").evaluate(node=>node.scrollIntoView({block:"center"}));
    await check("timing");
    await page.selectOption("#treeCase","5");
    assert.match(await page.textContent("#treeDetail"),/rounds up/);
  }
  if(await page.isVisible("#placementGrid")){
    await page.selectOption("#evidenceJump","placementGrid");
    await page.waitForFunction(()=>location.hash==="#evidence/placementGrid" && document.querySelector("#placementGrid").getBoundingClientRect().top<140);
    assert.equal(await page.locator("#placementCells button:visible").count(),4);
    assert.equal(await page.locator(".gridCosts th:visible").count(),5);
    assert.deepEqual(await page.locator("#placementCells button").allTextContents(),["62,027","62,011","62,001","61,994"]);
    assert.match(await page.textContent("#placementDetail"),/save 33/);
    await check("placement-grid");
    for(const [which,section] of [[2,"exactStudy"],[0,"treeStudy"],[3,"transfers"]]){
      await page.selectOption("#evidenceJump","placementGrid");
      await page.locator("#placementCells button").nth(which).click();
      assert.equal(await page.locator("#placementCells button[aria-pressed=true]").count(),1);
      await page.click("#placementProof");
      await page.waitForFunction(id=>location.hash==="#evidence/"+id,section);
      if(which===3){
        assert.match(await page.textContent("#transferStats"),/1,255.*61,994/);
        assert.match(await page.textContent("#transferNote"),/25 added slots and skips 45 old copies/);
        await check("placement-combined");
      }
    }
    await page.selectOption("#transferCase","0");
  }
  if(await page.isVisible("#swaps")){
    await page.selectOption("#evidenceJump","swaps");
    await page.waitForFunction(()=>location.hash==="#evidence/swaps" && document.querySelector("#swaps").getBoundingClientRect().top<140);
    assert.match(await page.textContent("#swapTotal"),/3,431 of 12,074/);
    assert.match(await page.textContent("#swapMetrics"),/−6\.07.*Scored change0/);
    const ops=page.locator("#swapOrder b");
    assert.equal(await ops.count(),2);
    const labels=await ops.allTextContents();
    assert.match(labels[0],/A\[14,10\]/);
    await check("swaps");
    await page.selectOption("#swapSpan","1");
    assert.match(await page.textContent("#swapTotal"),/632 of 3,100/);
    await page.click("#swapFlip");
    assert.deepEqual(await ops.allTextContents(),labels.reverse());
    assert.equal(await page.locator("#swapLinks button").count(),2);
    await check("swaps-adjacent");
    if (await page.isVisible("#nearChecks")) {
      assert.equal(await page.locator("#nearMap i").count(),496);
      assert.match(await page.textContent("#nearCount"),/489 groups$/);
      await page.click('#nearMap i[data-idx="214"]');
      assert.match(await page.textContent("#nearReadout"),/3,425–3,440/);
      await page.locator("#nearSlider").press("ArrowRight");
      assert.match(await page.textContent("#nearReadout"),/3,441–3,456/);
      if (await page.isVisible("#nearNext")) {
        await page.click("#nearNext");
        assert.match(await page.textContent("#nearReadout"),/full relaxation|50% to the exchange/);
      }
      await check("swap-groups");
    }
    await page.selectOption("#swapSpan","4");
    await page.click("#swapFlip");
  }
  if(await page.isVisible("#adjacent")){
    await page.selectOption("#evidenceJump","adjacent");
    await page.waitForFunction(()=>location.hash==="#evidence/adjacent" && document.querySelector("#adjacent").getBoundingClientRect().top<140 && !document.querySelector("#adjSelect").disabled);
    await page.selectOption("#adjScope","cross");
    await page.waitForFunction(()=>document.querySelector("#adjPair").textContent.includes("3,440"));
    assert.match(await page.textContent("#adjCounts"),/3,100.*3,100/);
    assert.match(await page.textContent("#adjDecision"),/at least 61,565/);
    assert.equal(await page.locator("#adjReason b").count(),4);
    await check("adjacent");
    await page.click("#adjTight");
    await page.click("#adjPrev");
    await page.click("#adjNext");
    if(await page.locator('#adjScope option[value="within"]').count()){
      await page.selectOption("#adjScope","within");
      await page.waitForFunction(()=>document.querySelector("#adjSelect").max==="1334" && !document.querySelector("#adjSelect").disabled);
      assert.match(await page.textContent("#adjCounts"),/2,052/);
      await page.click("#adjTight");
      await check("adjacent-within");
    }
    for(const [tag,n] of [["cross4","8,974"],["within4","1,425"],["cross16","30,800"],["within16","1,310"]]){
      if(!await page.locator('#adjScope option[value="'+tag+'"]').count())continue;
      await page.selectOption("#adjScope",tag);
      await page.waitForFunction(()=>!document.querySelector("#adjSelect").disabled && document.querySelectorAll("#adjReason b").length===3);
      assert((await page.textContent("#adjCounts")).includes(n));
      await page.click("#adjTight");
      assert.match(await page.textContent("#adjDecision"),/at least 61,565/);
      if(tag==="cross16")await check("swap-bounds");
    }
  }
  if(await page.isVisible("#orders")){
    await page.selectOption("#evidenceJump","orders");
    await page.waitForFunction(()=>location.hash==="#evidence/orders"&&document.querySelector("#orders").getBoundingClientRect().top<140);
    if(await page.isVisible("#orderResults")){
      await page.selectOption("#orderWidth","3");
      await page.waitForFunction(()=>document.querySelectorAll("#orderGrid button").length===6);
      assert.match(await page.textContent("#ordersIntro"),/7,934/);
      assert.equal(await page.locator("#orderList .swapOp").count(),3);
      await page.click("#orderClose");
      assert.match(await page.textContent("#orderNote"),/at least 61,565/);
      await page.click("#orderGrid button:first-child");
      assert.match(await page.textContent("#orderCosts"),/61,565/);
      await page.fill("#orderRank","2492");
      await page.press("#orderRank","Enter");
      assert.match(await page.textContent("#orderHeading"),/2,492–2,494/);
      await page.click("#orderGrid button:nth-child(5)");
      assert.equal(await page.getAttribute("#orderGrid button:nth-child(5)","aria-pressed"),"true");
      assert.match(await page.textContent("#orderNote"),/at least 61,565/);
      await check("orders");
      await page.click("#orderPrev");
      assert.equal(await page.inputValue("#orderRank"),"2491");
      await page.fill("#orderRank","7934");
      await page.press("#orderRank","Enter");
      assert.ok(await page.isDisabled("#orderNext"));
      await page.click("#orderCheapest");
      await check("orders-best");
      if(await page.locator('#orderWidth option[value="4"]').count()){
        await page.selectOption("#orderWidth","4");
        await page.waitForFunction(()=>document.querySelectorAll("#orderGrid button").length===24);
        assert.equal(await page.locator("#orderList .swapOp").count(),4);
        await page.click("#orderClose");
        assert.match(await page.textContent("#orderNote"),/at least 61,565/);
        await check("orders-four");
      }
    }
  }
  if(await page.isVisible("#rotations")){
    await page.selectOption("#evidenceJump","rotations");
    await page.waitForFunction(()=>location.hash==="#evidence/rotations" && document.querySelector("#rotations").getBoundingClientRect().top<140);
    await page.selectOption("#cycleSpan","4");
    assert.match(await page.textContent("#cycleCounts"),/35,903.*17,449/);
    const sequence=page.locator("#cycleOrder b");
    const start=await sequence.allTextContents();
    assert.equal(start.length,3);
    await page.click("#cycleFlip");
    assert.deepEqual(await sequence.allTextContents(),[start[1],start[2],start[0]]);
    await check("rotations");
    await page.selectOption("#cycleSpan","8");
    assert.match(await page.textContent("#cycleCounts"),/103,199.*25,446/);
    const latest=await sequence.allTextContents();
    await page.click("#cycleFlip");
    assert.deepEqual(await sequence.allTextContents(),[latest[2],latest[0],latest[1]]);
    await check("rotations-wide");
  }
  if(await page.isVisible("#conflict")){
    await page.selectOption("#evidenceJump","conflict");
    await page.waitForFunction(()=>location.hash==="#evidence/conflict" && document.querySelector("#conflict").getBoundingClientRect().top<140);
    assert.equal(await page.locator("#conflictTabs button").count(),4);
    assert.match(await page.textContent("#conflictStep"),/3,243/);
    assert.equal(await page.locator("#conflictStorage .overflow").count(),1);
    assert.equal(await page.locator("#conflictFacts button").count(),0);
    await check("conflict");
    await page.click("#conflictPrev");
    assert.equal(await page.locator("#conflictStorage .overflow").count(),0);
    await page.click("#conflictNext");
    await page.locator("#conflictTabs button").nth(3).click();
    assert.match(await page.textContent("#conflictStep"),/3,249/);
    assert.equal(await page.locator("#conflictStorage .overflow").count(),0);
    assert.match(await page.textContent("#conflictFacts"),/61,565.*2,536.*9/);
    assert.match(await page.textContent("#conflictCosts"),/Total−2/);
    await check("conflict-fixed");
    await page.locator("#conflictTabs button").nth(2).click();
    assert.match(await page.textContent("#conflictFacts"),/61,566.*2,537.*7/);
    await page.locator("#conflictTabs button").nth(0).click();
    assert.match(await page.textContent("#conflictFacts"),/61,567/);
  }
  if(await page.isVisible("#transfers")){
    await page.selectOption("#evidenceJump","transfers");
    await page.waitForFunction(()=>location.hash==="#evidence/transfers" && document.querySelector("#transfers").getBoundingClientRect().top<140);
    assert(await page.locator("#transferCase option").count()>=11);
    await page.selectOption("#transferCase","0");
    assert.match(await page.textContent("#transferCard"),/C\[11, 6\].*Tier 1.*Tier 8.*1,363/);
    assert.match(await page.textContent("#transferFees"),/Total−4/);
    await check("transfers");
    const [download]=await Promise.all([page.waitForEvent("download"),page.click("#transferFile")]);
    const contents=fs.readFileSync(await download.path());
    assert.equal(await page.getAttribute("#transferFile","href"),"/study/"+crypto.createHash("sha256").update(contents).digest("hex")+".json");
    assert.equal(JSON.parse(contents).relay_paths.owners.length,4);
    await page.selectOption("#transferCase","2");
    assert.match(await page.textContent("#transferCard"),/No partial/);
    await page.selectOption("#transferCase","10");
    await page.click("#transferNext");
    assert.match(await page.textContent("#transferIndex"),/2 of 6/);
    await page.click("#transferPrev");
    assert.match(await page.textContent("#transferIndex"),/1 of 6/);
    await page.selectOption("#transferCase","11");
    assert.match(await page.textContent("#transferStats"),/62,009/);
    assert.match(await page.textContent("#transferNote"),/16 selected inputs/);
    if(await page.locator("#transferCase option").count()>=18){
      await page.selectOption("#transferCase","14");
      assert.match(await page.textContent("#transferStats"),/62,008/);
      await page.selectOption("#transferCase","17");
      assert.match(await page.textContent("#transferNote"),/64 selected inputs/);
    }
    const featured = await page.locator("#transferCase option").evaluateAll(items=>items.find(x=>x.textContent==="Arbitrary input copies at 61,572")?.value);
    if(featured){
      await page.selectOption("#transferCase",featured);
      assert.match(await page.textContent("#transferStats"),/61,572.*61,568/);
      assert.match(await page.textContent("#transferFees"),/Copy\+4.*Mul−5.*Add−1.*Output−2.*Total−4/);
      assert.equal(await page.locator("#inputMaps button").count(),26);
      assert.equal(await page.locator("#inputMaps button.wide").count(),4);
      assert.equal(await page.locator("#inputMaps .inputGrid > *").count(),512);
      await page.click('#inputMaps button[data-input="67"]');
      assert.equal(await page.inputValue("#inputSelect"),"67");
      assert.match(await page.textContent("#inputLimit"),/1 new copy slot .* 3 live copies/);
      await page.selectOption("#inputSelect","276");
      assert.equal(await page.locator('#inputMaps button[aria-pressed=true]').getAttribute("data-input"),"276");
      assert.equal(await page.locator("#inputReads tr").count(),16);
      await page.locator("#inputEffects").scrollIntoViewIfNeeded();
      await check("input-copies");
      await page.click("#inputEffects summary");
      assert(await page.isVisible("#inputReads"));
      await page.selectOption("#transferCase","0");
      assert(!await page.isVisible("#inputEffects"));
    }
  }
  if(await page.isVisible("#coverage")){
    await page.selectOption("#evidenceJump","coverage");
    await page.waitForFunction(()=>location.hash==="#evidence/coverage" && document.querySelector("#coverage").getBoundingClientRect().top<140);
    if(await page.isVisible("#coverSelection")){
      if(await page.locator('#coverParent option[value="61572-96-sites"]').count()){
        await page.selectOption("#coverParent","61572-96-sites");
        assert.match(await page.textContent("#coverage h2"),/96 paired moves/);
        assert.match(await page.textContent("#coverIntro"),/1,889 extra places/);
        assert.equal(await page.locator("#coverGrid button").count(),16);
        assert.equal(await page.locator("#coverBits button").count(),4);
        await page.locator("#coverGrid button").last().click();
        assert.match(await page.textContent("#coverReadout"),/≥ 61,573/);
        assert.match(await page.textContent("#coverDomain"),/three shifted reads/);
        await check("coverage-expanded");
      }
      if(await page.locator('#coverParent option[value="61572-96"]').count()){
        await page.selectOption("#coverParent","61572-96");
        assert.match(await page.textContent("#coverage h2"),/96 paired moves/);
        assert.match(await page.textContent("#coverIntro"),/save 1 point on/);
        assert.equal(await page.locator("#coverGrid button").count(),8);
        await page.locator("#coverGrid button").last().click();
        assert.match(await page.textContent("#coverReadout"),/≥ 61,573/);
        assert.match(await page.textContent("#coverDomain"),/79,228,162,514,264,337,593,543,950,336/);
        assert.match(await page.textContent("#coverDomain"),/three shifted reads/);
        await check("coverage-wide");
      }
      if(await page.locator('#coverParent option[value="61572"]').count()){
        await page.selectOption("#coverParent","61572");
        assert.match(await page.textContent("#coverIntro"),/save 1 point on/);
        assert.equal(await page.locator("#coverBits button").count(),3);
        assert.equal(await page.locator("#coverGrid button").count(),8);
        await page.locator("#coverGrid button").last().click();
        assert.match(await page.textContent("#coverReadout"),/≥ 61,573/);
        const price=await page.request.get(await page.evaluate(()=>document.querySelector("#coverFile").href));
        assert.equal((await price.json()).relay_paths.motion.moves_per_input,2);
        await check("coverage-eight");
      }
      if(await page.locator('#coverParent option[value="61576-52"]').count()){
        await page.selectOption("#coverParent","61576-52");
        assert.match(await page.textContent("#coverage h2"),/52 paired moves/);
        assert.match(await page.textContent("#coverIntro"),/2,058 extra places/);
        assert.equal(await page.locator("#coverGrid button").count(),32);
        assert.equal(await page.locator("#coverGrid .excluded").count(),4);
        await page.locator("#coverGrid button").last().click();
        assert.match(await page.textContent("#coverReadout"),/Too many/);
        assert.equal(await page.isVisible("#coverFile"),false);
        assert.match(await page.textContent("#coverDomain"),/3,940,649,673,949,184/);
        await check("coverage-excluded");
        await page.click("#coverReset");
        assert.equal(await page.isVisible("#coverFile"),true);
        assert.match(await page.textContent("#coverReadout"),/≥ 61,576/);
        await check("coverage-sites");
      }
      await page.selectOption("#coverParent","61574");
      assert.match(await page.textContent("#coverIntro"),/save 2 points/);
      assert.equal(await page.locator("#coverBits button").count(),4);
      assert.equal(await page.locator("#coverGrid button").count(),16);
      await page.locator("#coverGrid button").last().click();
      assert.match(await page.textContent("#coverReadout"),/≥ 61,580/);
      assert.match(await page.textContent("#coverDomain"),/772,367,336,094,040,064/);
      const full=await page.request.get(await page.evaluate(()=>document.querySelector("#coverFile").href));
      assert.equal((await full.json()).relay_paths.motion.moves_per_input,2);
      await check("coverage-new");
      await page.selectOption("#coverParent","61594");
    }
    assert.match(await page.textContent("#coverIntro"),/save 3 points/);
    const bits=page.locator("#coverBits button"),squares=page.locator("#coverGrid button");
    assert.equal(await bits.count(),6);
    assert.equal(await squares.count(),64);
    assert.match(await page.textContent("#coverReadout"),/≥ 61,594/);
    await bits.first().click();
    assert.match(await page.textContent("#coverIndex"),/Case 2 of 64/);
    assert.match(await page.textContent("#coverReadout"),/≥ 61,595/);
    const prices=await page.request.get(await page.evaluate(()=>document.querySelector("#coverFile").href));
    assert.ok(prices.ok());
    assert.equal((await prices.json()).relay_paths.motion.slots.length,120);
    await squares.last().click();
    assert.equal(await page.locator('#coverBits [aria-pressed="true"]').count(),6);
    await page.click("#coverReset");
    assert.equal(await page.locator('#coverBits [aria-pressed="true"]').count(),0);
    await check("coverage");
    await page.click("#coverScope summary");
    assert.match(await page.textContent("#coverDomain"),/18,786,186,952,704,000/);
    await page.click("#coverScope summary");
  }
  if(await page.isVisible("#displacement")){
    await page.selectOption("#evidenceJump","displacement");
    await page.waitForFunction(()=>location.hash==="#evidence/displacement"&&document.querySelector("#displacement").getBoundingClientRect().top<140);
    assert.equal(await page.locator("#orderStart option").count(),4);
    assert.equal(await page.locator("#orderBars button").count(),15);
    assert.match(await page.textContent("#orderTotal"),/120 verified/);
    await page.locator("#orderBars button").nth(4).click();
    assert.match(await page.textContent("#orderValue"),/±4 places/);
    assert.equal(await page.locator("#orderTable button").first().textContent(),"62,015");
    assert.equal(await page.locator("#orderTable button").last().textContent(),"61,999");
    assert.match(await page.textContent("#orderSummary"),/16 more points/);
    await check("displacement");
    await page.locator("#orderBars button").last().click();
    assert.match(await page.textContent("#orderValue"),/±24 places/);
    await page.selectOption("#orderStart","2");
    assert.equal(await page.locator("#orderTable button").last().textContent(),"61,572");
    await page.locator("#orderRadius").press("Home");
    assert.match(await page.textContent("#orderValue"),/No shift/);
    await page.locator("#orderRadius").press("End");
    assert.match(await page.textContent("#orderValue"),/±24 places/);
    await check("displacement-new");
  }
  if(await page.isVisible("#movement")){
    await page.selectOption("#evidenceJump","movement");
    await page.waitForFunction(()=>location.hash==="#evidence/movement" && document.querySelector("#movement").getBoundingClientRect().top<140);
    assert.match(await page.textContent("#movementTotal"),/59,883/);
    assert.match(await page.textContent("#moveGap"),/61,592.833/);
    assert.match(await page.textContent("#moveResult"),/61,598/);
    assert.match(await page.textContent("#moveBill"),/Total\+2/);
    const follow=page.locator("#moveFollow");
    if(await follow.isVisible())assert.match(await follow.textContent(),/95 \/ 116 at 61,596/);
    if(await page.isVisible("#nearMove")){
      const options=page.locator("#adjacentCases article");
      assert.deepEqual(await options.locator("button").allTextContents(),["61,596","61,598"]);
      assert.match(await options.first().textContent(),/Copy 152→Pair 69→Copy 153/);
      assert.match(await options.last().textContent(),/Copy 152→Copy 153→Pair 69/);
      const short=await page.request.get(await page.evaluate(()=>document.querySelector("#adjacentCases a").href));
      assert.ok(short.ok());
      const proof=await short.json();
      assert.deepEqual(proof.conditions,[150,2201]);
      assert.deepEqual(proof.prices.relay_paths.motion.slots.filter(r=>r[1]===150),[[152,150]]);
    }
    await check("movement");
    const buttons=page.locator("#moveControls button");
    await buttons.nth(1).click();
    assert.match(await page.textContent("#moveBill"),/Total\+2/);
    const [download]=await Promise.all([page.waitForEvent("download"),page.click("#moveProof")]);
    const contents=fs.readFileSync(await download.path());
    assert.deepEqual(JSON.parse(contents).conditions,[150,2201]);
    if(await follow.isVisible())assert.match(await follow.textContent(),/93 \/ 116 at 61,596/);
    assert.equal(await page.getAttribute("#moveProof","href"),"/study/"+crypto.createHash("sha256").update(contents).digest("hex")+".json");
    await buttons.first().click();
    assert.match(await page.textContent("#moveBill"),/Total0/);
    if(await follow.isVisible())assert.match(await follow.textContent(),/116 \/ 116 at 61,596/);
    assert.equal(await buttons.nth(1).getAttribute("aria-pressed"),"true");
    assert.equal((await page.locator("#moveResult button").last().getAttribute("data-open")).slice(0,8),"f5bbadb3");
    await buttons.nth(1).click();
    assert.equal((await page.locator("#moveResult button").last().getAttribute("data-open")).slice(0,8),"43cb9b9b");
  }
  if(await page.isVisible("#clockStudy")){
    await page.selectOption("#evidenceJump","clockStudy");
    await page.waitForFunction(()=>location.hash==="#evidence/clockStudy" && document.querySelector("#clockStudy").getBoundingClientRect().top<140);
    assert.equal(await page.locator("#clockCase option").count(),10);
    assert.equal(await page.locator(".clockRanks button").count(),32);
    assert.match(await page.textContent("#clockModel"),/17,258/);
    assert.match(await page.textContent("#clockStats"),/61,598.5/);
    await check("clock");
    const start=await page.textContent("#clockInspect");
    await page.click("#clockNext");
    assert.notEqual(await page.textContent("#clockInspect"),start);
    await page.click("#clockPrev");
    assert.equal(await page.textContent("#clockInspect"),start);
    await page.selectOption("#clockCase","1");
    assert.match(await page.textContent("#clockStats"),/Lowest cost/);
    await page.selectOption("#clockCase","2");
    assert.match(await page.textContent("#clockNote"),/together/);
    await page.selectOption("#clockCase","3");
    await page.locator("#clockStudy").evaluate(node=>node.scrollIntoView({block:"start"}));
    await page.locator("#theme").evaluate(btn=>btn.click());
    await check("clock-dark");
    await page.locator("#theme").evaluate(btn=>btn.click());
    const [download]=await Promise.all([page.waitForEvent("download"),page.click("#clockFile")]);
    const data=fs.readFileSync(await download.path());
    assert.equal(await page.locator("#clockFile").getAttribute("href"),"/study/"+crypto.createHash("sha256").update(data).digest("hex")+".json");
    await page.click("#clockProof");
    await page.waitForFunction(()=>location.hash==="#evidence/exactStudy"&&document.querySelector("#exactStudy").getBoundingClientRect().top<140);
    assert.match(await page.textContent("#exactStats"),/61,600/);
    await page.selectOption("#exactCase","0");
  }
  if(await page.isVisible("#exactStudy")){
    assert(await page.locator("#exactCase option").count()>=5);
    assert.deepEqual(await page.locator("#exactCheck b").allTextContents(),["9,338,353","441","468","1,039"]);
    for(const mode of ["lrat","pruned"]){
      await page.selectOption("#exactVariant",mode);
      for(const [i,prefix,ext] of [[0,"/study/",".json"],[1,"/lrat/",".lrat.gz"]]){
        const a=page.locator("#exactLinks a").nth(i);
        const [download]=await Promise.all([page.waitForEvent("download"),a.click()]);
        const bytes=fs.readFileSync(await download.path());
        assert.equal(await a.getAttribute("href"),prefix+crypto.createHash("sha256").update(bytes).digest("hex")+ext);
        if(i)assert.match(require("node:zlib").gunzipSync(bytes).toString(),/\d+ 0 .*0\n$/);
      }
    }
    await page.selectOption("#exactVariant","lrat");
    await page.locator("#exactStudy").evaluate(node=>node.scrollIntoView({block:"center"}));
    await check("exact");
    await page.selectOption("#exactCase",{index:4});
    assert(await page.isHidden("#exactVariant"));
    assert.equal(await page.textContent("#exactCheck button"),"61,616");
    if(await page.locator("#exactCase option").count()>=11){
      await page.selectOption("#exactCase",{index:6});
      assert.match(await page.textContent("#exactStats"),/61,604\.5/);
      assert.equal(await page.textContent("#exactStats .minor:last-child button"),"61,606");
      await page.selectOption("#exactCase",{index:9});
      assert.match(await page.textContent("#exactNote"),/gap of 1/);
    }
    await page.selectOption("#exactCase",{index:0});
  }
  await page.waitForSelector("#sweepResult button");
  assert.equal(await page.locator("#sweepChecks button").count(),2);
  assert.deepEqual(await page.locator("#sweepResult button").allTextContents(),["62,033","62,016"]);
  await page.locator("#sweepStep").focus();
  await page.keyboard.press("Home");
  assert.deepEqual(await page.locator("#sweepResult button").allTextContents(),["62,036","62,036"]);
  await page.keyboard.press("End");
  assert.equal(await page.locator("#sweepResult b").last().textContent(),"20 saved");
  await page.locator("#sweeps").evaluate(node=>node.scrollIntoView({block:"center"}));
  await check("sweeps");
  await page.waitForSelector("#panelTable button");
  await page.waitForSelector("#refinementTable button");
  await page.waitForSelector("#routeTable button");
  await page.waitForSelector("#proofTable a");
  const [proof]=await Promise.all([page.waitForEvent("download"),page.locator("#proofTable a").first().click()]);
  const key=await page.locator("#proofTable button").first().getAttribute("data-open");
  assert.equal(JSON.parse(fs.readFileSync(await proof.path(),"utf8")).ir_sha256,key);
  await page.evaluate(()=>window.scrollTo(0,0));
  await check("evidence");
  await page.click("#seed");
  await page.waitForSelector("#detail code");
  assert.match(await page.textContent("#detail code"),/^f975e0/);
  await page.keyboard.press("Escape");
  await page.click("nav a[href='#overview']");
  await page.click("#pause");
  await page.waitForSelector("#state.ok");
  await page.close();
  assert.deepEqual(errors,[]);
  console.log("OK",width);
}
(async()=>{
  const browser=await chromium.launch({args:["--no-sandbox","--disable-gpu"]});
  try { for(const w of [1440,390,320,768,1024])await smoke(browser,w); }
  finally {await browser.close();}
})().catch(err=>{console.error(err); process.exitCode=1;});
