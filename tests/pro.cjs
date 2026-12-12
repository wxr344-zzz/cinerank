// Run after python -m cinerank.build_pro. No network or user-level logs.
const {chromium}=require(process.env.PW_MODULE||'playwright');
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.EDGE_PATH||undefined});
 try{
  const p=await browser.newPage({viewport:{width:1366,height:960}});
  const errors=[];
  p.on('pageerror',e=>errors.push(e.message));
  p.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url());});
  await p.goto(pathToFileURL(path.resolve('artifacts/CineRank-Pro.html')).href);
  assert.deepEqual(errors,[]);
  const cases=JSON.parse(fs.readFileSync('artifacts/rank_cases.json','utf8'));
  const audit=await p.evaluate(cases=>{
   const stats={cases:cases.length,retrieval_errors:0,rank_errors:0};
   for(const q of cases){
    const list=compact(q.seeds,new Set(q.seen));
    if(list.slice(0,10).map(m=>m.i).join()!==q.rank.join())stats.rank_errors++;
    if(list.sort((a,b)=>a.initial-b.initial).slice(0,10).map(m=>m.i).join()!==q.retrieved.join())stats.retrieval_errors++;
   }
   return stats;
  },cases);
  console.log(audit);
  await p.screenshot({path:'artifacts/pro.png'});
  await p.locator('[data-why]').first().click();
  assert.equal(await p.locator('.effect:visible').count(),5);
  await p.screenshot({path:'artifacts/pro-why.png'});
  await p.setViewportSize({width:390,height:844});
  await p.locator('article').scrollIntoViewIfNeeded();
  await p.screenshot({path:'artifacts/pro-mobile.png'});
  await p.setViewportSize({width:1366,height:960});
  for(const key of ['diverse','explore','match']){
   await p.click('#'+key);assert.equal(await p.locator('.entry').count(),10);
  }
  await p.locator('[data-hide]').first().click();
  await p.click('#restore');
  await p.click('#clear');
  assert.equal(await p.locator('.pick').count(),0);
  await p.fill('#query','黑客帝国');await p.press('#query','Enter');
  assert.equal(await p.locator('.pick').count(),1);
  await p.locator('[data-why]').first().click();
  assert.equal(await p.locator('.effect:visible').count(),1);
  await p.click('#lab');
  assert.equal(await p.locator('tr.best').count(),1);
  await p.screenshot({path:'artifacts/pro-report.png',fullPage:true});
  await p.setViewportSize({width:390,height:844});
  for(const key of ['home','lab']){
   await p.click('#'+key);
   assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  }
  assert.deepEqual(errors,[]);
  assert.equal(audit.retrieval_errors+audit.rank_errors,0);
  await p.setViewportSize({width:1366,height:960});
  await p.click('#home');
  const timing=await p.evaluate(()=>{
   let times=[];
   for(let j=0;j<220;j++){
    profile=Object.values(presets)[j%3].map(byID);
    const t=performance.now();render();void document.body.offsetHeight;
    if(j>=20)times.push(performance.now()-t);
   }
   times.sort((a,b)=>a-b);
   return {samples:times.length,median_ms:+times[99].toFixed(2),p95_ms:+times[189].toFixed(2)};
  });
  const result={...audit,...timing,external_requests:0,browser:browser.version()};
  fs.writeFileSync('results/pro-browser.json',JSON.stringify(result,null,2)+'\n');
  console.log(result);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
