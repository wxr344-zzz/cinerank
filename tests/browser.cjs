// Run after building, with Playwright and an installed Chromium browser.
const {chromium}=require(process.env.PW_MODULE||'playwright');
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.EDGE_PATH||undefined, headless:true});
 try{
 const p=await browser.newPage({viewport:{width:1366,height:945}});
 const errors=[],requests=[];
 p.on('pageerror',e=>errors.push(e.message));
 p.on('request',req=>{if(!req.url().startsWith("file:"))requests.push(req.url())});
 await p.goto(pathToFileURL(path.resolve('artifacts/CineRank.html')).href);
 assert.deepEqual(errors,[]);
 const ids=()=>p.locator('.entry').evaluateAll(es=>es.map(e=>Number(e.dataset.id)));
 const cases=JSON.parse(fs.readFileSync('artifacts/parity.json','utf8'));
 const mismatch=await p.evaluate(cases=>cases.filter(t=>{
  const seeds=t.seed.map(byID),blocks=new Set(t.skip.map(byID));
  const pred=recommend(seeds,blocks,t.mmr).map(m=>m.id);
  return pred.join()!==t.expected.join();
 }).length,cases);
 console.log('Browser/Python mismatches:',mismatch,'/',cases.length);
 assert.equal(mismatch,0);
 const original=await ids();assert.equal(original.length,10);
 await p.screenshot({path:'artifacts/desktop.png'});
 await p.locator('[data-why]').first().click();
 assert.equal(await p.locator('.why:visible').count(),5);
 await p.locator('[data-hide]').first().click();
 assert(!(await ids()).includes(original[0]));
 await p.click('#restore');assert.deepEqual(original,await ids());
 await p.click('#diverse');console.log('MMR changed order:',String(await ids())!==String(original));
 await p.click('#explore');assert.notDeepEqual(original,await ids());
 await p.locator('[data-preset]').nth(1).click();assert.notDeepEqual(original,await ids());
 await p.click('#clear');assert.equal(await p.locator('.pick').count(),0);
 await p.fill('#query','黑客帝国');await p.press('#query','Enter');
 assert.equal(await p.locator('.pick').count(),1);
 assert(!(await ids()).includes(2571));
 await p.click('[data-remove]');await p.fill('#query','<script>');assert.equal(await p.locator('[data-add]').count(),0);
 await p.click('#lab');assert.equal(await p.locator('tr.best').count(),1);
 await p.screenshot({path:'artifacts/report.png',fullPage:true});
 await p.click('#home');await p.locator('[data-preset]').first().click();
 await p.setViewportSize({width:390,height:844});
 await p.screenshot({path:'artifacts/mobile.png'});
 for(const id of ['home','lab']){
  await p.click('#'+id);
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
 }
 const perf=await p.evaluate(()=>{
  const times=[];
  for(let j=0;j<220;j++){
   profile=Object.values(presets)[j%3].map(byID);
   const start=performance.now();render();void document.body.offsetHeight;
   if(j>=20)times.push(performance.now()-start);
  }
  times.sort((a,b)=>a-b);
  return {n:times.length,median_ms:times[99],p95_ms:times[189]};
 });
 const stats={...perf,browser:browser.version(),checks:cases.length,mismatch,external_requests:requests.length};
 console.log(stats);
 assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
 fs.writeFileSync('results/browser.json',JSON.stringify(stats,null,2)+'\n');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
