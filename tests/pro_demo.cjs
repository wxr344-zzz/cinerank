const {chromium}=require(process.env.PW_MODULE||'playwright');
const {pathToFileURL}=require('node:url');
const path=require('node:path'),assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.EDGE_PATH||undefined});
 try{
  const p=await browser.newPage({viewport:{width:1366,height:960}});
  const errors=[];
  p.on('pageerror',e=>errors.push(e.message));
  p.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url());});
  await p.goto(pathToFileURL(path.resolve(process.argv[2]||'demo/CineRank-Pro.html')).href);
  assert.deepEqual(errors,[]);
  assert(await p.evaluate(()=>db.synthetic && db.films.length===48 &&
    db.films.every((m,i)=>m[0]===8001+i) && db.trees.length===40 && db.config.width===24));
  const ids=()=>p.locator('.entry').evaluateAll(es=>es.map(e=>e.dataset.id));
  const first=await ids();
  assert.equal(first.length,10);
  await p.locator('[data-why]').first().click();
  assert.equal(await p.locator('.effect:visible').count(),5);
  if(process.env.PREVIEW)await p.screenshot({path:'demo/pro-preview.png'});
  await p.click('#diverse');
  const retrieval=await ids();
  await p.click('#explore');
  assert.notDeepEqual(retrieval,await ids());
  await p.click('#match');
  assert.deepEqual(first,await ids());
  await p.locator('[data-preset]').nth(1).click();
  assert.notDeepEqual(first,await ids());
  await p.click('#clear');
  await p.fill('#query','星环来信');await p.press('#query','Enter');
  assert.equal(await p.locator('.pick').count(),1);
  await p.setViewportSize({width:390,height:844});
  for(const id of ['home','lab']){
   await p.click('#'+id);
   assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  }
  assert((await p.locator('#bench').innerText()).includes('0.4043'));
  assert.deepEqual(errors,[]);
  console.log('Pro demo passed. 48 fictional titles. No external requests.');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
