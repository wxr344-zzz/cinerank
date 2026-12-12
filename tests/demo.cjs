// Smoke-test the distributable file in a browser without loading MovieLens.
const { chromium } = require(process.env.PW_MODULE || 'playwright');
const { pathToFileURL } = require('node:url');
const path = require('node:path');
const assert = require('node:assert/strict');

(async () => {
  const browser = await chromium.launch({executablePath:process.env.EDGE_PATH || undefined});
  try {
    const p = await browser.newPage({viewport:{width:1366,height:930}});
    const errors = [];
    p.on('pageerror',e=>errors.push(e.message));
    p.on('request',r=>{if(!r.url().startsWith('file:')) errors.push(r.url());});
    await p.goto(pathToFileURL(path.resolve(process.argv[2] || 'demo/CineRank.html')).href);
    const ids = () => p.locator('.entry').evaluateAll(es=>es.map(e=>Number(e.dataset.id)));
    const first = await ids();
    assert.equal(first.length,10);
    assert.equal(await p.evaluate(()=>db.synthetic && db.films.length),48);
    assert(first.every(i=>i>8005 && i<=8048));
    if (process.env.PREVIEW) await p.screenshot({path:'demo/preview.png'});
    await p.locator('[data-why]').first().click();
    assert.equal(await p.locator('.why:visible').count(),5);
    await p.click('#diverse');
    assert.notDeepEqual(first,await ids());
    await p.click('#explore');
    assert.notDeepEqual(first,await ids());
    await p.click('#match');
    await p.locator('[data-preset]').nth(1).click();
    assert.notDeepEqual(first,await ids());
    await p.click('#clear');
    await p.fill('#query','星环来信');
    await p.press('#query','Enter');
    assert.equal(await p.locator('.pick').count(),1);
    await p.setViewportSize({width:390,height:844});
    for(const view of ['#home','#lab']){
      await p.click(view);
      assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    }
    assert((await p.locator('#bench').innerText()).includes('0.4013'));
    assert.deepEqual(errors,[]);
    console.log('Offline preview verified. No external requests.');
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
