/* Replay-only regression checks. Requires the 008 sample, never presses Generate. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const url=process.argv[2] || 'http://127.0.0.1:7860/';
assert.match(url,/^http:\/\/127\.0\.0\.1:\d+\/$/);

async function replay(browser) {
  const page=await browser.newPage({locale:'zh-CN',viewport:{width:1366,height:768},reducedMotion:'reduce'});
  page.setDefaultTimeout(15000);
  const click=sel=>page.locator(sel).first().click();
  const waitValue=value=>page.waitForFunction(s=>document.querySelector('#coords textarea')?.value===s,value);
  await page.goto(url);
  await page.locator('#compare img.fixed').waitFor();
  await click('#protection button.label-wrap');
  await waitValue('325,414,533,622');
  await click('#fix');
  await page.waitForFunction(()=>document.querySelector('#result-state')?.textContent.includes('匹配'));
  await page.locator('#zoom img').first().evaluate(img=>img.decode());
  await click('#original-edit');
  await page.waitForFunction(()=>document.querySelector('#result-state')?.textContent.includes('右为原生'));
  await click('#photo-size');
  const photo=page.locator('#photo img').first();
  for(const ms of [10,250,650]) {
    await click('#clear-box');
    await waitValue('');
    await photo.scrollIntoViewIfNeeded();
    await photo.evaluate(img=>img.decode());
    const rect=await photo.boundingBox();
    const mark=(x,y)=>page.mouse.click(rect.x+rect.width*x,rect.y+rect.height*y);
    await mark(.31,.40);
    // Submit the second corner before the first server round trip completes.
    await page.waitForTimeout(ms);
    await mark(.523,.613);
    await page.waitForFunction(()=>document.querySelector('#coords textarea').value.split(',').length===4);
    const box=(await page.locator('#coords textarea').inputValue()).split(',').map(Number);
    const [x1,y1,x2,y2]=box;
    assert.ok(Math.abs(x2-x1-218)<10 && x2-x1===y2-y1 && x1>300 && x1<330);
    console.log(ms+' ms',box.join(','));
  }
  await click('#shape input[value=rectangle]');
  await waitValue('');
  await click('#show-sample');
  await waitValue('325,414,533,622');
  console.log('Replay, restoration, two-corner selection and reset passed.');
  await page.close();
}
(async()=>{
  const browser=await chromium.launch({channel:process.env.CHROME_CHANNEL||'chrome',headless:true});
  try{await replay(browser)}finally{await browser.close()}
})().catch(err=>{console.error(err.message.slice(0,600));process.exitCode=1});
