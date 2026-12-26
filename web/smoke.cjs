/* Offline UI checks. No login, GPU, API calls or submissions to the editor.
 * From the repository root run node web/smoke.cjs /path/to/presentation
 * or pass http://127.0.0.1:7860/show/ to exercise the mounted pages.
 */
const {chromium} = require('playwright');
const {createHash} = require('node:crypto');
const {pathToFileURL} = require('node:url');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const arg = process.argv[2];
if (!arg) throw Error('Provide a local bundle or loopback /show/ URL.');
const base = /^http:\/\/127\.0\.0\.1:\d+\/show\/$/.test(arg) ?
  new URL(arg) : pathToFileURL(path.resolve(arg)+path.sep);
const locationOf = p=>new URL(p,base).href;
const digest = bytes=>createHash('sha256').update(bytes).digest('hex');

async function test(browser) {
  const context=await browser.newContext({viewport:{width:1366,height:830},acceptDownloads:true,
    locale:'zh-CN',reducedMotion:'reduce',offline:base.protocol==='file:'});
  const tab=await context.newPage(),errors=[];
  tab.on('pageerror',e=>errors.push(e.message));
  tab.on('response',r=>{if(r.status()>=400)errors.push(r.status()+': '+r.url().slice(0,180))});
  tab.setDefaultTimeout(10000);
  const $=s=>tab.locator(s);
  const go=page=>tab.goto(locationOf(page),{waitUntil:'load'});
  const act=s=>$(s).first().click();
  const key=k=>tab.keyboard.press(k);
  const resize=async (width,height=835)=>{
    await tab.setViewportSize({width,height});
    await tab.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
  };
  async function responsive(){
    for(const w of [320,360,390,480,520,620,720,768,810,820,1024,1280,1440,1920]){
      await resize(w);
      const dims=await tab.evaluate(()=>[document.documentElement.scrollWidth,document.body.scrollWidth]);
      assert.ok(Math.max(...dims)<=w+1,'Horizontal overflow '+w+' '+dims+' at '+tab.url());
    }
    await resize(1366);
  }
  async function downloads(selector,expect){
    if(base.protocol==='file:'&&!expect.endsWith('.csv')){
      const link=$(selector).first();
      assert.equal(await link.getAttribute('target'),'_blank');
      assert.equal(await link.getAttribute('download'),expect+'.png');
      const [raw]=await Promise.all([tab.waitForEvent('popup'),act(selector)]);
      await raw.waitForLoadState('load');const f=raw.url();await raw.close();
      return fs.readFileSync(new URL(f));
    }
    const [file]=await Promise.all([tab.waitForEvent('download'),act(selector)]);
    assert.ok((await file.suggestedFilename()).includes(expect));
    return fs.readFileSync(await file.path());
  }
  async function media(){
    await tab.evaluate(async()=>{
      for(const img of document.images)if(img.getAttribute('src')&&img.loading!=='lazy'&&img.offsetWidth)await img.decode();
    });
  }

  await go('index.html');
  await responsive();
  await act('#duo button');
  assert.ok(await $('dialog[open]').isVisible());
  await key('ArrowRight');assert.match(await $('#pg-vname').innerText(),/深蓝展台/);
  await key('+');assert.equal(await $('.pg-vreset').textContent(),'150%');
  await key('Escape');await tab.waitForSelector('#duo button:focus',{state:'attached'});
  await act('#mode [aria-controls="one"]');await media();
  for (const part of ['cap','base','label']){
    await act('button[data-part="'+part+'"]');
    assert.equal(await $('#loupe').getAttribute('data-part'),part);
    assert.ok(await $('.magnify-window img').evaluateAll(imgs=>imgs.length===2&&imgs.every(i=>i.complete&&i.naturalWidth>500)));
  }
  const split=await $('#bottle-compare').boundingBox();
  await tab.mouse.move(split.x+split.width*.7,split.y+80);await tab.mouse.down();
  await tab.mouse.move(split.x+split.width*.28,split.y+80,{steps:4});await tab.mouse.up();
  assert.ok(Math.abs(+await $('#bottle-compare input').inputValue()-28)<=1);
  await key('End');assert.equal(await $('#bottle-compare input').inputValue(),'100');
  await act('#mode [aria-controls="duo"]');
  await act('a[data-movie]');
  await tab.waitForFunction(()=>document.querySelector('dialog video')?.readyState>=2);
  assert.equal(await $('video').evaluate(v=>v.duration),90);
  const cut=await $('a[data-movie]').getAttribute('href');
  const current=cut.startsWith('展示素材-v2/');
  assert.ok((await $('#pg-vname').innerText()).includes(current?'现场印字恢复':'原版录屏'));
  assert.ok(await $('video').evaluate((v,path)=>decodeURI(v.currentSrc).endsWith('/'+path),cut));
  await key('Escape');
  await act('[data-light=navy]');await media();
  assert.ok(await $('.contact img').evaluateAll(list=>list.every(im=>im.src.includes('navy'))));
  await act('[data-compare-value="0"]');
  assert.equal(await $('#ink-compare input').inputValue(),'0');
  await act('.contact [data-id="105"]');await tab.waitForURL('**/index.html#105');
  await responsive();
  console.log('Home, film, drag, keys and zoom passed.');

  const sku=await $('#list .sample').evaluateAll(list=>list.map(n=>n.dataset.id));
  assert.equal(sku.length,16);
  for(const [index,total] of [16,6,4,6].entries()){
    await $('#filters button').nth(index).click();
    assert.equal(await $('#list button:visible').count(),total);
    assert.equal(await $('#list button[aria-pressed=true]:visible').count(),1);
  }
  await act('#filters button');
  const rendered=new Set();
  for(const item of sku){
    await act('#list button[data-id="'+item+'"]');await media();
    assert.equal(await $('#serial').textContent(),item);
    const sources=await $('#triptych img').evaluateAll(list=>list.map(el=>el.src));
    for(const [i,kind] of ['source','kitchen','navy'].entries()){
      assert(sources[i].endsWith('/'+item+'/'+kind+'.png'));rendered.add(sources[i]);
    }
    assert.match(await $('#navy').textContent(),/深蓝/);
    assert.match(await $('#kitchen').textContent(),/厨房/);
  }
  assert.equal(rendered.size,48);
  await act('#list [data-id="081"]');await key('ArrowRight');assert.equal(await $('#serial').innerText(),'082');
  await key('ArrowLeft');assert.equal(await $('#serial').innerText(),'081');
  assert.equal(await $('.verdict[data-pass="false"]:visible').count(),2);
  const csv=(await downloads('a[href="results.csv"]','results.csv')).toString('utf8').trim().split('\n');
  assert.equal(csv.length,33);
  const expected=csv.find(v=>v.startsWith('081,')&&v.includes(',navy,')).split(',').at(-2);
  assert.equal(digest(await downloads('#triptych figure:last-child a','081-navy')),expected);
  await act('#triptych .photo-key');await key('ArrowRight');await key('Escape');
  await act('[aria-controls="comparison"]');
  await $('.scene-pick button').last().click();
  assert.equal(digest(await downloads('#download','081-navy')),expected);
  await resize(390);await act('[data-compare-value="100"]');
  assert.equal(await $('#g-split input').inputValue(),'100');
  await act('[aria-controls=triptych]');
  await $('#mobileScenes button').first().click();assert.equal(await $('.picked h3').textContent(),'原图');
  await act('.pg-menu');await act('[data-tab=study]');await tab.waitForSelector('#story0');
  await responsive();
  console.log('16 gallery items, filters, 48 photos, mobile controls and lossless downloads passed.');

  await act('#practice');
  const targets=[];
  for(let i=0;i<5;i++){
    await $('#chapters button').nth(i).click();
    const q='#story'+i;
    assert.ok(await $(q).isVisible());
    assert.equal(await $(q+' .answer').isVisible(),false);
    await $(q+' textarea').fill('判断 '+i);
    await key('ArrowLeft');assert.ok(await $(q).isVisible());
    await act(q+' .reveal-answer');assert.ok(await $(q+' .answer').isVisible());
    await act(q+' .look');
    assert.ok(await $('dialog[open]').isVisible());await key('Escape');
    targets.push(await $('#course-ref').getAttribute('href'));
  }
  await key('ArrowLeft');assert.ok(await $('#story3').isVisible());
  assert.equal(await $('#story3 textarea').inputValue(),'判断 3');
  await act('#practice');
  await act('[data-tab=course]');await tab.waitForSelector('#search');await responsive();
  for(const target of targets){
    const url=new URL(target,locationOf('交付演示-v1/看图复盘.html'));
    await tab.goto(url.href);
    assert.equal(await $(url.hash).count(),1);
  }
  console.log('Five cases, practice mode, keyboard navigation and deep links passed.');
  await go('ProductGuard课程/00-课程目录.html');
  assert.equal(await $('.chapter').count(),12);
  await $('#search').fill('0.817');await key('Enter');
  await tab.waitForURL('**#lab');
  await act('#larger');assert.equal(await $('#type-size').innerText(),'18');
  await act('#smaller');await resize(390);
  await act('#contents-toggle');await act('#inner-links a[href="#quiz"]');
  assert.equal(await $('#contents-toggle').getAttribute('aria-expanded'),'false');
  await act('#quiz button[type=submit]');assert.ok(await $('#quiz [aria-invalid=true]').count()>0);
  await go('ProductGuard课程/assets/source/b4e55ee/app/demo.py.html');
  await $('#pg-findline input').fill('121');await key('Enter');
  await tab.waitForURL('**#L121');assert.match(await $('#L121').innerText(),/def generate/);
  await go('ProductGuard-Qwen-Image-2.1-详细源码解析.html');await responsive();
  console.log('Course search, reading controls, mobile answer UI and source lookup passed.');
  assert.deepEqual(errors,[]);
  await context.close();
}
(async()=>{
 const browser=await chromium.launch({channel:process.env.CHROME_CHANNEL||'chrome',headless:true});
 try{await test(browser)}finally{await browser.close()}
})().catch(e=>{console.error(e.message.slice(0,420),e.stack.split('\n').slice(-4));process.exitCode=1});
