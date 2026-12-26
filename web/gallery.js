(() => {
  'use strict';
  const el=id=>document.getElementById(id),$=(q,root=document)=>[...root.querySelectorAll(q)];
  const labels=['原图','木质厨房','深蓝展台'],keys=['source','kitchen','navy'];
  const products=data.products,records=data.observations;
  const count=item=>records[item].filter(([s])=>s==='通过').length;
  const byId=k=>products.find(p=>p.item===k);
  const menu=['全部','两景通过','通过一景','均未通过'];
  const filters = [products,...[2,1,0].map(n=>products.filter(({item})=>count(item)===n))];
  const passed=Object.values(records).flat().filter(([v])=>v==='通过').length;
  let selected=byId(location.hash.slice(1))||byId('105')||products[0];
  let scope=0,mode=0,photo=1,scene=1;
  const path=i=>selected.item+'/'+keys[i]+'.png';
  const currentId=()=>filters[scope].indexOf(selected);
  const items=()=>keys.map((k,i)=>({src:path(i),alt:selected.name+' · '+labels[i]}));
  const pressed=(xs,n)=>xs.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===n)));
  const define=(tag,cls,txt)=>{
    const node=document.createElement(tag);if(cls)node.className=cls;if(txt)node.textContent=txt;return node;
  };
  const click=(root,fn)=>$('button',root).forEach((b,i)=>b.onclick=()=>fn(i));
  el('summary').textContent=products.length+' 件商品，'+products.length*2+' 张成片中有 '+passed+' 张通过目视检查。';
  filters.forEach((list,i)=>{
    const btn=define('button','',menu[i]);btn.append(define('span','',list.length.toString()));
    btn.onclick=()=>{scope=i;switchProduct(list.includes(selected)?selected:list[0])};
    el('filters').append(btn);
  });
  const thumbs={};
  const strip=el('list');
  for(const p of products) {
    const btn=define('button','sample');const img=new Image();
    img.alt='';img.width=72;img.height=72;img.src=thumbs[p.item]||p.item+'/kitchen.png';
    btn.title=p.item+' '+p.name+'，'+count(p.item)+' 个场景通过';
    btn.setAttribute('aria-label',btn.title);btn.dataset.id=p.item;
    btn.append(img,define('span','',p.item));btn.onclick=()=>switchProduct(p);
    strip.append(btn);
  }
  for (const [i,label] of labels.entries()) {
    const f=define('figure');
    f.innerHTML='<button class="photo-key fixed" data-view><img alt="" width="1024" height="1024"><span class="pg-zoom">'+PG.icon('expand')+'</span></button>'+
      '<figcaption><div class="result-title"><h3>'+label+'</h3><span class="verdict"></span>'+
      '<a class="img-save" download aria-label="下载'+label+' PNG" title="下载'+label+' PNG">'+PG.icon('download')+'</a></div><p></p></figcaption>';
    el('triptych').append(f);
  }
  // A local file opened in Chrome cannot download a neighbouring PNG through
  // the HTML download attribute. Use a separate original tab without losing
  // the current filter. The same-domain server can deliver the actual file.
  if(location.protocol==='file:'){
    for(const link of document.querySelectorAll('a[download]:not(.table-link)')){
      link.target='_blank';link.rel='noopener';
      const text=(link.title||'下载成片 PNG').replace('下载','打开')+'（可另存为）';
      link.setAttribute('aria-label',text);link.title=text;
      link.innerHTML=PG.icon('external')+(link.id==='download'?'打开成片':'');
    }
  }
  const handle=PG.split(el('g-split'));
  function switchProduct(p,changeURL=true) {
    if (!p) return;
    selected=p;
    if(!filters[scope].includes(p))scope=0;
    if(changeURL&&location.hash!=='#'+p.item){
      try {history.replaceState(null,'','#'+p.item)} catch {location.hash=p.item}
    }
    document.title=p.name+' · 成片图库 ｜ ProductGuard';
    pressed($('#filters button'),scope);
    for(const b of $('#list button')) {
      b.hidden=!filters[scope].some(f=>f.item===b.dataset.id);
      b.setAttribute('aria-pressed',String(b.dataset.id===p.item));
    }
    const choice=strip.querySelector('[aria-pressed=true]');
    const offset=choice.offsetLeft;
    if(offset<strip.scrollLeft||offset+choice.offsetWidth>strip.scrollLeft+strip.clientWidth)strip.scrollLeft=offset-(strip.clientWidth-choice.offsetWidth)/2;
    el('product').textContent=p.name;el('serial').textContent=p.item;
    el('paired').href=p.item+'/pair.png';el('paired').download=p.item+'-双场景.png';
    const obs=records[p.item];
    $('#triptych figure').forEach((fig,i)=>{
      const button=fig.querySelector('button'),pic=button.querySelector('img'),save=fig.querySelector('a');
      pic.alt=p.name+' · '+labels[i];button.dataset.view=pic.alt;
      button.setAttribute('aria-label','放大'+pic.alt);pic.src=save.href=path(i);
      pic.width=p.size[0];pic.height=p.size[1];save.download=p.item+'-'+keys[i]+'.png';
      if(i){
        const [v,note]=obs[i-1];status(fig.querySelector('.verdict'),v);
        fig.querySelector('p').textContent=note;
      }else{
        fig.querySelector('p').textContent=p.target?'保留'+p.target+'，移除'+p.remove+'。':'清晰单品，直接使用场景指令。';
      }
    });
    el('kitchen').textContent=p.prompt;
    el('navy').textContent=p.prompt.replace(data.scenes.kitchen,data.scenes.navy);
    el('spec').textContent='Qwen-Image 2.1　/　40 步　/　BF16　/　种子 '+p.seed+'　/　'+(p.crop[2]-p.crop[0])+' × '+(p.crop[3]-p.crop[1])+' 像素';
    $('#comparison .scene-pick img').forEach((img,i)=>img.src=path(i+1));
    view();PG.reveal(mode?el('comparison'):el('triptych'));
  }
  function status(node,v) {
    node.dataset.pass=String(v==='通过');
    node.innerHTML=PG.icon(v==='通过'?'check':'warning');node.append(v==='通过'?'通过':'未通过');
  }
  function view(){
    pressed($('#layout button'),mode);
    pressed($('#mobileScenes button'),photo);
    el('triptych').hidden=!!mode;el('comparison').hidden=!mode;
    el('mobileScenes').hidden=!!mode;
    $('#triptych figure').forEach((f,i)=>f.classList.toggle('picked',i===photo));
    if(!mode)return;
    const shots=$('#g-split>img');
    shots[0].src=path(0);shots[1].src=path(scene);
    shots[1].alt=selected.name+' · '+labels[scene];
    el('g-split').querySelector('.right').textContent=labels[scene];
    pressed($('.scene-pick button'),scene-1);
    const [v,note]=records[selected.item][scene-1];
    const verdict=define('span','verdict');status(verdict,v);
    el('g-notes').replaceChildren(verdict,define('p','',note));
    el('download').href=path(scene);
    el('download').download=selected.item+'-'+keys[scene]+'.png';
    handle(50);
  }
  function step(d) {const list=filters[scope];switchProduct(list[(currentId()+d+list.length)%list.length])}
  click(el('layout'),i=>{mode=i;view()});
  click(el('mobileScenes'),i=>{photo=i;scene=i||scene;view()});
  click(document.querySelector('.scene-pick'),i=>{scene=photo=i+1;view()});
  el('previous').onclick=()=>step(-1);el('next').onclick=()=>step(1);
  el('inspect').onclick=e=>PG.gallery([items()[0],items()[scene]],1,e.currentTarget);
  addEventListener('hashchange',()=>switchProduct(byId(location.hash.slice(1)),false));
  addEventListener('keydown',e=>{
    if(e.defaultPrevented||e.altKey||e.ctrlKey||e.metaKey||document.querySelector('dialog[open]')||e.target.closest('input,select,textarea'))return;
    const dir=e.key==='ArrowLeft'?-1:e.key==='ArrowRight'?1:0;
    if(dir){
      e.preventDefault();const focused=strip.contains(document.activeElement);
      step(dir);
      if(focused)strip.querySelector('[aria-pressed=true]').focus({preventScroll:true});
    }
  });
  switchProduct(selected,false);
})();
