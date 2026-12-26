/* Progressive enhancement for local files and the loopback preview. No analytics. */
(() => {
  'use strict';
  const $ = (s, p=document) => p.querySelector(s);
  const paths = @@icons@@;
  function icon(name) {
    return '<svg class="pg-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true">'+paths[name]+'</svg>';
  }
  const nav=$('.pg-top');
  if (nav) {
    const menu=$('.pg-menu',nav), panel=$('.pg-links',nav);
    function toggle(show) {
      menu.setAttribute('aria-expanded',String(show));
      menu.setAttribute('aria-label',show?'关闭导航':'展开导航');
      menu.innerHTML=icon(show?'close':'menu');
      panel.toggleAttribute('data-open',show);
    }
    menu.addEventListener('click',()=>toggle(!panel.hasAttribute('data-open')));
    document.addEventListener('click',e=>{
      if(panel.hasAttribute('data-open') && !menu.contains(e.target))toggle(false);
    },true);
    document.addEventListener('keydown',e=>{
      if(e.key==='Escape' && panel.hasAttribute('data-open')){toggle(false);menu.focus()}
    });
    nav.addEventListener('focusout',e=>{if(e.relatedTarget&&!nav.contains(e.relatedTarget))toggle(false)});
    menu.addEventListener('keydown',e=>{if(e.key==='Tab'&&!e.shiftKey&&panel.hasAttribute('data-open')){e.preventDefault();$('a',panel).focus()}});
    if (location.protocol==='http:'||location.protocol==='https:') {
      for (const a of document.querySelectorAll('a[data-open-studio]')) {a.href='/';a.removeAttribute('target')}
    }
  }

  let keyboard=false;
  window.addEventListener('pointerdown',()=>keyboard=false,true);
  window.addEventListener('keydown',()=>keyboard=true,true);
  function reveal(el) {
    if(!el||keyboard||matchMedia('(prefers-reduced-motion: reduce)').matches||!el.animate)return;
    el.getAnimations().forEach(a=>a.cancel());
    el.animate([{opacity:.65,transform:'translateY(3px)'},{opacity:1,transform:'none'}], {duration:200,easing:'cubic-bezier(.23,1,.32,1)'});
  }
  function split(root) {
    const range=$('input[type="range"]',root), rail=$('.pg-rail',root), overlay=$('img:nth-child(2)',root);
    const names=[...root.querySelectorAll('.pg-photo-label')];
    let id=null;
    function apply(value) {
      const x=Math.max(0, Math.min(100,Math.round(value)));
      range.value=String(x);
      range.setAttribute('aria-valuetext',names[0].textContent+' '+x+'%，'+names[1].textContent+' '+(100-x)+'%');
      overlay.style.clipPath='inset(0 0 0 '+x+'%)';rail.style.left=x+'%';
      const w=root.clientWidth;
      names.forEach((n,i)=>n.style.opacity=(((i?100-x:x)*w/100)<n.offsetWidth+28)?'0':'1');
      const knob=$('.pg-knob',rail),r=knob.offsetWidth/2+3;
      const pos=w*x/100;
      knob.style.left=(1+Math.max(r-pos,Math.min(0,w-pos-r)))+'px';
    }
    function move(e){const rect=root.getBoundingClientRect();if(rect.width)apply((e.clientX-rect.left)*100/rect.width)}
    root.addEventListener('pointerdown',e=>{
      if(id!==null||!e.isPrimary||e.button!==0||e.target.closest('button,a'))return;
      e.preventDefault();id=e.pointerId;root.setPointerCapture(id);range.focus({preventScroll:true});move(e);
    });
    root.addEventListener('pointermove',e=>{if(id===e.pointerId)move(e)});
    root.addEventListener('lostpointercapture',e=>{if(id===e.pointerId)id=null});
    root.addEventListener('pointerup',e=>{if(id===e.pointerId)id=null});
    range.oninput=()=>apply(range.value);
    if('ResizeObserver'in window) {
      const observer=new ResizeObserver(()=>apply(range.value));observer.observe(root);
      root._disconnect=()=>observer.disconnect();
    }
    apply(range.value);
    return apply;
  }

  const dlg=document.createElement('dialog');
  dlg.className='pg-view';
  dlg.setAttribute('aria-labelledby','pg-vname');
  function key(label,k,ico){return '<button type="button" class="round-key on-dark" aria-label="'+label+'" title="'+label+'" data-key="'+k+'">'+icon(ico)+'</button>'}
  dlg.innerHTML='<div class="pg-vtop"><strong id="pg-vname" aria-live="polite"></strong>'+key('关闭大图','close','close')+'</div>'+
    '<div class="pg-vstage"></div><div class="pg-vbottom">'+key('上一张','prev','prev')+
    '<span class="pg-vsep"></span>'+key('缩小','minus','minus')+
    '<button type="button" data-key="fit" class="pg-vreset" aria-label="复位缩放">100%</button>'+
    key('放大','plus','plus')+'<span class="pg-vsep"></span>'+key('下一张','next','next')+'</div>';
  document.body.append(dlg);
  const stage=$('.pg-vstage',dlg),caption=$('#pg-vname',dlg);
  const ctrl=key=>$('[data-key="'+key+'"]',dlg);
  let files=[],idx=0,origin=null,ratio=1,x=0,y=0,pan=null,pic,videoMode=false;
  function update(){
    if(!pic||!pic.naturalWidth)return;
    const w=stage.clientWidth,h=stage.clientHeight,fit=Math.min(w/pic.naturalWidth,h/pic.naturalHeight);
    const dx=Math.max(0,(pic.naturalWidth*fit*ratio-w)/2),dy=Math.max(0,(pic.naturalHeight*fit*ratio-h)/2);
    x=Math.max(-dx,Math.min(dx,x));y=Math.max(-dy,Math.min(dy,y));
    pic.style.transform='translate3d('+x+'px,'+y+'px,0) scale('+ratio+')';
    ctrl('fit').textContent=Math.round(ratio*100)+'%';
    ctrl('minus').disabled=ratio===1;ctrl('plus').disabled=ratio===6;
    stage.toggleAttribute('data-panned',ratio>1);
  }
  function zoom(n,cx=0,cy=0){
    const next=Math.max(1,Math.min(6,n));
    x=cx-(cx-x)*next/ratio;y=cy-(cy-y)*next/ratio;ratio=next;update();
  }
  function show(i){
    idx=(i+files.length)%files.length;
    const {src,alt}=files[idx];pan=null;x=0;y=0;ratio=1;
    caption.textContent=alt+(files.length>1?'　'+(idx+1)+' / '+files.length:'');
    pic=new Image();pic.alt=alt;pic.draggable=false;pic.onload=update;
    pic.onerror=()=>{caption.textContent='图片未载入，请检查本地素材是否齐全。'};
    pic.src=src;stage.replaceChildren(pic);
    ['prev','next'].forEach(k=>ctrl(k).hidden=files.length<2);
    dlg.querySelectorAll('.pg-vsep').forEach(el=>el.hidden=files.length<2);
    if(pic.complete)update();
  }
  function open(title,el){
    origin=el||document.activeElement;caption.textContent=title;
    document.documentElement.classList.add('pg-lock');
    dlg.toggleAttribute('data-video',videoMode);
    dlg.showModal();ctrl('close').focus({preventScroll:true});reveal(dlg);
  }
  function gallery(data,from=0,el){
    videoMode=false;files=data;open('',el);show(from);
  }
  function movie(src,el){
    videoMode=true;pic=null;
    const video=document.createElement('video');video.controls=true;video.playsInline=true;video.setAttribute('aria-label','ProductGuard 90 秒字幕演示');
    video.src=src;video.preload='metadata';
    video.addEventListener('error',()=>caption.textContent='找不到演示视频，请检查交付目录。');
    stage.replaceChildren(video);open(el?.dataset.movieTitle||'90 秒演示　·　原版录屏，等待段已加速',el);
    video.play().catch(()=>{});
  }
  dlg.addEventListener('close',()=>{
    const video=$('video',stage);if(video){video.pause();video.removeAttribute('src');video.load()}
    stage.replaceChildren();pic=null;files=[];pan=null;
    document.documentElement.classList.remove('pg-lock');
    if(origin?.isConnected)origin.focus({preventScroll:true});
  });
  ctrl('close').onclick=()=>dlg.close();
  ctrl('next').onclick=()=>show(idx+1);ctrl('prev').onclick=()=>show(idx-1);
  ctrl('plus').onclick=()=>zoom(ratio*1.5);ctrl('minus').onclick=()=>zoom(ratio/1.5);ctrl('fit').onclick=()=>zoom(1);
  dlg.addEventListener('keydown',e=>{
    if(videoMode||e.metaKey||e.ctrlKey||e.altKey)return;
    const dir={ArrowRight:'next',ArrowLeft:'prev','+':'plus','=':'plus','-':'minus','0':'fit'}[e.key];
    if(dir&&!ctrl(dir).hidden){e.preventDefault();e.stopPropagation();ctrl(dir).click()}
  });
  stage.addEventListener('wheel',e=>{
    if(!pic||e.ctrlKey||e.metaKey)return;
    e.preventDefault();const r=stage.getBoundingClientRect();
    zoom(ratio*Math.exp(-e.deltaY*.00175),e.clientX-r.left-r.width/2,e.clientY-r.top-r.height/2)
  },{passive:false});
  stage.addEventListener('pointerdown',e=>{
    if(!pic||pan||e.button!==0||!e.isPrimary)return;
    pan={id:e.pointerId,x:e.clientX,y:e.clientY,startX:x,startY:y};
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener('pointermove',e=>{
    if(pan?.id!==e.pointerId)return;
    x=pan.startX+e.clientX-pan.x;y=pan.startY+e.clientY-pan.y;update()
  });
  stage.addEventListener('pointerup',e=>{
    if(pan?.id!==e.pointerId)return;
    const dx=e.clientX-pan.x,dy=e.clientY-pan.y,r=stage.getBoundingClientRect();pan=null;
    if(Math.hypot(dx,dy)<6)zoom(ratio>1?1:2.5,e.clientX-r.left-r.width/2,e.clientY-r.top-r.height/2);
    else if(ratio===1&&Math.abs(dx)>Math.max(52,.12*r.width)&&Math.abs(dy)<Math.abs(dx)*.5&&files.length>1)show(idx-Math.sign(dx));
  });
  stage.addEventListener('lostpointercapture',()=>pan=null);
  window.addEventListener('resize',update);

  document.addEventListener('click',e=>{
    const btn=e.target.closest('[data-movie],[data-view],[data-compare-value]');
    if(!btn)return;
    if(btn.hasAttribute('data-movie')){e.preventDefault();movie(btn.href||btn.dataset.movie,btn);return}
    if(btn.hasAttribute('data-compare-value')){
      const range=$('#'+btn.dataset.for+' input');range.value=btn.dataset.compareValue;range.dispatchEvent(new Event('input'));return;
    }
    const grp=btn.closest('[data-album]')||btn;
    const keys=grp===btn?[btn]:[...grp.querySelectorAll('[data-view]')];
    gallery(keys.map(k=>({src:$('img',k).src,alt:k.dataset.view||$('img',k).alt})),keys.indexOf(btn),btn);
  });
  document.querySelectorAll('[data-split]').forEach(split);
  window.PG={icon,split,reveal,gallery,movie};
})();
