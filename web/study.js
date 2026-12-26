(() => {
  const $=id=>document.getElementById(id);
  const cards=JSON.parse($('cases').textContent),photos=JSON.parse($('pictures').textContent);
  const slices=[
    null,
    [1380,494,2,34,460,0,456,456,['源图标签','原生换景','印字恢复后']],
    [1764,754,6,52,586,374,580,322,['参考图','无保护','固定位置保护','延后但固定','强制跟随','自适应保护']],
    [1584,582,6,54,526,0,520,520,['原始照片','木质厨房','深蓝展台']],
    [1350,450,0,0,450,0,450,450,['原图 · 价签 37,95','厨房 · 文字变化','展台 · 文字变化']]
  ];
  const study=['08-目标选择与对照实验.html#prompt','09-印字定位与局部恢复.html#label','11-空间对齐与重影复盘.html#double','12-交付验证与面试答辩.html#ledger','12-交付验证与面试答辩.html#price'];
  const stage=document.querySelector('.cases');
  let current=-1,practice=false;
  const sections=cards.map((c,n)=>{
    const btn=document.createElement('button');
    btn.innerHTML='<span>'+String(n+1).padStart(2,'0')+'</span>'+c.name;
    btn.setAttribute('aria-controls','story'+n);
    btn.onclick=()=>jump(n);
    $('chapters').append(btn);
    const section=document.createElement('section');section.id='story'+n;
    section.innerHTML='<div class="frames"></div>'+
      '<p class="case-credit"></p>'+
      '<div class="reading"><div class="question"><h2></h2><div class="practice-box" hidden>'+
      '<textarea rows="3" aria-label="我的判断" placeholder="写下你的判断，切换案例时会保留到本页关闭"></textarea>'+
      '<button type="button" class="reveal-answer">查看讲解</button></div><p class="answer"></p></div>'+
      '<aside><h3></h3><p></p></aside></div>';
    const q=sel=>section.querySelector(sel);
    q('h2').textContent=c.q;q('.answer').textContent=c.answer;
    q('h3').textContent=c.scope;q('aside p').textContent=c.explain;
    q('.case-credit').textContent=c.number+(slices[n]?'　'+c.images[0]
      .replace('下排三个变体','后三种方法').replace('左为原图，中为木质厨房，右为深蓝展台。','依次为原图、木质厨房和深蓝展台。'):'');
    const d=slices[n];
    const titles=d?d[8]:c.images;
    const pics=photos[n].map((src,i)=>({src,alt:c.images[i]}));
    const f=q('.frames');
    titles.forEach((title,i)=>{
      const frame=document.createElement('figure'),cap=document.createElement('figcaption');
      const zoom=document.createElement('button');
      zoom.type='button';zoom.className='look';zoom.setAttribute('aria-label','放大查看'+(d?'整组对照，':'')+title);
      const img=new Image();img.src=pics[d?0:i].src;img.alt=title;img.loading='lazy';img.decoding='async';
      if(d){
        const [w,h,x,y,dx,dy,pw,ph]=d;
        zoom.style.aspectRatio=pw+'/'+ph;
        img.style.cssText='width:'+(100*w/pw)+'%;height:'+(100*h/ph)+'%;left:'+(-100*(x+(i%3)*dx)/pw)+'%;top:'+(-100*(y+Math.floor(i/3)*dy)/ph)+'%;';
      }
      zoom.append(img);zoom.insertAdjacentHTML('beforeend','<span class="pg-zoom">'+PG.icon('expand')+'</span>');
      zoom.onclick=()=>PG.gallery(pics,d?0:i,zoom);
      cap.textContent=title;frame.append(zoom,cap);f.append(frame);
    });
    if(d)f.setAttribute('data-linked','');
    function conceal(hide) {
      q('.practice-box').hidden=!practice;
      q('.answer').hidden=q('aside').hidden=hide;
      q('.reading').classList.toggle('quiz-mode',practice);
      q('.reveal-answer').textContent=hide?'查看讲解':'收起讲解';
      q('.reveal-answer').setAttribute('aria-expanded',String(!hide));
    }
    q('.reveal-answer').onclick=()=>conceal(!q('.answer').hidden);
    stage.append(section);return {section,btn,conceal};
  });
  function jump(i,setHash=true) {
    if(i<0||i>=cards.length||current===i)return;
    current=i;const c=cards[i];
    if(setHash&&location.hash!=='#'+c.key){
      try{history.replaceState(null,'','#'+c.key)}catch{location.hash=c.key}
    }
    sections.forEach(({section,btn},j)=>{
      section.hidden=j!==i;btn.setAttribute('aria-pressed',String(j===i));
    });
    const chosen=sections[i].btn,rail=$('chapters');
    const off=chosen.offsetLeft;
    if(off<rail.scrollLeft||off+chosen.offsetWidth>rail.scrollLeft+rail.clientWidth)rail.scrollLeft=off+chosen.offsetWidth/2-rail.clientWidth/2;
    $('headline').textContent=c.title;
    $('observation').textContent=c.note.replace('对比上排中、右两张，再看下排。','对比无保护与固定位置保护。').replace('从左到右看','依次看');$('slide-index').textContent=(current+1)+' / '+cards.length;
    $('code-ref').href=c.ref;
    $('course-ref').href='../ProductGuard课程/'+study[i];
    $('prev').disabled=i===0;$('next').disabled=i===cards.length-1;
    document.title=c.name+' · 看图复盘 ｜ ProductGuard';
    PG.reveal(sections[i].section);
  }
  $('practice').onclick=()=>{
    practice=!practice;
    $('practice').setAttribute('aria-pressed',String(practice));
    $('practice').innerHTML=PG.icon(practice?'eye':'hide')+(practice?'显示全部讲解':'隐藏讲解练习');
    sections.forEach(item=>item.conceal(practice));
  };
  $('prev').onclick=()=>jump(current-1);$('next').onclick=()=>jump(current+1);
  const sync=()=>jump(Math.max(0,cards.findIndex((x,i)=>location.hash==='#'+x.key||location.hash==='#story'+i)),false);
  addEventListener('hashchange',sync);sync();
  addEventListener('keydown',e=>{
    if(e.defaultPrevented||document.querySelector('dialog[open]')||e.target.closest('textarea,input,select')||e.ctrlKey||e.altKey||e.metaKey)return;
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
      const wasTab=$('chapters').contains(document.activeElement);e.preventDefault();
      jump(current+(e.key==='ArrowRight'?1:-1));if(wasTab)sections[current].btn.focus({preventScroll:true});
    }
  });
})();
