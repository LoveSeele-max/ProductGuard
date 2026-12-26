// Bind navigation only. Original course handlers own the labs, questions and handover text.
(() => {
  const byId=id=>document.getElementById(id);
  const toggle=byId('contents-toggle'),rail=toggle.closest('aside');
  function open(value){
    rail.classList.toggle('open',value);
    toggle.setAttribute('aria-expanded',String(value));
    if(value)rail.scrollTop=0;
  }
  toggle.addEventListener('click',()=>open(!rail.classList.contains('open')));
  document.addEventListener('click',e=>{
    if(!rail.classList.contains('open'))return;
    if(!rail.contains(e.target)||e.target.closest('a'))open(false);
  });
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&rail.classList.contains('open')){open(false);toggle.focus()}
    if(e.key==='/'&&!e.metaKey&&!e.altKey&&!e.ctrlKey&&byId('search')&&!e.target.closest('textarea,input,select,dialog')){
      e.preventDefault();byId('search').focus()
    }
  });
  rail.addEventListener('focusout',e=>{if(e.relatedTarget&&!rail.contains(e.relatedTarget))open(false)});
  const meter=byId('track');
  let raf=0;
  function report(){
    raf=0;
    const max=document.documentElement.scrollHeight-window.innerHeight;
    meter.style.transform='scaleX('+(max>0?Math.min(1,Math.max(0,scrollY/max)):0)+')';
  }
  function render(){if(!raf)raf=requestAnimationFrame(report)}
  addEventListener('scroll',render,{passive:true});
  addEventListener('resize',render);
  if(window.ResizeObserver)new ResizeObserver(render).observe(document.body);
  report();
  // Only add a Tab stop to material that actually scrolls horizontally.
  const scrollables=[...document.querySelectorAll('main .grid,main pre,main .mono, main .attgrid,main .plot,main .table-wrap, main .thumbs')];
  function syncOverflow(){
    scrollables.forEach(node=>{
      if(node.clientWidth&&node.scrollWidth>node.clientWidth+1&&['auto','scroll'].includes(getComputedStyle(node).overflowX)){
        node.tabIndex=0;
        if(!node.hasAttribute('aria-label')){
          node.setAttribute('role','group');node.setAttribute('aria-label','横向滚动查看'+(node.querySelector('table')?'完整表格':'完整内容'));
        }
      }else if(node.getAttribute('tabindex')==='0'){node.removeAttribute('tabindex')}
    })
  }
  if(window.ResizeObserver){
    const observer=new ResizeObserver(syncOverflow);
    scrollables.forEach(n=>observer.observe(n));
  }
  document.addEventListener('toggle',syncOverflow,true);
  addEventListener('resize',syncOverflow);
  document.fonts.ready.then(syncOverflow);
  if(byId('type-size')){
    let px=parseInt(getComputedStyle(document.body).getPropertyValue('--reading'),10);
    function resize(amount){
      px=Math.max(15,Math.min(21,px+amount));
      byId('type-size').textContent=px;document.body.style.setProperty('--reading',px+'px');
      byId('smaller').disabled=px<=15;byId('larger').disabled=px>=21;
    }
    byId('smaller').onclick=()=>resize(-1);byId('larger').onclick=()=>resize(1);
    byId('type-size').textContent=px;
  }
  // A click inspects the evidence without losing the current exercise or scroll position.
  document.addEventListener('click',e=>{
    const anchor=e.target.closest('figure a, .cards a, .thumbs a');
    if(!anchor||e.ctrlKey||e.metaKey||e.shiftKey||e.altKey||e.defaultPrevented||anchor.download)return;
    const img=anchor.querySelector('img');
    if(!img||!anchor.href.match(/\.(?:png|jpe?g|webp)$/i))return;
    const parent=anchor.closest('figure,.cards,.thumbs');
    const anchors=[...parent.querySelectorAll('a')].filter(a=>a.querySelector('img')&&a.href.match(/\.(?:png|jpe?g|webp)$/i));
    const arr=anchors.map(a=>({src:a.href,alt:a.querySelector('img').alt||a.textContent.trim()||'课程配图'}));
    const index=anchors.indexOf(anchor);
    if(index<0)return;
    e.preventDefault();PG.gallery(arr,index,anchor);
  });
})();
