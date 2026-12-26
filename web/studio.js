// Uses only fixed, local preview data. Native Gradio buttons still own all Python actions.
() => {
  if (window.pgStudioReady) return;
  window.pgStudioReady=true;
  const $=q=>document.querySelector(q);
  function updateSide(value){
    const frame=$('#compare');
    if (!frame)return;
    frame.dataset.side=value;
    document.querySelectorAll('[data-pg-side]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.pgSide===value)));
  }
  function menu(open){
    const nav=$('#pg-links'),btn=$('.pg-menu');
    if(!nav||!btn)return;
    nav.toggleAttribute('data-open',open);
    btn.setAttribute('aria-expanded',String(open));btn.setAttribute('aria-label',open?'收起导航':'展开导航');
    btn.innerHTML=open?'@@i:close@@':'@@i:menu@@';
  }
  document.addEventListener('click',e=>{
    const btn=e.target.closest('[data-pg-side]');
    if(btn)updateSide(btn.dataset.pgSide);
    if(e.target.closest('.pg-menu'))menu(!$('#pg-links')?.hasAttribute('data-open'));
    else if($('#pg-links[data-open]'))menu(false);
    if(e.target.closest('#photo-size')){
      const row=$('#source-row'),control=$('#photo-size');
      const expanded=row.classList.toggle('large-photo');
      control.setAttribute('aria-pressed',String(expanded));
      control.textContent=expanded?'缩小原图':'放大选区';
      requestAnimationFrame(()=>{
        window.dispatchEvent(new Event('resize'));
        row.scrollIntoView({block:'nearest'});
      });
    }
  });
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&$('#pg-links[data-open]')){menu(false);$('.pg-menu').focus()}
  });
  let lastStatus='';
  const sync=()=>{
    const status=$('#result-state'),cmp=$('#compare'),p=$('#photo');
    if(!status||!p||!cmp)return;
    const available=!!cmp.querySelector('img[data-testid=imageslider-image]');
    const restored=!!$('#zoom img');
    const next=status.textContent.trim()+':'+available+':'+restored;
    if(next===lastStatus)return;
    lastStatus=next;
    status.setAttribute('role','status');
    const title=$('#compare-title');
    if(title)title.textContent=restored?'印字恢复对照':'换景对照';
    const group=$('.pg-views');
    if(group){
      group.hidden=!available;
      group.querySelector('[data-pg-side=left]').textContent=restored?'原生图':'原图';
      group.querySelector('[data-pg-side=right]').textContent=restored?'恢复图':'成片';
    }
    const desc=restored?['原生换景','恢复后的图片']:['原始照片','换景后的图片'];
    cmp.querySelectorAll('img[data-testid=imageslider-image]').forEach((node,i)=>node.alt=desc[i]||'换景图');
    const image=cmp.querySelector('img[data-testid=imageslider-image]');
    if(image){
      const fit=()=>{
        if(image.naturalHeight&&image.isConnected)cmp.style.setProperty('--pg-im-ratio',image.naturalWidth/image.naturalHeight);
      };
      if(image.complete)fit();else image.addEventListener('load',fit,{once:true});
    }
    const photo=p.querySelector('img');if(photo)photo.alt='当前商品照片，可点选两个对角设置标签';
    const hint=$('#empty-hint');if(hint)hint.hidden=available;
    const save=$('#save-png');if(save)save.toggleAttribute('data-empty',!available);
    const size=$('#photo-size');if(size)size.hidden=!photo;
    updateSide('both');
  };
  const init=()=>{
    const root=$('#pg-main');
    if(!root){setTimeout(init,100);return}
    let queued=false;
    const observer=new MutationObserver(()=>{
      if(!queued){queued=true;requestAnimationFrame(()=>{queued=false;sync()})}
    });
    observer.observe(root,{subtree:true,childList:true,attributes:true,attributeFilter:['src'],characterData:true});sync()
  };
  init();
}
