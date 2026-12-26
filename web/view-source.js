(() => {
 const head=document.querySelector('header'),lines=document.querySelectorAll('main>div[id^="L"]');
 if(!head||!lines.length)return;
 const control=document.createElement('form');
 control.id='pg-findline';
 control.innerHTML='<input aria-label="代码行号" type="number" required min="1" max="'+lines.length+'" placeholder="行号"><button type="submit">跳转</button>';
 head.insertBefore(control,head.querySelector('nav'));
 const target=()=>document.getElementById(location.hash.slice(1));
 control.addEventListener('submit',e=>{
   e.preventDefault();const id='L'+Number(control.querySelector('input').value);
   if(!document.getElementById(id))return;
   if(location.hash!=='#'+id)location.hash=id;
   else target().scrollIntoView({block:'start'});
 });
 function measure(){document.body.style.setProperty('--pg-header-height',head.offsetHeight+18+'px')}
 measure();
 if(window.ResizeObserver)new ResizeObserver(measure).observe(head);
 window.addEventListener('load',()=>{if(target())target().scrollIntoView({block:'start'})},{once:true});
})();
