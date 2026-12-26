/**
 * Optional WebP navigation previews. Run only on a fresh build, never on the PNG archive.
 * node web/previews.cjs <bundle-folder>        (requires sharp)
 * All evidence and download URLs still use their original PNGs.
 */
const fs=require('node:fs');
const path=require('node:path');
const sharp=require('sharp');
const root=path.resolve(process.argv[2]||'.');
if(fs.readFileSync(path.join(root,'.pg-site-v2'),'utf8').trim()!=='productguard-ui-v2'){
  throw Error('Expected a generated presentation folder');
}
async function encode(file,width) {
  const out=await sharp(file).resize({width,withoutEnlargement:true}).webp({quality:86,effort:5}).toBuffer();
  return 'data:image/webp;base64,'+out.toString('base64');
}
async function publish(){
  const gallery=path.join(root,'成片图库');
  const courses=path.join(root,'ProductGuard课程');
  const book=path.join(courses,'00-课程目录.html');
  const file=path.join(gallery,'index.html');
  const home=path.join(root,'index.html');
  let album=fs.readFileSync(file,'utf8'),landing=fs.readFileSync(home,'utf8'),catalog=fs.readFileSync(book,'utf8');
  const dataset=JSON.parse(album.match(/const data=(\{[^\n]+\});/)[1]);
  const thumbs={},covers={},topics={};
  for (const p of dataset.products) thumbs[p.item]=await encode(path.join(gallery,p.item,'kitchen.png'),180);
  const previews=path.join(root,'web-assets');
  fs.mkdirSync(previews,{recursive:true});
  async function illustration(original,name,size) {
    const webp=await encode(path.resolve(root,original),size);
    fs.writeFileSync(path.join(previews,name+'.webp'),Buffer.from(webp.split(',')[1],'base64'));
    return 'web-assets/'+name+'.webp';
  }
  for (const [,id] of landing.matchAll(/data-id="(\d{3})" data-name/g)){
    covers[id]={};
    for (const scene of ['source','kitchen','navy']){
      const input='成片图库/'+id+'/'+scene+'.png';
      const preview=await illustration(input,id+'-'+scene,680);
      covers[id][scene]=preview;
      landing=landing.replace('src="'+input+'"','src="'+preview+'"');
    }
  }
  for (const [src,name] of [['ProductGuard课程/assets/11/main/fixed.png','fixed'],['成片图库/081/kitchen.png','cup'],['ProductGuard课程/assets/01/072/target/raw.png','chair']]){
    topics[src]=await illustration(src,name,224);
    landing=landing.replace('src="'+src+'"','src="'+topics[src]+'"');
  }
  const tray=catalog.match(/<div class="tray">(.+?)<\/div>/s)[1];
  let order=0;
  for (const [,src] of tray.matchAll(/<img [^>]*?src="([^"]+\.png)"/g)) {
    // Keep course links relative so a course folder remains usable on its own.
    const image=await encode(path.join(courses,src),600);
    const thumb='assets/interface/lesson-'+(++order)+'.webp';
    fs.writeFileSync(path.join(courses,thumb),Buffer.from(image.split(',')[1],'base64'));
    catalog=catalog.replace('src="'+src+'"','src="'+thumb+'"');
  }
  if(!landing.includes('const covers={};')||!album.includes('const thumbs={};')) throw Error('Rebuild HTML before optimizing');
  fs.writeFileSync(home,landing.replace('const covers={};','const covers='+JSON.stringify(covers)+';'));
  fs.writeFileSync(file,album.replace('const thumbs={};','const thumbs='+JSON.stringify(thumbs)+';'));
  fs.writeFileSync(book,catalog);
  console.log('Web previews only:',Object.keys(thumbs).length,'thumbnails,',Object.keys(covers).length,'scene selectors');
}
publish().catch(err=>{console.error(err);process.exitCode=1})
