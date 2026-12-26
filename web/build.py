"""Build the offline ProductGuard presentation without inference or network requests.

Use a new output folder. Course and sample files are separate from the repository.
"""
import argparse
import hashlib
import html
import json
from pathlib import Path
import re
from shutil import copy2, copytree
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
COURSE, EXAMPLES, GALLERY = "ProductGuard课程", "交付演示-v1", "成片图库"
MOVIE = "ProductGuard-90秒演示.mp4"
RECORDING = Path("展示素材-v2") / "03-录屏和母版" / MOVIE
ICON = json.loads((HERE / "icons.json").read_text(encoding="utf8"))
LICENSE = (HERE / "OFL.txt").read_text(encoding="utf8")
MARKER = "productguard-ui-v2"
esc = html.escape


def read(item):
    path = Path(item)
    return (path if path.is_absolute() else HERE / path).read_text(encoding="utf-8-sig")


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf8", newline="\n")


def icon(name):
    return '<svg class="pg-icon" viewBox="0 0 24 24" aria-hidden="true">' + ICON[name] + '</svg>'


def safe_json(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def template(text, **fields):
    def replace(m):
        key = m[1]
        return icon(key[2:]) if key.startswith('i:') else fields[key]
    return re.sub(r"@@([\w:-]+)@@", replace, text)


def nav(page, root):
    markup = template(read("nav.html"), root=root)
    return markup.replace(f'data-tab="{page}"', f'data-tab="{page}" aria-current="page"')


def css(*names):
    return "\n".join(read(key + ".css") for key in names)


def client():
    return template(read("common.js"), icons=safe_json(ICON))


def render(page, root, full=True, **fields):
    theme = f'<style>/* {MARKER} */\n' + css('font', 'base', page) + '\n</style>'
    credit = '<!--\n'+LICENSE.replace('--','- -')+'\n-->'
    header=nav(page, root)
    if not full:
        header=re.sub(r' *<div class="pg-links".*?</div>', '', header, flags=re.S)
        header=re.sub(r' *<button type="button" class="pg-menu".*?</button>', '', header, flags=re.S)
        header=header.replace('href="./index.html"', 'href="#pg-main"')
    return template(read(page + ".html"), root=root, nav=header,
                    footer=template(read("footer.html"), root=root), theme=credit+theme,
                    common="<script>\n"+client()+"\n</script>", **fields)


def render_gallery(data, root=None):
    """A native report also works without any of the companion showcase pages."""
    return render('gallery',root or './',full=bool(root),gallery=safe_json(data),galleryjs=read('gallery.js'))


def delivery_data(folder):
    doc = read(folder/"index.html")
    payload = re.search(r"const data\s*=\s*(\{[^\n]+\});",doc)
    if not payload:
        raise ValueError("Expected the original delivery gallery or an exported v2 gallery")
    data = json.loads(payload[1])
    if len(data['products'])!=16 or len(data['observations'])!=16:
        raise ValueError("Unexpected gallery size")
    return data


def home(data, *, recorded=False):
    photos=[]
    for item in ['105','083','023','109']:
        name=next(t['name'] for t in data['products'] if t['item']==item)
        photos.append(f'<a href="{GALLERY}/index.html#{item}" data-id="{item}" data-name="{esc(name)}">'
                     f'<div><img src="{GALLERY}/{item}/kitchen.png" alt="{esc(name)}，木质厨房" width="1024" height="1024" loading="lazy"></div>'
                     f'<strong>{esc(name)}{icon("external")}</strong></a>')
    movie = RECORDING if recorded else Path(EXAMPLES) / MOVIE
    title = ("90 秒演示　·　历史换景回放与现场印字恢复" if recorded
             else "90 秒演示　·　原版录屏，等待段已加速")
    return render("home", "./", prints="".join(photos),
                  movie=movie.as_posix(), movie_title=title)


def copy_media(demo, archive, out):
    for name in ["115.png","demo115-preview.png","115-原生换景.png",MOVIE]:
        (out/EXAMPLES).mkdir(exist_ok=True)
        copy2(demo/name,out/EXAMPLES/name)
    import csv
    rows=list(csv.DictReader((archive/"results.csv").read_text(encoding="utf-8-sig").splitlines()))
    if len(rows)!=32 or len({(r["item"],r["scene"]) for r in rows})!=32:
        raise ValueError("Incomplete results")
    for r in rows:
        if not re.fullmatch(r'\d{3}',r['item']) or r['scene'] not in ('kitchen','navy'):
            raise ValueError("Invalid gallery record")
        k=r['item']
        (out/GALLERY/k).mkdir(parents=True, exist_ok=True)
        filename=r['scene']+'.png'
        path=archive/k/filename
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r['output_sha256']:
            raise ValueError(f'Changed file {path}')
        copy2(path,out/GALLERY/k/filename)
        if r['scene']=='kitchen':
            for n in ('source.png','pair.png'):
                copy2(archive/k/n,out/GALLERY/k/n)
    for n in ('results.csv','cupcheck.png','chaircheck.png','text086.png','text099.png','dc105.png'):
        if (archive/n).exists():
            copy2(archive/n,out/GALLERY/n)


def study(demo):
    original=read(demo/'看图复盘.html')
    cards=json.loads(read('cases.json'))
    saved=re.search(r'<script type="application/json" id="pictures">(.*?)</script>',original,re.S)
    if saved:
        photos=json.loads(saved[1])
    else:
        photos=[re.findall(r'<img [^>]*src="(data:image/png;base64,[^"]+)"',part)
                for part in re.findall(r'<section id="story\d+".+?</section>',original,re.S)]
    if [len(items) for items in photos]!=[3,1,1,1,1]:
        raise ValueError('Could not match the historical five cases')
    for batch in photos:
        for url in batch:
            if not re.fullmatch(r'data:image/png;base64,[A-Za-z0-9+/=]+',url):
                raise ValueError('Invalid PNG')
    return render('study','../',cases=safe_json(cards),pictures=safe_json(photos),
                  studyjs=read('study.js'))


def source_page(text, href):
    # Keep the text and anchors of every source line byte-for-byte.
    css_link=f'<link rel="stylesheet" href="{href}view-source.css">'
    script=f'<script src="{href}view-source.js" defer></script>'
    text=re.sub(r'<!-- pg-source -->.*?<!-- /pg-source -->','',text,flags=re.S)
    return text.replace('</style>', '</style><!-- pg-source -->'+css_link+script+'<!-- /pg-source -->',1)


def assets(out, names):
    out.mkdir(parents=True,exist_ok=True)
    for name in names:
        copy2(HERE/name, out/name)


def course_landing(text):
    original=re.search(r'<header>(.*?)</header>',text,re.S)
    parts=original[1]
    tray=re.search(r'<div class="tray">.*?</div>',parts,re.S)[0]
    info=re.search(r'<p class="intro">.*?</p>',parts,re.S)[0]
    entry=re.search(r'<div class="entry">.*?</div>',parts,re.S)[0].replace('从第 1 课开始 →','从第 1 课开始'+icon('arrow'))
    title=re.search(r'<h1>.*?</h1>',parts,re.S)[0]
    search=parts[parts.index('<div role="search"'):]
    search=search.replace('class="lookup">','class="lookup">'+icon('search'))
    lead=('<header class="learning-lead"><div class="learning-brief">'+title+
          '<div class="counts">12 节源码课<span>88 道自测</span><span>17 道面试题</span></div>'+info+entry+
          '</div>'+tray+'</header>')
    return text.replace(original[0],'<div class="finder">'+search+'</div>',1).replace('<div class="wrap">',lead+'<div class="wrap">',1)


def source_html(project, file):
    doc = read(file)
    if MARKER not in doc:
        return doc
    # A previous in-place publication keeps its originals in the local backup.
    # Read just this one member. No extraction, network or Git operation.
    path = project / '网页存档' / '改版前-20261226' / 'ProductGuard-历史页面.zip'
    if not path.is_file():
        raise ValueError(f'Original course HTML needed for {file.name}. Supply the v1 project folder.')
    with ZipFile(path) as archive:
        return archive.read(file.relative_to(project).as_posix()).decode("utf-8-sig")


def courses(source, out):
    dest=out/'assets'/'interface'
    assets(dest,['font.css','OFL.txt','base.css','course.css','course.js','view-source.css','view-source.js'])
    put(dest/'common.js',client())
    # Make repeated updates from the frozen original, not an already styled page.
    for f in sorted(source.glob("*.html")):
        base=source_html(source.parent, f)
        home=f.name.startswith("00-")
        cls='school syllabus' if home else 'school lesson'
        csslinks=''.join(f'<link rel="stylesheet" href="assets/interface/{n}.css">' for n in ('font','base','course'))
        text=base.replace('</head>',f'<!-- {MARKER} -->{csslinks}</head>',1)
        text=text.replace('<body id="start">',f'<body id="start" class="{cls}">'+nav('course','../')+'<div id="track" aria-hidden="true"></div>',1)
        text=text.replace('<main>','<main id="pg-main">',1)
        # One navigation bar site-wide. The lesson nav and anchors below remain intact.
        text=re.sub(r'<aside><a class="brand".*?<div class="caption">', '<aside><div class="caption">',text,count=1,flags=re.S)
        anchor='课程目录' if home else '本课目录'
        crumb=(icon('book')+'源码课程') if home else (icon('back')+'全部课程')
        href='#start' if home else '00-课程目录.html'
        toolbar=('<div class="lesson-bar"><a href="'+href+'">'+crumb+'</a>'
                 '<button type="button" id="contents-toggle" aria-expanded="false" aria-controls="inner-links">'+
                 icon('list')+anchor+icon('chevron')+'</button></div>')
        text=text.replace('<aside>', '<aside>'+toolbar, 1).replace('<nav aria-label=', '<nav id="inner-links" aria-label=',1)
        if home:
            text=course_landing(text)
            text=text.replace('href="assets/12/demo.mp4"', 'href="assets/12/demo.mp4" data-movie')
            text=text.replace('<div class="meta">','<div class="meta"><a href="../ProductGuard-Qwen-Image-2.1-详细源码解析.html">原版源码手册 ↗</a>',1)
        else:
            text=re.sub(r'<div class="eyebrow">.*?</div>',
                        '<div class="lesson-info"><span>第 '+str(int(f.name[:2]))+' 课</span><span>共 12 课</span>'
                        '<a href="#lab">实操</a><a href="#handwrite">手写</a><a href="#quiz">自测</a></div>',
                        text,count=1,flags=re.S)
            text=text.replace('</nav>','</nav><div class="type-controls"><span>阅读字号</span>'
                              '<button id="smaller" type="button" aria-label="减小字号">'+icon('minus')+'</button>'
                              '<output id="type-size" aria-label="当前字号">17</output>'
                              '<button id="larger" type="button" aria-label="增大字号">'+icon('plus')+'</button></div>',1)
        text=text.replace('</body>','<script src="assets/interface/common.js"></script>'
                          '<script src="assets/interface/course.js"></script></body>',1)
        put(out/f.name,text)
    for f in (source/'assets').rglob('*.html'):
        path=out/f.relative_to(source)
        prefix='../'*(len(path.relative_to(out/'assets').parts)-1)
        put(path,source_page(read(f),prefix+'interface/'))


def reader(project,out):
    manual="ProductGuard-Qwen-Image-2.1-详细源码解析.html"
    guide='Qwen21-源码伴读'
    text=source_html(project, project/manual)
    copytree(project/guide,out/guide,dirs_exist_ok=True)
    dest=out/guide/'interface'
    assets(dest,['font.css','OFL.txt','base.css','reader.css','view-source.css','view-source.js'])
    put(dest/'common.js',client())
    for f in (project/guide).glob("*.html"):
        put(out/guide/f.name,source_page(read(f),'interface/'))
    links=''.join(f'<link rel="stylesheet" href="{guide}/interface/{n}.css">' for n in ('font','base','reader'))
    text=text.replace('</style>','</style><!-- '+MARKER+' -->'+links,1)
    body=nav('course','./')+'<div id="pg-main"></div>'
    text=text.replace('<header>',body+'<header>',1)
    text=text.replace('<pre>', '<pre tabindex="0" aria-label="代码片段">')
    text=text.replace('<div class="wide">', '<div class="wide" role="group" tabindex="0" aria-label="数据表格">')
    text=text.replace('</html>',f'<script src="{guide}/interface/common.js"></script></html>',1)
    put(out/manual,text)


def build(project, archive, out, only=None, *, served=False):
    project,archive,out=map(lambda p:p.resolve(),(project,archive,out))
    if (project==out or project in out.parents or archive==out or archive in out.parents
            or out in project.parents or out in archive.parents):
        raise ValueError('Build outside both inputs')
    stamp=out/'.pg-site-v2'
    if out.exists() and any(out.iterdir()) and not stamp.exists():
        raise ValueError('Destination must be empty or contain a previous build')
    out.mkdir(parents=True,exist_ok=True)
    put(stamp, MARKER+"\n")
    demo=project/EXAMPLES
    data=delivery_data(archive)
    # Only the subtitled cut belongs in the presentation. The raw takes,
    # voiceover materials and concept art stay outside the served directory.
    recording = project / RECORDING
    include = recording.is_file() and recording.stat().st_size > 0
    if include and (not only or 'media' in only or 'home' in only):
        (out / RECORDING).parent.mkdir(parents=True, exist_ok=True)
        copy2(recording, out / RECORDING)
    if not only or 'media' in only:
        copy_media(demo,archive,out)
        copytree(project/COURSE,out/COURSE,dirs_exist_ok=True)
    if not only or 'home' in only:
        put(out/'index.html', home(data, recorded=include))
    if not only or 'gallery' in only:
        put(out/GALLERY/'index.html',render_gallery(data,'../'))
    if not only or 'study' in only:
        put(out/EXAMPLES/'看图复盘.html', study(demo))
    if not only or 'course' in only:
        courses(project/COURSE,out/COURSE)
    if not only or 'reader' in only:
        reader(project,out)
    # Do not publish a machine-specific link from a historical Markdown attachment.
    reports = (out/COURSE/'assets'/'02').glob('report.md*') if served else ()
    for report in reports:
        body = read(report)
        redacted = re.sub(r'file:///[^)]*/ProductGuard-Qwen21-交付验证-v1/', '../../../成片图库/', body)
        if body != redacted:
            put(report, redacted)
    print("Built", out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('project','gallery','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--only',nargs='+',choices=['media','home','study','gallery','course','reader'])
    parser.add_argument('--served', action='store_true',
                        help='Replace machine-specific gallery paths in the served copy of the v1 report')
    args=parser.parse_args()
    build(args.project,args.gallery,args.out,args.only,served=args.served)
