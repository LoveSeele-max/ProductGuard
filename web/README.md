# ProductGuard 展示网页

界面版本 v2 沿用 [v1 的模型、提示模板与实验记录](../docs/runs/qwen21-delivery.md)。[工作台布局](../app/studio.py)导入已冻结的 [demo.py](../app/demo.py) 中的请求、选区、恢复与下载函数。编辑器仍通过原来的队列执行。没有展示素材时也可以启动工作台。

## 本地使用

已经按 [Gradio 环境说明](../docs/runs/gradio-v1.md) 准备好推理环境和权重时，在项目根目录执行下列命令。

```bash
CUDA_VISIBLE_DEVICES=1 bash app/start.sh
```

工作台监听 [127.0.0.1:7860](http://127.0.0.1:7860/)。设置 `PG_UI_PORT` 可在其他本地端口预览。默认启动不控制其他服务。历史圆盒回放和场景小图取自已有实验，缺少对应文件时隐藏样例或显示文字选项。真实生成只由用户点击发起。

存在本地展示包时，同一个端口还可访问 [项目展示](http://127.0.0.1:7860/show/index.html)。展示页兼容直接打开本地 HTML。打开原图后可以缩放、移动、换图，按 Esc 返回。通过 HTTP 打开图库时可下载原始 PNG。直接打开离线 HTML 时，PNG 链接在新标签页打开，可另存原图。

| 页面 | 如何复核 |
| --- | --- |
| 项目展示 | 从香水实拍和深蓝成片开始，切到细节对比，依次查看瓶盖、标签与瓶底。新版 90 秒字幕视频包含历史成片回放与现场印字恢复 |
| 成片图库 | 按两景通过、通过一景、均未通过筛选。键盘左右键切换商品。展开实际指令查看本次生成参数 |
| 案例复盘 | 隐藏讲解后逐题写下判断，再展开核对。五个案例的草稿只保留在本页，刷新会清空 |
| 源码课程 | 搜索商品、函数或课节。支持调整阅读字号、行号跳转、手写、自测和模拟面试。课程中的源码快照与行号保留原实验版本 |
| 换景工作台 | 原图和输出可以分别查看，也可拖动分界线。点放大选区，在原图点两个对角，展开恢复印字。下载的内容取自对照区右图 |

## 从本地材料重建

本仓库提供界面源码。照片、成片、字幕视频、带素材的课程包及服务器工作目录不随仓库分发。下面的完整构建命令需要原项目的本地资料。单独运行编辑器不依赖课程包。

- `--project` 指向包含 `交付演示-v1`、`ProductGuard课程`、`Qwen21-源码伴读` 和详细源码解析 HTML 的根目录。重建已改版的教学页时从本地旧页备份读取课文。
- `--gallery` 是含原始索引、results.csv 和 16 个商品目录的交付报告。构建时逐一验证 32 份 PNG 摘要。
- `--out` 使用独立的空目录。上线前检查输出内容。仅将准备好的展示副本放到 `../productguard-workspace/presentations/v2`。此目录会通过回环地址提供文件，勿将原始工作区、私有日志或凭证放入其中。
- `--served` 将历史附件指向本机文件的图库路径转换为展示包内的相对路径。原始输入不变。

若项目资料中有 `展示素材-v2/03-录屏和母版/ProductGuard-90秒演示.mp4`，构建首页时会复制这一条字幕主片并优先播放。缺少文件或文件为空时，首页继续使用 `交付演示-v1` 下的原版。第 12 课仍播放当时的原始录屏。无字幕母版、口播稿、展示图和单独生成的概念插画都留在本地素材包。详见[镜头与口播时间轴](../docs/runs/productguard-media-v2.md)。

```bash
python web/build.py --project "$PG_MATERIALS" --gallery "$PG_GALLERY" \
  --out ../productguard-workspace/presentations/v2 --served
```

[构建脚本](build.py)只使用 Python 3.11 标准库。可选的 [WebP 预览](previews.cjs)依赖 Node 和 sharp，只处理导航缩略图。大图、课程证据与下载仍读取 PNG。下列命令需自行准备本地开发依赖，浏览器检查用 Playwright 和 Chrome。工作台仅需现有的 Gradio 环境。

```bash
node web/previews.cjs ../productguard-workspace/presentations/v2
node web/smoke.cjs ../productguard-workspace/presentations/v2
node web/smoke.cjs http://127.0.0.1:7860/show/
# 已准备 008 历史样例时，验证 CPU 恢复和连续选点
node web/studio-smoke.cjs http://127.0.0.1:7860/
python -m unittest discover -s tests -p 'test_web.py' -v
```

浏览器检查覆盖本地与 HTTP 导航、视频、拖动、键盘、16 件商品与图像下载、练习、课程检索和代码锚点，不提交生成任务。工作台单独验证连续选点。第一个角的坐标由会话暂存，避免第二次点击过早到达时被忽略。切换形状、清除选框、重新上传或回放都会清空待配对的点。原生交付报告仍可由 [report_delivery.py](../scripts/report_delivery.py) 输出独立图库，无需附带课程或讲义。旧版 `scripts/delivery.html` 用于查阅历史布局。

拉丁字体由本地的 Bricolage Grotesque 和 Public Sans 提供，许可见 [OFL.txt](OFL.txt)。中文优先使用系统安装的 Noto Sans SC、苹方或微软雅黑。
