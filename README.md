# ProductGuard · 商品图像编辑

基于 Qwen-Image 2.1 与 Diffusers 的本地研究原型。上传商品照片，指定要保留的商品和广告场景，一次生成一张图。对近正视、浅底深字的包装，可手选原图标签，自动定位到成片并随新光色融合。匹配有歧义时保留原生结果。

[技术复盘与算法取舍](docs/learning/editing-retrospective.md) · [单次推理源码导读](docs/learning/qwen21-source.md) · [应用说明](docs/runs/gradio-v1.md) · [主线与交付路线](docs/plans/roadmap.md)

| 可以直接查看的实现 | 对应证据 |
|---|---|
| [照片预处理与目标指定](src/productguard/editor.py) → [Qwen 推理](scripts/run_qwen21.py) | [四件困难商品的指令对照](docs/runs/qwen21-target.md) |
| [多尺度印字配准与局部融合](src/productguard/compositing/label.py) · 应用可选 | [两款商品、两种光照](docs/runs/qwen21-scenes.md)，4 次恢复均未修改融合掩码外的像素 |
| [局部去噪修正](src/productguard/sampling/relight.py) → [中间预测配准](src/productguard/sampling/alignment.py) · 仅研究 | [六件跨商品验证](docs/runs/qwen21-transfer.md)和[重影消融](docs/runs/qwen21-alignment.md)未显示稳定收益，默认关闭 |

## 新版展示与工作台

[展示页与复现说明](web/README.md) · [录屏与口播时间轴](docs/runs/productguard-media-v2.md) · [工作台界面](app/studio.py) · [本地网页构建](web/build.py) · [浏览器检查](web/smoke.cjs)

工作台支持原图、滑动对比和成片三种预览，保留原图选区、印字恢复与 PNG 下载。准备好本地展示材料后，[项目首页](http://127.0.0.1:7860/show/index.html) 可进入双场景图库、五组案例和 12 节源码课程。仓库不包含商品照片和生成素材。界面 v2 继续复用冻结的 v1 编辑函数，未增加实验或调整生成参数。

## 冻结交付 · v1

[冻结方案](docs/runs/qwen21-delivery-protocol.md) · [32 张留出成片的逐项结果](docs/runs/qwen21-delivery.md) · [面试复盘](docs/learning/delivery-interview.md) · [应用说明](docs/runs/gradio-v1.md)

默认使用原图单次换景，支持可选的印字恢复。本次验证仅运行原生单次流程，未启用印字恢复。16 件商品各两个场景，32 张全部生成，16 张通过本轮目视检查。主要失败是缺少合理支撑、可读文字损坏和指定物体残留。单种子，未做独立人工盲评。自适应去噪保护已暂停。

在已按[部署说明](docs/runs/qwen21.md)准备本地权重和推理环境，且按[界面说明](docs/runs/gradio-v1.md)安装独立 Gradio 环境后，从仓库根目录启动。默认只监听本机，普通模式不切换现有服务。

```bash
CUDA_VISIBLE_DEVICES=1 bash app/start.sh
```

远程部署可从本机运行 `ssh -N -L 127.0.0.1:7860:127.0.0.1:7860 lab-gpu`，再打开 [Gradio](http://127.0.0.1:7860/)。先试清晰单品。如有多件商品，分别填写目标和待移除物体。下载前放大检查商标、规格和接触位置。模型权重、原始照片、成片和录屏均留在本地研究环境。

## 不下载模型，先验证印字恢复

使用 Python 3.11 的独立环境，在仓库根目录运行以下命令。测试以合成标签检查平移、尺度变化、重复候选拒绝、融合区域外像素与透明通道保持。共 8 项，包含两项场景请求配置检查。无需 GPU、商品照片或模型权重。

```bash
python -m pip install numpy==2.4.6 Pillow==13.0.0
python -m unittest discover -s tests -p "test_label.py" -v
python -m unittest discover -s tests -p "test_scenes.py" -v
```

完整测试中的 [Finegrain 集成检查](tests/test_finegrain.py)还需要本地数据与抽取清单，准备步骤见下文。图像模型、界面和历史实验使用独立环境。

## 研发与证据索引

[实习项目计划 v2.2](docs/plans/plan-v2.2.md) · [四周任务清单 v2.2](docs/plans/tasks-v2.2.md) · [Qwen-Image 2.1 部署与验证](docs/runs/qwen21.md) · [六件深蓝对照与目标点名](docs/runs/qwen21-dev.md) · [目标选择与 JudgeGate 复核](docs/runs/qwen21-target.md) · [T3 构图与预算](docs/runs/qwen21-t3.md)

[008 圆盒印字恢复实验与使用说明](docs/runs/qwen21-label.md) · [局部恢复模块](src/productguard/compositing/label.py)

[暖灰棚拍与浴室窗光 · 圆形及矩形印字恢复](docs/runs/qwen21-scenes.md)

[图像条件、去噪与印字恢复对照](docs/runs/qwen21-control.md) · [Qwen 采样控制](src/productguard/sampling/qwen21.py) · [笔画恢复](src/productguard/compositing/print_detail.py)

[局部保真与新光照 · 实验结果](docs/runs/qwen21-relight.md) · [局部去噪](src/productguard/sampling/relight.py) · [印刷面减影](src/productguard/compositing/paper.py)

[六件商品跨品类验证](docs/runs/qwen21-transfer.md) · [固定参数与选区](configs/qwen21-transfer.json) · [配对推理](scripts/run_transfer.py)

[空间对齐与自适应保护实验](docs/runs/qwen21-alignment.md) · [中间预测与采样](src/productguard/sampling/alignment.py) · [区域配准](src/productguard/sampling/registration.py)

[008 三行说明验证 · 暂停自适应去噪保护](docs/runs/qwen21-lines.md)

## 运行单次编辑

[Gradio 启动与使用说明](docs/runs/gradio-v1.md) · [当前工作台](app/studio.py) · [原始事件处理](app/demo.py) · [编辑与印字保护](src/productguard/editor.py)

## 源码学习

[从 072 折叠椅跟读 Qwen-Image 2.1](docs/learning/qwen21-source.md) · [CPU 伴读脚本](scripts/trace_qwen21.py)

## 掩码重绘与历史实验

[SDXL development results](docs/runs/sdxl-dev.md) · [Candidate configuration](configs/sdxl-candidate.json)

## 数据准备、完整测试与历史实验环境

以下命令用于数据和历史重绘实验。Qwen 主线使用[独立推理依赖](requirements-qwen21.txt)和[部署流程](docs/runs/qwen21.md)。使用 Python 3.11，在仓库根目录运行。代码和 productguard-workspace 是同级目录。数据、权重和生成图均在工作区，仓库只保留代码、配置和实验记录。

```bash
conda create -n productguard python=3.11 pip -y
conda activate productguard
python -m pip install -r requirements-inference.txt
data=../productguard-workspace/datasets/finegrain-17c618f8
mkdir -p "$data"
cp configs/finegrain_index.csv "$data/index.csv"
# 按 docs/environment.md 放入固定版本 Parquet
python scripts/prepare_finegrain.py
python scripts/select_finegrain.py
python -m unittest discover -s tests -v
```

[数据说明](docs/environment.md) · [候选模型和下载条件](docs/model-selection.md)

使用模型前请阅读各自许可。下载命令按 configs/models.lock.json 固定版本，FLUX Fill 需要先完成官方授权与登录。

```bash
python scripts/prepare_models.py sdxl --download
python scripts/check_inpaint.py --load sdxl
```

## 历史重绘实验的输入与掩码

运行 `python scripts/prepare_trial.py`。命令只读取开发集，输出到工作区 outputs/trial-v1/inputs。每件商品有 regions.png 诊断图和无损图层。geometry.csv 记录补边裁回坐标、固定 8/16/24 px 及局部调整后的核心占比。修改冻结配置时请切换 run 名称。

长边 1024，短边居中补至 16 的倍数，奇数余量放在右侧或下方。P 白色为商品，标准重绘掩码 M 为其反相，补边允许重绘。为减轻细部消失，局部带宽取 16 px 与 33×33 邻域最大内距的 65% 中的较小值。这是预设启发式，未在留出集调参。内部距离大于带宽的位置构成核心 K，B 图核心逐像素回贴原图，边带按内距除以局部带宽羽化，外部沿用 A。预览图为 8 位，计算使用浮点权重。M_open 与 weight 仅用于诊断，原生基线使用 M，不注入参考。

## 历史重绘实验的开发集基线

完成输入准备和权重校验后，在一张空闲显卡上运行。模型仅从本地读取。

```bash
python scripts/run_trial.py sdxl
python scripts/report_trial.py sdxl
```

FLUX 试跑时将两条命令中的 sdxl 改为 fill。两条管线共用开发集、种子、提示和画布。同一整数种子不意味着不同模型使用相同噪声。每次保存实际噪声与首步前状态。任务按商品串行执行，已完成且哈希一致时跳过。若某项失败，先把失败目录改名归档，保留日志，再以同一配置重试。

[SDXL 试跑记录](docs/runs/sdxl.md) · [逐件数据](docs/runs/sdxl.csv) · [输入几何](docs/runs/geometry.csv)

## 配对复核

双模型试跑完成后运行 `python scripts/compare_trial.py`，核对两套输入和输出、复算 FLUX 的初始噪声打包，生成六列对照图。此步骤不调用生成模型。

[首轮比选记录](docs/runs/paired.md) · [FLUX 逐件数据](docs/runs/fill.csv)

[SDXL structure ablation: four matched items, six paths](docs/runs/structure.md)

[SDXL negative-space and background guidance study](docs/runs/negative-space.md)
