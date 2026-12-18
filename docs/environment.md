# ProductGuard 数据准备与选样记录

2026-12-17 在 Linux 的 Ubuntu 24.04.3 LTS 上完成。仓库与 productguard-workspace 位于同一父目录。代码只在后者生成原始数据、清单和预览。

## 环境与复跑

使用独立的 Conda 环境 productguard，Python 3.11.17。NumPy 1.26.4、Pillow 11.3.0、PyArrow 21.0.0、SciPy 1.16.1。系统需有 DejaVu Sans 和 AR PL UMing 字体。双 RTX 5880 Ada，驱动 580.126.20。此次仅用 CPU，未改变 Qwen 服务。已补充推理依赖和 SDXL 权重，详见[候选底座准备记录](model-selection.md)。

新机器可先在仓库根目录执行以下命令。已有环境可直接跳过。

```bash
conda create -n productguard python=3.11.17 pip -y
conda run -n productguard python -m pip install -r requirements-data.txt
```

数据来自 [Finegrain Product Masks Lite 固定版本](https://huggingface.co/datasets/finegrain/finegrain-product-masks-lite/tree/17c618f809f87091e35533e0c4dacda065448d7d)。服务器直连超时，本次通过 Windows 系统代理下载并用 SCP 传输。复跑需要在 ../productguard-workspace/datasets/finegrain-17c618f8/ 放置两个文件。

- test-00000-of-00001.parquet 来自该版本的 data 子目录。文件大小 118228477 字节，SHA-256 为 09523852fe7b22f2f4c356ee209cd5384e18ecefdf512658e95ae1b0c7c42ad3。
- index.csv 是项目已有的 Finegrain-现成掩码索引.csv，SHA-256 为 f3bf5d20add0881f0605469fab2f1c096c7af2a7f5ac4752b0fc7ce9382cc6e4。

在当前服务器复跑以下命令会重新生成同名输出。只修改选样决策时可跳过 prepare_finegrain.py。

```bash
cd ~/projects/ProductGuard
source ~/miniconda3/etc/profile.d/conda.sh
conda activate productguard
python -m pip check
python scripts/prepare_finegrain.py
python scripts/select_finegrain.py
python -m unittest discover -s tests -v
```

## 筛选和边界

120 条 test 记录均与索引尺寸相符。保留原始图像和掩码字节，按解码后的 RGB 像素哈希得到 103 张不同原图。16 张原图有多个掩码，15 张各两个，1 张三个。掩码均为 L 模式 PNG，只有 0 和 255 两种值。逐页检查叠图确认 255 为目标前景，0 为背景。预览用青色标注前景，红线为轮廓。未逐像素修边。

筛选以单个完整、较不透明的目标为单位。原图中允许同时出现其他物体，只保留一个目标掩码，不合并同图掩码。检查了全部叠图和候选裁切图，排除明显遮挡、主体越界、镜面或透明材质、短边不足 1024 的记录。开发与留出没有重复的原图哈希，目视检查未发现明显同款跨组。哈希无法证明不同角度的商品身份。每条判断可在 configs 下的两份 CSV 中修改。

| 分组 | 件数 | 白底 | 棚景 | 实景 | 含细部件 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 开发 | 8 | 3 | 1 | 4 | 4 |
| 留出 | 16 | 4 | 0 | 12 | 12 |

背景与细部件为目视分类。实景包括手持、家居及卖场。样本偏向鞋包、家具与衣物，包装小字与瓶罐覆盖有限。桌椅与玩偶的物理尺度和倾斜摆放可能影响棚拍、厨房台面等场景适配，应与边缘缺陷分别记录。

- 开发集试跑次序为 079、040、103、043。按 v2.1.1，两模型均使用长边 1024 和强反光提示。
- 留出集预选 086、023、081、071、105、084 用于后续自动分割对照，当前尚未运行自动分割。
- core16_fraction 为长边缩至 1024 后，前景内侧欧氏距离大于 16 像素的面积占全部前景的比例，未做细部保护。072 折叠椅仅约 7.6%，适合检查窄连接。该比例不反映生成质量。

## 结果位置

以下均相对于 productguard-workspace。编号从原始 test 第 0 行开始。

- manifests/samples.csv 记录 24 件入选目标、分组、试跑/自动分割标记、路径和哈希。
- manifests/review.csv 记录 120 条取舍及理由。manifests/finegrain_audit.csv 记录尺寸、边框距离、像素哈希及同图行号。
- reports/finegrain/gallery.html 可离线浏览全部缩略图。dev.jpg 和 holdout.jpg 是两组对照总览。overlays 下有每条记录的叠图。请勿将图册、原图和权重直接提交至公开仓库。
