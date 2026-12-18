# ProductGuard

在固定位置和视角下，使用商品掩码重绘广告背景。先保留原生生成图 A，再从同一次解码生成核心回贴图 B，分别检查商品形状、包装文字和边缘。

## 数据和环境

使用 Python 3.11，在仓库根目录运行。代码和 productguard-workspace 是同级目录。数据、权重和生成图均在工作区，仓库只保留代码、配置和实验记录。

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

## 统一输入与掩码

运行 `python scripts/prepare_trial.py`。命令只读取开发集，输出到工作区 outputs/trial-v1/inputs。每件商品有 regions.png 诊断图和无损图层。geometry.csv 记录补边裁回坐标、固定 8/16/24 px 及局部调整后的核心占比。修改冻结配置时请切换 run 名称。

长边 1024，短边居中补至 16 的倍数，奇数余量放在右侧或下方。P 白色为商品，标准重绘掩码 M 为其反相，补边允许重绘。为减轻细部消失，局部带宽取 16 px 与 33×33 邻域最大内距的 65% 中的较小值。这是预设启发式，未在留出集调参。内部距离大于带宽的位置构成核心 K，B 图核心逐像素回贴原图，边带按内距除以局部带宽羽化，外部沿用 A。预览图为 8 位，计算使用浮点权重。M_open 与 weight 仅用于诊断，原生基线使用 M，不注入参考。
