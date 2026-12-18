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
