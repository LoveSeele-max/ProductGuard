# Qwen-Image 2.1 本地部署与首图验证

2026-12-19 · v2.2 · qwen21-dev-v1 · 仅开发样本 072。采用本地按需加载，一次执行一项，不开常驻图像服务。原有 SDXL 和 FLUX 环境保留。未安装 Edit-2511。

## 环境与权重

- Linux x86_64，Python 3.11.17，PyTorch 2.7.1+cu126，Torchvision 0.22.1+cu126，Diffusers 0.42.0，Transformers 5.17.0，Accelerate 1.16.0。使用独立环境和 [pip 依赖快照](../../requirements-qwen21.txt)。
- [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1/tree/d26bb61231c349cf6b7896fa83353113880e1ba3) 固定版本 d26bb61231c349cf6b7896fa83353113880e1ba3。[锁定清单](../../configs/models.lock.json)中 qwen21 共 26 个文件，33,131,615,131 字节。其中 7 个 safetensors 权重文件合计 33,115,613,408 字节。
- 服务器实际从 [ModelScope](https://modelscope.cn/models/Qwen/Qwen-Image-2.1) 分段下载。文本编码器和 VAE 对应 66d272689d7420e93994c642cbc35107b48f05eb，Transformer 对应 359ec3f6ddda04d299fbfe4a2ceaddd0ff5e4d82。首次使用前者获取 Transformer 的两个分片，文件大小相同但 SHA-256 不匹配，已排除并按后者重新下载。LICENSE、README、VAE 与 Transformer 配置从固定的官方 Hub 版本取得。按 Hugging Face 清单逐文件比对大小和摘要，LFS 使用 SHA-256，普通文件使用 Git blob ID。
- [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/LICENSE) 将使用限定在非商业研究和评估。这里仅验证离线推理，未部署对外 API，不分发模型或数据。

## 复跑

在仓库根目录执行。已有环境跳过创建和安装。首次获取模型的命令需要能连接官方 Hub。已校验的本地权重可跳过下载。

```bash
conda create -n productguard-qwen python=3.11 pip -y
conda activate productguard-qwen
python -m pip install -r requirements-qwen21.txt
python -m pip check
python scripts/prepare_models.py qwen21 --download
```

先用原 productguard 环境按 [README](../../README.md) 准备数据并执行 `python scripts/prepare_trial.py`。要求与已归档的 [geometry.csv](geometry.csv) 中 PNG 摘要一致。下列命令在 productguard-qwen 中运行。首条只校验模型，第二条检查输入与模型并在 CPU 上加载，第三条在一张空闲的 GPU 上运行。脚本不会自动停用其他服务。

```bash
conda activate productguard-qwen
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
python scripts/prepare_models.py qwen21
CUDA_VISIBLE_DEVICES="" python scripts/run_qwen21.py --load
CUDA_VISIBLE_DEVICES=1 python scripts/run_qwen21.py --item 072 --variant Q1 --run
```

输出位于同级工作区 `productguard-workspace/outputs/qwen21-dev-v1/072/Q1/`。raw_canvas.png 是原生画布，raw.png 是按原始几何裁回的图片，record.json 记录输入、输出及脚本摘要、配置、状态与成本。目录已存在时会拒绝覆盖。复测时先单独归档原目录，涉及配置变更时另取运行名称。显存不足可在复测时显式传 `--offload`，需单列记录。

## 验收记录

[配置](../../configs/qwen21.json)和[推理脚本](../../scripts/run_qwen21.py)使用一张折叠椅原图和一句中文换景指令，种子 2026121807。固定 batch 1、BF16、true_cfg_scale 1、KV cache 开启。未回贴、未额外输入掩码或背景参考，未修改去噪状态。

> 将图中商品的背景换成深蓝色渐变背景，商品放在有轻微倒影的亮面深蓝色展台上，右侧有冷色轮廓光。

26 个文件全部校验通过，CPU 离线加载 5 个组件。单张 RTX 5880 Ada、无 CPU 卸载，FlowMatchEulerDiscreteScheduler。依赖检查通过，原环境 13 项单元测试通过。

| 项目 | 本次记录 |
|---|---|
| 请求与实际更新 | 40 / 40 步 |
| 输入与原生输出 | 1024 × 1024，RGB 输入，RGBA PNG 输出 |
| 模型加载与转入 GPU | 8.001 秒，已执行过 CPU 预检，可能有操作系统文件缓存 |
| 首张推理 | 30.041 秒，含图文编码、去噪与解码，不含启动、权重校验、模型加载、写盘与服务切换 |
| PyTorch 峰值 | allocated 39,770.8 MiB，reserved 42,782.0 MiB，含加载 |
| 输出 SHA-256 | `368510a2cf00bf4b4905d3cab040d172d26486332f857cc07ccf71abf7788056` |

**部署通过，单件换景验收失败。** 原图左侧为浅蓝折叠椅，右侧有大块绿色线盘桌。深蓝背景和地面倒影已形成，目视能辨认两块靠背、五条座板及交叉椅腿。线盘桌仍占据右半画面。该干扰物来自原图，与生成凭空增加的部件分开统计。Q1 指令没有指明哪件是商品，也未输入 P，无法据此判断模型能否准确执行指定目标的换景。保留首图作为 Q1 记录，不重抽种子。

正式采样 49 次，其中本次 1 次。另有历史 24 次研发和 1 次回归。尚未运行其余 17 个深蓝开发任务、棚拍复核或留出实验。

## 接口差异与后续对照

[Diffusers 0.42.0 的管线](https://huggingface.co/docs/diffusers/v0.42.0/api/pipelines/qwenimage21) 接收 image 和 prompt。当前接口没有 mask_image。输出宽高向下取整到 32 的倍数，参考图还会按 output_resolution 和宽高比调整输入面积。当前 6 件开发样本的画布均满足要求，脚本会拒绝未对齐的输入。扩展到任意上传尺寸时需补边并保存裁回坐标。

Q2 使用同一原图和额外的结构约束，Q3 还需 `--plate` 传入同尺寸无主体展台 PNG，原图在前。可用 `--item` 选择冻结的六件开发商品。只执行一项的脚本每次均重新加载模型，首图耗时不能作为稳态吞吐。下一步按[四周任务清单](../plans/tasks-v2.2.md)在同一进程复用模型并记录稳态延迟。开发集效果未验收前保留标准 SDXL B，不对两个底座作优劣结论。
