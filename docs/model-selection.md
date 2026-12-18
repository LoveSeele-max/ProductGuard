# ProductGuard 候选底座准备记录

依据四周任务清单 v2.1.1。2026-12-17。当前完成下载前检查与 SDXL 离线加载，初次检查时正式采样 0/8。主模型待定。

| 候选 | 固定版本 | 所需文件 | 当前验证范围 |
| --- | --- | --- | --- |
| [SDXL Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) | 115134f363124c53c7d878647567d04daf26e41e | 19 个，6,941,223,330 字节 | FP16 权重和配置全部校验，CPU 加载 7 个组件，无出图 |
| [FLUX.1 Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) | 7326a96224b2513681b5d97281c83af967926bb6 | 25 个，33,916,011,861 字节 | 已固定 Diffusers 文件清单并检查源码，官方授权待办，未下载权重 |

SDXL 模型卡标注 OpenRAIL++。本次通过 ModelScope 的 AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1 版本 704b1a7968562d03bd4dc9b7463315daedd65250 下载，按 Hugging Face 固定版本逐文件核验。大文件比对 LFS SHA-256，普通文件比对 Git blob ID。只取 FP16 权重。Fill 模型卡要求用户同意非商业许可和账户信息共享，未登录请求得到 HTTP 401。仅计划取分组件权重，排除根目录重复单文件。没有下载 Qwen 图像模型。

## 环境和验证

在 productguard 环境下执行。PyTorch 2.7.1+cu126，CUDA 12.6，Diffusers 0.34.0，Transformers 4.55.0，Accelerate 1.10.0。运行时检测到两张卡及 BF16 支持，Qwen 仍在运行。未测试 1024 画布的推理显存和耗时。

```bash
cd ~/projects/ProductGuard
source ~/miniconda3/etc/profile.d/conda.sh
conda activate productguard
python -m pip check
python scripts/prepare_models.py sdxl
HF_HUB_OFFLINE=1 python scripts/check_inpaint.py --load sdxl
```

安装依赖使用 requirements-inference.txt。完整环境快照在 ../productguard-workspace/manifests/inference-freeze.txt。模型存放于 ../productguard-workspace/models/ 下以仓库短名命名的目录。下载脚本默认只校验，显式指定 --download 才会联网。待用户自行接受 Fill 条款且登录 Hugging Face 后，在网络可访问官方站点的终端运行下列命令。

```bash
python scripts/prepare_models.py fill --download
HF_HUB_OFFLINE=1 python scripts/check_inpaint.py --load fill
```

- SDXL 使用 EulerDiscreteScheduler 和 9 通道 UNet。加载时 Diffusers 提示忽略旧训练配置中的 EMA 等字段。黑白测试图经 mask_processor 后分别为 0 和 1。请求 20 步、strength 0.99，实际时间步为 19 个。用人工构造的潜变量在 CPU 上调用 prepare_latents，返回噪声和参考潜变量经 add_noise 回算与初始状态逐元素一致。源码 pipeline_stable_diffusion_xl_inpaint.py 第 1480 行启用 return_noise，第 1646、1671、1673 行依次更新、回调和写回。
- Fill 在 pipeline_flux_fill.py 第 706–707 行生成并使用初始噪声，后续需要在 prepare_latents 内保留该张量。第 998、1009、1011 行依次更新、回调和写回。尚未用实际权重测试。
- 两条管线均有 mask_image 和逐步写回 latents 的接口。本次用源码检查回调顺序，尚未运行完整去噪回调。

## 首轮比选配置

开发商品固定为 079、040、103、043。相同画布长边 1024，补齐至 16 的倍数，标准重绘掩码 1−P。批大小 1，强反光提示如下。

> A glossy navy display pedestal with a subtle reflection and a cool rim light from the right, dark blue gradient background.

Fill 使用 BF16、50 步、guidance 30。SDXL 使用 FP16、20 步、guidance 8、strength 0.99。两模型逐件使用相同的预设种子，实际噪声分别保存。每次生成 A，再用同一规则合成 B。任务 03 冻结输入与种子后再试跑。若仅有 SDXL 能运行，标为单模型可行性验证。

[2026-12-18 SDXL trial results](runs/sdxl.md) · 4/8
