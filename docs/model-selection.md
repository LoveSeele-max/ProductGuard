# ProductGuard 候选底座准备记录

## 当前方向 · v2.2

优先验证 [Qwen-Image 2.1](runs/qwen21.md)，沿用 SDXL 标准回贴 B 作交付对照。指令编辑与掩码重绘的条件不同，单独记账。暂不部署 Edit-2511。参见[项目计划](plans/plan-v2.2.md)和[执行清单](plans/tasks-v2.2.md)。

## 第一轮掩码重绘比选

依据四周任务清单 v2.1.1。2026-12-18 已完成 8/8 次正式采样。详见[双模型逐件记录与工程建议](runs/paired.md)。

| 候选 | 固定版本 | 所需文件 | 当前验证范围 |
| --- | --- | --- | --- |
| [SDXL Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) | 115134f363124c53c7d878647567d04daf26e41e | 19 个，6,941,223,330 字节 | FP16 权重和配置全部校验，CPU 加载 7 个组件，GPU 试跑 4/4 |
| [FLUX.1 Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) | 7326a96224b2513681b5d97281c83af967926bb6 | 25 个，33,916,011,861 字节 | BF16 权重和配置全部校验，CPU 加载 7 个组件，GPU 试跑 4/4 |

SDXL 模型卡标注 OpenRAIL++。本次通过 ModelScope 的 AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1 版本 704b1a7968562d03bd4dc9b7463315daedd65250 下载，按 Hugging Face 固定版本逐文件核验。大文件比对 LFS SHA-256，普通文件比对 Git blob ID。只取 FP16 权重。Fill 模型卡要求用户同意非商业许可和账户信息共享，初次未登录请求得到 HTTP 401。现已核验分组件权重，排除根目录重复单文件。该轮只测试两条掩码重绘路径。

## 环境和验证

在 productguard 环境下执行。PyTorch 2.7.1+cu126，CUDA 12.6，Diffusers 0.34.0，Transformers 4.55.0，Accelerate 1.10.0。运行时检测到两张卡及 BF16 支持。两套管线均已在单卡上完成试跑。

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
- Fill 在 pipeline_flux_fill.py 第 706–707 行生成并使用初始噪声，试跑时在 prepare_latents 内保留了该张量。第 998、1009、1011 行依次更新、回调和写回。已核对实际噪声与打包结果。
- 两条管线均有 mask_image 和逐步写回 latents 的接口。原生试跑使用步末回调计数，尚未注入参考。

## 首轮比选配置

开发商品固定为 079、040、103、043。相同画布长边 1024，补齐至 16 的倍数，标准重绘掩码 1−P。批大小 1，强反光提示如下。

> A glossy navy display pedestal with a subtle reflection and a cool rim light from the right, dark blue gradient background.

Fill 使用 BF16、50 步、guidance 30。SDXL 使用 FP16、20 步、guidance 8、strength 0.99。两模型逐件使用相同的预设种子，实际噪声分别保存。每次生成 A，再用同一规则合成 B。本次使用同一份冻结输入与种子。

[SDXL 单模型记录](runs/sdxl.md) · [配对结果](runs/paired.md)
