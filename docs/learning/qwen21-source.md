# ProductGuard 详细源码解析 · Qwen-Image 2.1 如何给折叠椅换景

**第一阶段学习手册 · 072 折叠椅 · 单图 T2 主例，双图 Q3 与竖图 043 作对照**

今晚先回答一个问题。**原图里既有椅子又有桌子，程序没有传商品掩码，模型凭什么能只留下椅子？**

[打开 072 实验记录](../runs/qwen21-target.md)。如已生成本地六件报告，请同时查看 `reports/qwen21-dev-v1/target.png`。

三张图从左到右依次是原图、Q1 简短换景、T2 点名并排除。右图仍能看见两块靠背、五条座板以及交叉椅腿，绿色线盘桌消失了。请再看一眼椅子的掉漆位置和脚下倒影。你要从代码中区分哪些信息来自原图，哪些部分允许模型重建。

> **先记住一句话。** 原图同时参与图文理解和视觉细节编码。模型另起一份随机噪声，结合上述条件更新这份新画布。代码里找不到“把原图椅子的像素复制到成片”的操作。椅子能保持到什么程度，仍取决于模型的生成结果。

## 今晚的阅读顺序

| 时间建议 | 读哪几节 | 合上文档后能做什么 |
|---|---|---|
| 前 20 分钟 | 01–02 | 从实验记录找到触发模型的那行 Python，画出两条输入路径 |
| 接下来的 30 分钟 | 03–05 | 解释 1024、4096、1092，区分条件和噪声 |
| 接下来的 35 分钟 | 06–08 | 手算 8260，讲清一个 Transformer 块、KV 缓存和一步更新 |
| 最后 20 分钟 | 09–12 | 跟到 PNG，换成双图和竖图再算一遍，运行小实验，做自测 |

只剩半小时就看 **01、02、05、08 的前三行核心代码和末尾自测**。读第一遍时可以跳过每节的“深一层”。不用先学完全部扩散模型数学。

**仓库阅读说明**　以下项目链接跳到仓库源码。第三方库按安装版本的文件名和行号定位，目录定位命令见第 11 节。仓库不收录原图、生成图或第三方源码。

### 源码索引

| 阅读入口 | 本节关注点 |
|---|---|
| [run_qwen21.py](https://github.com/LoveSeele-max/ProductGuard/blob/21c781345e46c249ae0136e2b3d02ec418856eeb/scripts/run_qwen21.py#L89) | 项目如何调用管线 |
| [target_qwen21.py](../../scripts/target_qwen21.py#L11) | 历史 T2 的复用 |
| `pipeline_qwenimage21.py` L511 | Pipeline 调用流程 |
| `modeling_qwen3_vl.py` L1156 | 视觉特征与语言模型 |
| `autoencoder_kl_qwenimage21.py` L1278 | 参考图编码及成片解码 |
| `transformer_qwenimage21.py` L863 | 联合序列、时间调制与缓存 |
| `scheduling_flow_match_euler_discrete.py` L432 | Flow Matching 的 Euler 更新 |
| [trace_qwen21.py](../../scripts/trace_qwen21.py#L109) | 配套 CPU 实验 |

### 证据和版本

- **【历史实跑】** 来自 072 的 `record.json` 和保存的成片。CUDA，BF16，单卡 RTX 5880 Ada，图像模型版本 `d26bb61231c349cf6b7896fa83353113880e1ba3`。本例加载 5.965 秒，推理 29.553 秒，实际 40 步。它是该批次首张，不能用作稳态平均时间。
- **【CPU 核对】** 在同一服务器用真实原图、指令、本地处理器、调度器运行伴读脚本。另用真实 VAE 在 CPU FP32 下编码 072。没有重新生成图片。CPU 和 GPU 的随机数及精度不同，这次验证的是形状和程序路径。
- **【源码推导】** 根据已安装实现、配置和实测输入计算。尤其是完整 Qwen3-VL 和 32 层生成 Transformer 的内部形状，旧实验未逐层打印。本次没有把推导伪装成 GPU 日志。
- **【小模型演示】** 用同一 Transformer 类、随机参数、1 层 1 头验证缓存逻辑。只能说明代码如何工作，不能证明正式模型的画质或速度。

源码定位以 ProductGuard `21c7813`、Diffusers `0.42.0`、Transformers `5.17.0` 为准。历史 T2 对应的生成脚本来自 `9a58e83`，其 SHA-256 与原记录相符。当前项目多了 T2、T3 的复用和配置逻辑，行号按**当前文件**给出。若换版本，以类名和函数名重新定位。

## 01 从成片反查入口

### 1.1 先把这次请求写在纸上

| 字段 | 本例的值 | 读代码时关心的事 |
|---|---|---|
| 商品 | `072` | 编号用来找照片、几何表和种子，不会变成模型的商品类别 |
| 读入画布 | RGB，1024 × 1024 | 尺寸按宽 × 高书写。原图含桌子，未先抠图 |
| 随机种子 | `2026121807` | 每个任务新建生成器，避免上一张图消耗随机数影响下一张 |
| 图像条件 | 一张原图 | `plate_sha256=null`，没有空展台参考，也没有传入商品掩码 |
| 采样 | 40 步，`true_cfg_scale=1`，`use_kv_cache=True` | 每步走正向条件分支，首步建立缓存 |
| 结果 | RGBA，1024 × 1024 | 画布与裁回尺寸相同，裁框为 `[0,0,1024,1024]` |

真实正向指令如下。先把它按句号分成两句。

> 只保留左侧浅蓝色金属折叠椅，移除右侧所有绿色线盘桌及其他物体。将图中商品的背景换成深蓝色渐变背景，商品放在有轻微倒影的亮面深蓝色展台上，右侧有冷色轮廓光。

第二句就是原 Q1。第一句说清目标和干扰物，整段作为**同一个正向字符串**送入。这里的“移除”没有作为 `negative_prompt` 传入。T2 是 ProductGuard 的实验标签，Qwen 内部没有名为 T2 的分支。

### 1.2 为什么在 T2 目录里找不到这张图

[批次清单 L49](../../scripts/batch_qwen21.py#L49) 最先安排 `072/target` 点名诊断。后来做 T1、T2 比较时发现这次诊断满足 T2，便在 [location L11](../../scripts/target_qwen21.py#L11) 把逻辑任务 `072/T2` 映射回同一份证据。

```text
~/projects/
├── ProductGuard/                                  代码仓库
│   ├── configs/qwen21.json                        场景、采样、历史点名
│   ├── configs/qwen21-target.json                 目标与排除短语
│   ├── configs/dev-sdxl.json                      072 的 extra_seeds
│   └── scripts/run_qwen21.py                      实际编辑函数
└── productguard-workspace/outputs/
    ├── trial-v1/inputs/072/image.png              冻结画布
    └── qwen21-dev-v1/072/target/
        ├── record.json                            运行凭证
        ├── raw_canvas.png                         原生画布
        └── raw.png                                裁回结果
```

跟读 [plan L21](../../scripts/target_qwen21.py#L21) → [validate L38](../../scripts/batch_qwen21.py#L38)。脚本只把预期的 `variant` 名称改回 `target`，随后比对实际提示词、种子、输入摘要、权重版本、依赖、输出摘要等。已有完整结果会被复用，所以在原目录重复执行批任务，很可能看不到模型前向。**想学调用过程，直接从 `run()` 读，不要删除旧结果“强制复跑”。**

### 1.3 项目怎么把一次请求交给模型

[read_input L31](https://github.com/LoveSeele-max/ProductGuard/blob/21c781345e46c249ae0136e2b3d02ec418856eeb/scripts/run_qwen21.py#L31) 比较 PNG 的 SHA-256，转 RGB，并要求尺寸和几何表一致、宽高均可被 32 整除。[specification L53](https://github.com/LoveSeele-max/ProductGuard/blob/21c781345e46c249ae0136e2b3d02ec418856eeb/scripts/run_qwen21.py#L53) 拼指令并取出单件种子。`TRIAL["seeds"] | DEV["extra_seeds"]` 是两个字典的合并，072 来自后者。配置记录里还有很多审计字段，真正传进模型的参数只有下面这些。

[run L89](https://github.com/LoveSeele-max/ProductGuard/blob/21c781345e46c249ae0136e2b3d02ec418856eeb/scripts/run_qwen21.py#L89) 接收可复用的 `pipe`。首件调用 [load_model L44](https://github.com/LoveSeele-max/ProductGuard/blob/21c781345e46c249ae0136e2b3d02ec418856eeb/scripts/run_qwen21.py#L44) 以 BF16 从本地加载，再转入 CUDA。后续任务可以复用权重，每张图仍有独立的随机生成器、步数列表和输出目录。

[真正进入模型的地方 L133–139](https://github.com/LoveSeele-max/ProductGuard/blob/21c781345e46c249ae0136e2b3d02ec418856eeb/scripts/run_qwen21.py#L133)

```python
generator = torch.Generator("cuda").manual_seed(record["seed"])
start = time.perf_counter()
edited = pipe(
    image=conditions if len(conditions) > 1 else image,
    prompt=record["prompt"], generator=generator, width=image.width, height=image.height,
    callback_on_step_end=count_step, **record["config"],
).images[0]
```

逐句拆开：

1. `pipe` 是 `QwenImage21Pipeline` 的实例。Python 允许把实现了 `__call__` 的对象像函数一样调用。现在应跳到 Pipeline L511（`pipeline_qwenimage21.py`），不用继续在项目里搜索名为 `pipe` 的函数。
2. 单图传一个 PIL 对象，Q3 传 `[商品原图, 空展台]`。`**record["config"]` 展开成 `output_resolution=1024`、`num_inference_steps=40`、`true_cfg_scale=1`、`use_kv_cache=True`。
3. `count_step` 在每步结束时记录序号并返回空字典。本次没有改写潜变量。`.images[0]` 从结果取第一张 PIL 图。T2 不会把分割图、JudgeGate 的结论或原图标签作为额外参数传进去。

**停下来想一想**　请在这段调用里找一个“只允许修改背景”的布尔数组。找不到就对了。下一节会看到几个名字带 `mask` 的张量，它们的职责各不相同。

## 02 五个组件和一张执行图

打开 Pipeline 初始化 L186（`pipeline_qwenimage21.py`），对照权重文件夹中的 `model_index.json`。模型索引描述组件如何装配。索引里的 `_diffusers_version` 是保存时的元数据，本次真正运行的包版本看实验记录。

| 实例属性 | 实际类 | 本次负责什么 |
|---|---|---|
| `processor` | `Qwen3VLProcessor` | 将模板文字、图片整理成 token ID、视觉块和网格元数据 |
| `text_encoder` | `Qwen3VLForConditionalGeneration` | 联合阅读图与文，取隐藏状态，不生成聊天回复 |
| `vae` | `AutoencoderKLQwenImage21` | 把参考像素压入潜空间，最后把目标潜变量还原为像素 |
| `transformer` | `QwenImage21Transformer2DModel` | 结合图文条件、当前画布和时间，预测目标潜变量的变化方向 |
| `scheduler` | `FlowMatchEulerDiscreteScheduler` | 确定时间表，并根据模型预测更新当前画布 |

另外，`self.image_processor` 是管线内部创建的 `VaeImageProcessor`。不要把它和第一行的 `self.processor` 混在一起。前者处理像素尺寸和数值范围，后者负责多模态模型的输入格式。

```text
072 商品原图（椅子与桌子都在）           中文指令
      │                                   │
      ├─ 视觉副本 ─────────────────────────┘
      │       ↓
      │  Processor → Qwen3-VL → prompt_embeds、图像槽位
      │                                  │
      └─ RGBA 像素 → VAE → 参考 R ────────┤
                                         ↓
种子 → 随机噪声 X₀ ─────→ [生成 Transformer 读 R、Xᵢ、图文条件与时间]
                              │                         ↑
                              ↓                         │
                         截取目标预测 vᵢ                │
                              ↓                         │
                       Euler 更新 Xᵢ₊₁ ── 未到 40 步 ───┘
                              ↓
                       X₄₀ → 反标准化 → VAE 解码 → RGBA PNG
```

这里用 `X₀` 表示**循环索引为零时**的随机画布。下标表示已走了几步，不能和扩散论文中常用来表示干净图的 `x₀` 混用。

**主线只有三个量。** `C` 是图文条件，`R` 是参考图潜变量，`X` 是待生成图潜变量。一轮编辑内，顶层传入的 `C` 和 `R` 保持固定。每步更新 `X`。如果此时就能解释三者，后面再长的函数也有了阅读顺序。

## 03 为什么原图要处理两次

### 3.1 输出尺寸与条件尺寸分开算

先读 L607–642（`pipeline_qwenimage21.py`）。一张图片也会被包装成列表。外部没传宽高时，管线才会用最后一张参考图的宽高比提供默认值。项目显式传了原画布宽高，之后按 32 的倍数向下对齐。

再读 L657–672（`pipeline_qwenimage21.py`）。每张参考图都经过 calculate_dimensions L149（`pipeline_qwenimage21.py`），根据目标面积与自身宽高比重算输入尺寸，然后分别取最近的 32 倍数。

```python
# 等价改写。w、h 是条件图尺寸，不是最终成片尺寸
A = output_resolution ** 2
r = image_width / image_height
w0 = (A * r) ** 0.5
h0 = w0 / r
w = round(w0 / 32) * 32
h = round(h0 / 32) * 32
```

072 的两个尺寸恰好都是 1024 × 1024，容易让人以为永远相同。043 陶瓶能暴露区别。**【CPU 核对】** 原画布 704 × 1024，参考输入变成 864 × 1248，生成画布仍为 704 × 1024，完成后再裁回 697 × 1024。最后一步裁的是项目补边。参考图分辨率变化本身不能证明商品在成片中移动了。

### 3.2 两个列表，两个用途

预处理 L661–672（`pipeline_qwenimage21.py`） 的核心可以缩成下面几行。

```python
# 只展示单张图的计算关系
rgba = img.convert("RGBA")
input_images = [self.image_processor.resize(rgba, width=w, height=h)]
vae_images = [self.image_processor.preprocess(rgba, width=w, height=h).unsqueeze(2)]
```

- `input_images` 仍是 PIL 图列表。到 L268–278（`pipeline_qwenimage21.py`） 时，图文编码器使用的副本会按 alpha 合成到白色 RGB 背景。项目载入时已经转成 RGB，072 新添的 alpha 是全不透明的。
- `vae_images` 是张量列表。VaeImageProcessor.preprocess（`image_processor.py`） 做尺寸和数值处理，普通像素从 0–255 转到 0–1，再标准化到约 −1 至 1。`unsqueeze(2)` 在索引 2 插入一个长度为 1 的轴，得到 `[1,4,1,1024,1024]`。它没有把图片复制成多帧。

### 3.3 一分钟学会读形状

| 记号 | 含义 | 072 举例 |
|---|---|---|
| `B` | 一次并行生成多少个样本 | 1。即使 Q3 传两张参考图，也只生成 1 个样本 |
| `C` | 每个空间位置有多少个通道 | 像素空间为 4，VAE 潜空间为 64 |
| `F` | 帧维 | 静态图为 1 |
| `H, W` | 高、宽 | PyTorch 张量通常先高后宽，PIL 的 `size` 先宽后高 |
| `N` | 序列有多少个位置 | 64 × 64 = 4096 |
| `D` | 每个位置的特征向量长度 | 进入生成 Transformer 后为 4096 |

把 `[1,4096,64]` 读作“一张图由 4096 个位置表示，每个位置有 64 个数字”。`4096` 可能是位置数，也可能是特征宽度，必须看它在哪一轴。

## 04 路径一　图和文字如何变成条件 C

### 4.1 文字里先给图片留出位置

encode_prompt L339（`pipeline_qwenimage21.py`） 的主要工作由 _get_qwen_prompt_embeds L240（`pipeline_qwenimage21.py`） 完成。看 初始化模板 L212–232（`pipeline_qwenimage21.py`） 与 多图替换 L255–265（`pipeline_qwenimage21.py`）。编辑路径的结构如下，省略了部分换行和实际指令。

```text
<|im_start|>system
Comprehend and analyze the provided prompt.<|im_end|>
<|im_start|>user
<image1><|vision_start|><|image_pad|><|vision_end|>只保留左侧……<|im_end|>
<|im_start|>assistant
```

`<image1>` 是模板标记，`<|image_pad|>` 是视觉位置占位符。多图时按顺序加入 `<image2>` 等。实际模板字符串直接交给 Processor。初始化时调用 `apply_chat_template` 是为了算出系统前缀长度。自己复写模板时，空格和换行也可能改变 token 数。

### 4.2 为什么一张图既对应 4096 个块，又只占 1024 个位置

看 图像块的重排 L175（`image_processing_qwen2_vl.py`） 和 占位符展开 L76（`processing_qwen3_vl.py`）。

1. 1024 × 1024 的图片按 16 × 16 的视觉块处理。横向 64 块，纵向 64 块，共 4096 块。
2. 视觉处理器配置的 `temporal_patch_size=2`。静态图在内部展开这个维度，故每块输入宽度为 `3 × 2 × 16 × 16 = 1536`。这里的 2 与图片张数无关。
3. `merge_size=2`，相邻 2 × 2 的视觉块对应一个图文序列位置。`1 × 64 × 64 ÷ 4 = 1024`。源码直接取 `image_grid_thw` 的乘积除以 `merge_size**2`。

**【CPU 核对】** 用 072 T2 实际图片和实际指令，Processor 返回：

```text
pixel_values      [4096, 1536]    视觉块的输入数据
image_grid_thw    [[1, 64, 64]]  时间网格、高度网格、宽度网格
input_ids         [1, 1106]       图像占位、文字与各种模板符号
_drop_idx         14              此版本系统段所占位置数
```

### 4.3 图文模型做了什么

Pipeline L291–316（`pipeline_qwenimage21.py`） 将 `input_ids`、`attention_mask`、`pixel_values` 和 `image_grid_thw` 等传入 `self.text_encoder`，并要求返回隐藏状态。

跟到 Qwen3VLModel.forward L1176（`modeling_qwen3_vl.py`），看 `get_image_features`、`get_placeholder_mask`、`masked_scatter`。视觉模型先提取图像特征，再将特征放入文本嵌入序列预留的视觉位置。随后语言模型处理整段输入，部分视觉特征也通过 DeepStack L847（`modeling_qwen3_vl.py`） 加入早期语言层。

因此，“左侧”“浅蓝色”“折叠椅”这些词所在的隐藏状态有机会结合它们前面的照片信息。这里使用模型前向的 `outputs.hidden_states[-1]`。代码没有要求它先输出一段物体描述，更没有在这里得到椅子轮廓。

**深一层：为什么临时注册 hook？** L303–316（`pipeline_qwenimage21.py`） 为语言模型末端归一化模块注册 `forward_hook`。返回的 `args[0]` 替换该层输出，让该次取到的表示对应最终 RMSNorm 之前的状态，匹配此权重期待的特征。`finally` 在前向成功或报错时都会移除 hook。它与每步采样的 `count_step` 处在不同位置。

### 4.4 从 1106 到 1092

隐藏状态筛选 L318–337（`pipeline_qwenimage21.py`） 先按有效位置去掉批次填充，再切掉系统前缀，图像位置标记也要同步切。072 只有一条指令，没有补齐其他样本引入的空位。

```text
1106 个输入位置 − 14 个系统前缀位置 = 1092
1092 = 1024 个参考图槽位 + 68 个非图像位置
```

这 68 个位置包括角色、分隔符和标点等，不能解释成 68 个汉字。按照图文模型 4096 维的配置，推导出 `prompt_embeds.shape = [1,1092,4096]`。脚本实测了 1106、14 和槽位数，没有执行完整图文模型来测这个隐藏状态。

### 4.5 搞清楚四个容易混淆的 mask

| 名称 | 问题 | 072 的含义 |
|---|---|---|
| `attention_mask` / `prompt_embeds_mask` | 哪些序列位置是真实输入？ | 全有效时，后者在 L388–393（`pipeline_qwenimage21.py`） 可简化为 `None` |
| `image_pad_mask`，传给生成模型时叫 `img_mask` | 哪些位置要放图像特征？ | 初始标记参考图，后来还要追加目标图槽位 |
| `target_token_mask` | 哪些位置属于这张待生成的整幅画布？ | 最后 4096 个目标位置，包括未来的椅子和背景 |
| 项目文件 `P.png` | 原图哪几个像素属于椅子？ | 这是空间前景掩码。T2 没有把它交给生成模型 |

**自检**　“增加 `image_pad_mask` 的真值就能保护椅子吗？” 不能。这里改动的是序列布局，随意改还可能使图像位置数与 `img_shapes` 不一致。

## 05 路径二　参考图潜变量 R 和目标潜变量 X

### 5.1 VAE 压缩什么

VAE 是变分自编码器。编码器把像素变成更小的空间网格，每格包含多维特征。解码器把潜变量还原成像素。压缩有损，所以高频文字和细纹值得另看局部。仅凭最终错字不能判定错误一定发生在 VAE。

从 prepare_latents L452（`pipeline_qwenimage21.py`） 进入 _encode_vae_image L429（`pipeline_qwenimage21.py`）。对每张参考图都执行一次编码。下面是普通单生成器分支的等价写法。

```python
posterior = self.vae.encode(image).latent_dist
z = posterior.mode()
R = (z - latents_mean) / latents_std
```

1. VAE L1249–1302（`autoencoder_kl_qwenimage21.py`） 经过 encoder 和 `quant_conv` 得到高斯分布所需的参数。按配置 `z_dim=64`，参数通道共 128，拆为均值和对数方差各 64。
2. Pipeline 使用 retrieve_latents L135（`pipeline_qwenimage21.py`） 的 `sample_mode="argmax"`。在 高斯分布类 L742（`vae.py`），`mode()` 直接返回 `mean`。这里没有按像素选最大值，也没有从该分布再抽噪声。
3. `latents_mean` 和 `latents_std` 是权重配置里的逐通道常量。它们以 `[1,64,1,1,1]` 广播，不是刚才得到的逐位置后验均值和标准差。输出前还要反向还原。

### 5.2 64 × 64 如何变成 4096

空间压缩倍率为 16。072 进入 VAE 的形状是 `[1,4,1,1024,1024]`。压缩后的空间网格高宽各 64，潜变量形状为 `[1,64,1,64,64]`。静态图只有一帧，因此可以在 L416–418（`pipeline_qwenimage21.py`） 直接折叠。

```python
return latents.view(batch_size, num_channels_latents, height * width).transpose(1, 2)
```

```text
[1, 64, 1, 64, 64]   通道在前
       ↓ view
[1, 64, 4096]
       ↓ transpose(1, 2)
[1, 4096, 64]        每一行是一个位置的 64 维特征
```

例如网格第 10 行、第 20 列，从 0 计数，展平后是 `10 × 64 + 20 = 660`。`R[0,660,:]` 取出的向量有 64 个数。一个位置对应原图约 16 像素的网格步距，卷积感受野可以覆盖邻域，不能将它当作一块互不影响的像素剪贴。

**深一层**　2.1 这一版配置 `patch_size=1`。此处只展平，没有将 2 × 2 个潜变量拼成四倍通道。上一节的视觉块合并、下一节的图像槽位展开都在别处发生。

### 5.3 模型真正从哪里开始画

L464–482（`pipeline_qwenimage21.py`） 编好参考图。L484–491（`pipeline_qwenimage21.py`） 才创建目标画布。项目没有传预制的 `latents`，所以进入随机初始化分支。

```python
shape = (batch_size, 1, num_channels_latents, height, width)
latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
latents = self._pack_latents(latents, batch_size, num_channels_latents, height, width)
return latents, image_latents
```

这里有两处细节值得在旁边做笔记。

- 此时 `height,width` 已换成潜空间尺寸。噪声初始形状是 `[1,1,64,64,64]`，参考 VAE 输出是 `[1,64,1,64,64]`。单帧轴和通道轴位置不同，单帧为 1 时都能按同一逻辑展平。不要将这个结论直接推广到视频。
- 返回值的顺序为**目标在前、参考在后**。稍后进入 Transformer 时，拼接顺序又变成**参考在前、目标在后**。

**【CPU 核对】** 在真实 072 图片上执行 `prepare_latents`，加载本地 VAE 权重并以 FP32 编码，`latents` 和 `input_images_latents` 均为 `[1,4096,64]`。两者形状一样，含义完全不同。

| 变量 | 初始值 | 每一步发生什么 |
|---|---|---|
| `input_images_latents`，记作 R | 原图 VAE 编码及标准化 | 反复作为参考条件 |
| `latents`，记作 X | 随机噪声 | 由调度器更新，最终送去解码 |

这解释了一个关键现象。照片里的桌子确实进入了 R，但没有哪个像素被强制复制到 X。模型可以移除桌子，也有可能重新绘制椅子上的掉漆或包装字样。这给了它编辑自由，同时带来了保真风险。

## 06 图文条件和两组潜变量如何合流

**这一节最关键。** 回到 Pipeline L721–729（`pipeline_qwenimage21.py`） 看 `img_shapes`。它按“参考图列表，最后是目标图”的顺序保存网格尺寸。072 单图的一个样本包含 `[(1,64,64), (1,64,64)]`。这里第一个 1 表示单帧。

### 6.1 先拼 8192 个图像位置

Pipeline L778–796（`pipeline_qwenimage21.py`） 的核心如下。

```python
latent_model_input = torch.cat([input_images_latents, latents], dim=1)
```

`dim=1` 指序列长度轴。想象两份各有 4096 行、每行 64 列的数据按行接起来。得到 `[1,8192,64]`，前 4096 行是参考，后 4096 行是目标。图文嵌入通过另一个参数 `encoder_hidden_states=prompt_embeds` 送入。

在 Transformer L922–923（`transformer_qwenimage21.py`），`img_in` 将每个位置的 64 维图像特征投影到 4096 维。`txt_in` 经过归一化、线性层和激活函数，将图文条件转成生成模型要用的特征。两者末维相同之后才能放进一条序列。

### 6.2 为什么 8192 再加 1092 得不到正确答案

直接相加会把参考图算两次。1092 个图文位置中已有 1024 个参考图槽位。它们在拼装时要由图像潜变量占用。

先看 Pipeline L749–755（`pipeline_qwenimage21.py`）。目标图有 4096 个潜变量位置，每 4 个位置预留一个槽位，所以在 `image_pad_mask` 后追加 1024 个 True。此时槽位总长度是 `1092 + 1024 = 2116`。**此刻只扩展了标记，`prompt_embeds` 的长度仍然是 1092。**

再看 Transformer L925–942（`transformer_qwenimage21.py`）。以下为删掉批次细节的等价伪代码。

```python
repeats = where(img_mask, 4, 1)             # 图像槽位扩 4 倍，其他位置保留 1 份
expanded_mask = repeat_interleave(img_mask, repeats)
joint = concat(prompt_embeds_projected, zeros_for_target_slots)
joint = repeat_interleave(joint, repeats, dim=1)
joint[:, expanded_mask] = projected_image_tokens
```

按 072 的数据一步步算：

| 步骤 | 非图像位置 | 参考图 | 目标图 | 总长度 |
|---|---:|---:|---:|---:|
| 去掉系统段 | 68 | 1024 个槽位 | 0 | 1092 |
| 加入目标占位 | 68 | 1024 | 1024 | 2116 |
| 图像槽位展开 | 68 | 4096 | 4096 | **8260** |
| 其中可缓存的前缀 | 68 | 4096 | 0 | **4164** |

`repeat_interleave` 在这里创建布局。紧接着的赋值把所有图像位置替换为投影后的视觉潜变量。不要据此推断模型把一个视觉块的特征简单复制四次，也不要假设每四个连续潜变量恰好是原图里某个 2 × 2 小方格。实际写入顺序取决于前面的展平和拼接。

**最容易混淆的问题**　如果图像位置的视觉语言特征会被替换，为什么还让 Qwen3-VL 看图？因为替换发生在图文联合编码之后。保留下来的非图像位置中，位于视觉上下文之后的文字已经有机会结合图像信息。VAE 路径又提供了一组独立的空间特征。单靠这段源码无法量化两条路径各自对某个椅腿或某行字的贡献。

### 6.3 用十个位置手算一次

缩小例子，只留两个非图像位置 A、B，一张参考图和一张目标图，各有 2 × 2 个潜变量位置。

```text
图文序列          A   图槽   B
追加目标槽        A   图槽   B   目标槽
图像标记          F    T     F     T
展开次数          1    4     1     4
写入后            A  R0 R1 R2 R3  B  X0 X1 X2 X3
image_ids       -1   0  0  0  0 -1   1  1  1  1
目标位置          ·   ·  ·  ·  ·  ·   ✓  ✓  ✓  ✓
```

这里的 R0、X0 等下标表示空间位置。前缀 6 个位置，目标 4 个位置。对应到 072，前缀变成 4164，目标变成 4096。

build_token_metadata L823（`transformer_qwenimage21.py`） 按 `img_shapes` 中的各图长度划分图像块，而非只看 True 是否连续。它也验证形状总数与图像标记的数量相等。想加一张参考图，只改 `torch.cat` 一处不够，视觉占位、图像顺序、形状和位置编码都得匹配。

## 07 Transformer 在一次前向中做什么

### 7.1 先分清“层”和“步”

构造函数 L778–818（`transformer_qwenimage21.py`） 中有 32 个 Transformer 块，每个块有 32 个注意力头，每头 128 维，内部宽度为 `32 × 128 = 4096`。这次模型恰好有 4096 个目标位置，数值相同纯属巧合。换成陶瓶，目标位置只有 2816，模型宽度仍然是 4096。

- **层**指一次 Transformer 前向内部经过的 32 个不同块。
- **步**指调度器沿生成轨迹推进一次。当前 40 步、无额外负向分支，每步调用一次生成 Transformer。总共经过 40 × 32 次块计算，重复使用同一套权重。
- Qwen3-VL 是循环之前运行的图文编码器。它的语言层不算在上面这 32 层里。

### 7.2 一个块中只抓两次残差更新

先读 TransformerBlock.forward L618–652（`transformer_qwenimage21.py`），再回看 _modulate L607（`transformer_qwenimage21.py`）。用 `h` 表示当前整条序列的特征。省掉广播细节后，计算关系如下。

```python
u = norm1(h) * (1 + scale1)
h = h + tanh(gate1) * attention(u)
u = norm2(h) * (1 + scale2)
h = h + tanh(gate2) * mlp(u)
```

**第一行和第二行做位置之间的信息交换。** 以待生成座板某个位置为例，注意力可以让它读取关于“浅蓝色金属折叠椅”的条件、参考图中相关的视觉特征和其他目标位置。能读取哪些位置由注意力规则确定。实际重点看了哪里还需要额外观测，不能仅凭成片猜一个注意力头的职责。

**第三行和第四行在每个位置上重新组合特征。** SwiGLU L203–212（`transformer_qwenimage21.py`） 有两条线性投影，其中一条经 SiLU，逐元素相乘后投回原宽度。按本配置，隐藏宽度从 4096 扩到 12288，再回到 4096。

两次 `h = h + ...` 都是残差更新。`scale` 调节归一化后的输入，`gate` 控制该分支加回多少。时间条件通过 L944–953（`transformer_qwenimage21.py`） 得到一组调制参数，供各层使用。每个块仍有自己独立的注意力和前馈权重。

### 7.3 Q、K、V 怎么读

在 _qwenimage21_prepare_qkv L335（`transformer_qwenimage21.py`），当前特征分别投影成 Query、Key、Value，然后把 4096 维拆为 32 头 × 128 维。

| 符号 | 直观理解 | 首步形状，按实现拆头后 |
|---|---|---|
| Q | 当前位置需要查找什么 | `[1,8260,32,128]` |
| K | 其他位置提供什么检索特征 | `[1,8260,32,128]` |
| V | 读到这个位置时取什么内容 | `[1,8260,32,128]` |

这里的 Q 是 Query，与实验名 Q1 没有关系。对每个头，概念计算可以写成 `softmax(QKᵀ / √128 + 可见性偏置) V`。实现还会对 Q、K 归一化并使用旋转位置编码。实际后端可以分段计算，无需显式保存完整的 8260 × 8260 矩阵。

RoPE L680–713（`transformer_qwenimage21.py`） 为序列组织图像块位置和网格行列。每头 128 个维度按 `16 + 56 + 56` 分给三个轴。比如 64 × 64 的图片，行列索引从 −32 到 31。模型因此能区分“哪张图、图中哪一行、哪一列”。有空间位置编码并不保证成片必须原位复刻。

### 7.4 为什么能缓存前缀

回到十位置的例子。看 注意力规则 L291–296（`transformer_qwenimage21.py`） 和 默认分段实现 L505–534（`transformer_qwenimage21.py`）。忽略批次补齐时，允许读取的位置满足“在当前查询之前或本身，或者处于同一个图像块”。

| 查询位置 | 可以读 | 不可以读 |
|---|---|---|
| A | A | 后面的所有内容 |
| R0 | A、R0 到 R3 | B 和目标图 |
| B | A、整张参考图、B | 目标图 |
| X0 | A、整张参考图、B、X0 到 X3 | 此例没有被屏蔽的有效位置 |

同一图像块内部双向可见，不同块之间遵循顺序。目标图在最后，整幅目标图可以共同更新。它没有逐个像素从左到右生成。

缓存成立需要两个条件同时满足。

1. **前缀看不到会变化的目标图。** 所以 X 的变化不会反向改变前缀。
2. **前缀使用固定时间条件。** `causal_condition=True` 时，模型额外加入 `t=0` 的调制行，参考和文字读固定行，目标图读当前行。否则即使前缀看不到目标，也可能因时间不同而变化。

Pipeline L759–776（`pipeline_qwenimage21.py`） 创建按层保存的缓存，第一步为 `extract`，后面为 `cached`。对照 Transformer L967–995（`transformer_qwenimage21.py`） 与 缓存写入和拼接 L354–366（`transformer_qwenimage21.py`）。

| 本例单层 | 第 1 步 | 第 2 至 40 步 |
|---|---:|---:|
| 块内新算的查询位置 | 8260 | 4096 |
| 缓存写入或读取的前缀 | 写入 4164 | 读取 4164 |
| 目标查询可见的 K/V 总长度 | 8260 | 8260 |
| Transformer 返回的序列长度 | 8260 | 4096 |

注意 Pipeline 在每一步仍会拼接 R 和 X。Transformer 也会进行输入投影和布局构造，随后在 `cached` 分支切出目标位置，再进入各个块。缓存只在这次调用中复用前缀 K、V。换一条提示词或另一张商品图会重新建立条件。

**和后续算法研发的关系**　如果打算在第 10 步改变参考图条件，只改顶层的 R 或 `prompt_embeds`，先前保存的前缀 K、V 可能依旧在用。研究动态条件之前，要先设计缓存一致性检查。当前项目只需理解这一点，无需开展加速专项。

## 08 一步 Flow Matching 更新到底怎么算

### 8.1 三行读懂 40 步

在 L778–816（`pipeline_qwenimage21.py`） 暂时略去参数、类型转换和缓存。下面三行是逻辑骨架。

```python
model_input = torch.cat([R, X], dim=1)
v = transformer(model_input, C, t, ...)[0][:, -X.size(1):]
X = scheduler.step(v, t, X, return_dict=False)[0]
```

第一行把参考和当前目标摆在一起，第二行只取目标部分的预测，第三行只更新 X。这里的简写不可直接替代真实接口，尤其要看原文的 `timestep / 1000`。

为什么每步都取最后 4096 行？首步返回 8260 行，前 4164 行属于条件。缓存步已经只返回 4096 行，再取最后 4096 行仍然成立。`[0]` 取的是 `return_dict=False` 返回元组中的第一个元素，**并没有删掉 batch 轴**。

### 8.2 先理解沿哪个方向走

可用一条理想直线理解 Flow Matching。把干净目标记为 `z`，随机噪声记为 `ε`，设想 `x(σ) = (1−σ)z + σε`。当 σ 为 1 时是噪声，为 0 时是干净目标。这条示意直线的导数为 `ε−z`。从 1 向 0 走时，步长为负。

推理时并不知道真实的干净广告图。生成 Transformer 根据当前状态和条件给出局部方向。代码把它命名为 `noise_pred`，在当前调度器的更新式中应按速度场输出理解。上面的直线是帮助读更新方向的例子，并不表示实际的 40 步轨迹是一条直线，也不能把原图 R 当成干净目标 z。

### 8.3 40 步为何有 41 个 sigma

Pipeline L731–745（`pipeline_qwenimage21.py`） 先准备初始时间表。本地模型索引没有额外的 `sample_sigmas`，调用也未覆盖，起始列表为 `np.linspace(1.0, 1/40, 40)`。接下来还要根据**目标位置数**调整时间分布。

calculate_shift L61（`pipeline_qwenimage21.py`） 做线性插值。注意此处要读权重附带的 `scheduler/scheduler_config.json`，函数签名的回退值不一定生效。

```text
目标图长度     4096       取 latents.shape[1]，不是 8192 或 8260
基准长度       256        最大参考长度 8192
base_shift     0.5        max_shift 0.9

μ = 0.5 + (4096 − 256) × (0.9 − 0.5) / (8192 − 256)
  = 0.6935483871
```

调度器 L349–389（`scheduling_flow_match_euler_discrete.py`） 使用动态时间偏移，按配置将最后一个非零值拉到约 0.02，再补一个 0。40 个更新区间需要 41 个端点。每步的 `t` 取自调度器的 `timesteps`，不能直接用 Python 循环序号代替。

**【CPU 核对】** 同一份调度配置实际计算的部分时间点如下，表中小数已舍入。

| 循环 i | 调度器 t | 当前 σ | 下一 σ | Δσ |
|---:|---:|---:|---:|---:|
| 0 | 1000.000 | 1.000000 | 0.986964 | −0.013036 |
| 1 | 986.964 | 0.986964 | 0.973593 | −0.013371 |
| 19 | 679.183 | 0.679183 | 0.656666 | −0.022516 |
| 38 | 67.881 | 0.067881 | 0.020000 | −0.047881 |
| 39 | 20.000 | 0.020000 | 0.000000 | −0.020000 |

调度器保留自己的时间值。Pipeline 另把 `t` 扩到 batch、转换到 latent 精度、除以 1000 传给生成 Transformer。时间嵌入 L148（`transformer_qwenimage21.py`） 内又乘上 `time_factor` 来构造正弦余弦特征。BF16 输入可能有舍入，表中展示的是调度器值。

### 8.4 手算一个数

调度器 L506–526（`scheduling_flow_match_euler_discrete.py`） 的普通确定性分支只有两个关键操作。

```python
dt = sigma_next - sigma
prev_sample = sample + dt * model_output
```

人为选一个潜变量分量 `0.80` 和预测速度 `0.30`。第一步取真实时间差，得到：

```text
0.80 + (0.98696375 − 1.00) × 0.30 = 0.796089125
```

伴读脚本在 FP32 上调用真实 `scheduler.step` 得到约 `0.79608911`。这里的 0.80 和 0.30 是教学值。真实更新同时作用于 `1 × 4096 × 64 = 262144` 个目标分量。调度器会先把 sample 提到 FP32 做运算，再按模型输出类型转回。

### 8.5 哪些分支这次没走

- L677–686（`pipeline_qwenimage21.py`） 只有 `true_cfg_scale > 1` 且提供负向指令或其嵌入时才启用双分支。本例两项都不满足。指令里写“移除”也不会触发额外前向。
- L822–828（`pipeline_qwenimage21.py`） 回调发生在调度器更新之后。当前 `count_step` 只收集索引，没有参与更新。对照之前的 SDXL 注入实验时，首先应检查这里实际返回了什么。
- 权重配置 `stochastic_sampling=false`，普通 Euler 步没有每轮重新随机采一张噪声。种子的主要作用点在初始目标噪声生成。

## 09 从最后一份潜变量回到 PNG

读 Pipeline L836–861（`pipeline_qwenimage21.py`）。现在手上只有更新完 40 次的目标序列 `X₄₀`。如果调用者设置 `output_type="latent"`，函数直接返回这条序列。本项目使用默认 PIL 路径。

| 操作 | 072 的结果 | 为什么需要 |
|---|---|---|
| _unpack_latents（`pipeline_qwenimage21.py`） | `[1,4096,64] → [1,64,1,64,64]` | 把位置轴还原为二维网格，补回单帧轴 |
| `latents * latents_std + latents_mean` | 形状不变 | 撤销第 05 节中对潜变量使用的通道标准化 |
| VAE 解码（`autoencoder_kl_qwenimage21.py`） | 推导 `[1,4,1,1024,1024]` | 从压缩特征回到 RGBA 像素 |
| `[:, :, 0]` | `[1,4,1024,1024]` | 取第 0 帧，保留四个通道 |
| postprocess（`image_processor.py`） | 一张 PIL RGBA 图 | 撤销像素归一化并转换格式 |

不要混淆两种反变换。**潜变量的逐通道统计量**在 VAE 解码之前使用，**像素的数值范围**在解码之后处理。

回到 [项目 L140–163](https://github.com/LoveSeele-max/ProductGuard/blob/21c781345e46c249ae0136e2b3d02ec418856eeb/scripts/run_qwen21.py#L140)。在 CUDA 同步后记录推理时间和峰值显存，另计写盘耗时。脚本保存 `raw_canvas.png`，检查回调序号是否恰为 0 至 39、成片尺寸是否正确、图像是否为常量，之后按原始裁框保存 `raw.png`。失败会留下记录。

这里的 `status="ok"` 说明技术流程完成。原来的 Q1 也得到 ok，但画面右侧仍有线盘桌。程序不会因为成片包含桌子就报错。

**回到开场问题。** 桌子既参与了视觉语言编码，也进入了参考潜变量。T2 通过一句更明确的正向描述改变了条件。去噪过程根据这些条件重建整张目标画布，模型有机会把右侧生成成深蓝背景。我们观察到了桌子消失，但没有证据把它归因到某一层、某个注意力头或某几个特定时间步。

## 10 用其他商品检验自己是否真的读懂了

### 10.1 同一把椅子，三种输入

下表的 ID 数、图像槽位和网格来自 CPU 处理器；前缀长度和联合长度由实测布局按真实展开规则计算。数字只对应这批图片、提示词和处理器版本。

| 样本 | 输入 ID 数 | 去系统后 | 参考槽位 | 其他位置 | 前缀长度 | 目标位置 | 联合长度 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 072 Q1 | 1086 | 1072 | 1024 | 48 | 4144 | 4096 | 8240 |
| 072 T2 | 1106 | 1092 | 1024 | 68 | 4164 | 4096 | 8260 |
| 072 Q3 | 2162 | 2148 | 2048 | 100 | 8292 | 4096 | 12388 |
| 043 T2 | 1133 | 1119 | 1053 | 66 | 4278 | 2816 | 7094 |

Q1 和 T2 的参考图像相同。T2 多了 20 个非图像位置，图文隐藏状态也可能发生变化。这个差值不能解读为模型“给椅子多分配了 20 个视觉位置”。

Q3 的图像列表是 `[原图, 空展台]`，使用 Q2 的结构保护指令。第二张图同时进入 Qwen3-VL 和 VAE，每张增加一组视觉条件。生成画布仍然只有一张。两张参考图加目标图，生成模型入口的 `hidden_states` 推导为 `[1,12288,64]`，再加 100 个非图像位置组成 12388 个联合位置。

[navy_plate L5](../../src/productguard/plate.py#L5) 利用原商品前景下界估计台面高度，构造固定渐变和亮度分布。它带有落点信息，里面没有椅子的精确轮廓。要隔离第二张图的作用，应比较相同指令的 **Q2 与 Q3**。用 T2 对 Q3 会同时改变指令和输入图数。

### 10.2 换成竖图，两个网格不再相等

043 陶瓶的参考图宽 864、高 1248，目标画布宽 704、高 1024。独立算出下面五行，能帮助你发现“总把参考和目标当成等长”的错误。

```text
参考网格       (1248 ÷ 16) × (864 ÷ 16) = 78 × 54 = 4212
参考图槽位     4212 ÷ 4 = 1053
目标网格       (1024 ÷ 16) × (704 ÷ 16) = 64 × 44 = 2816
图像输入长度   4212 + 2816 = 7028
联合序列长度   7028 + 66 = 7094
```

所以 Pipeline L796（`pipeline_qwenimage21.py`） 用 `-latents.size(1)` 截取尾部。若把总长度直接除以二，043 会切错。这个例子也是后续修改代码时应保留的回归用例。

### 10.3 和自己以前写过的 SDXL 代码对照

| 观察点 | 历史 SDXL 边缘注入实验 | 本次 Qwen T2 |
|---|---|---|
| 商品区域从哪里来 | 显式使用空间掩码与边缘带 | 用自然语言指定目标，输入完整原图 |
| 参考信息如何影响目标 | [EdgeInjection L65–93](../../src/productguard/sampling/sdxl.py#L65) 在步后计算参考状态，用空间和时间权重混合，再返回新的 latent | 每步将参考作为条件，模型预测目标的更新方向 |
| 回调返回什么 | `{"latents": out}` | `{}`，只记录步序 |
| 成片是否回贴 | 历史 B 在解码后进行核心恢复和边缘融合 | 直接输出原生编辑结果，按裁框去掉补边 |

若想把 SDXL 的 `mix` 原样搬过来，会马上碰到三个问题。Qwen 的状态是打包序列，参考与目标网格可能不同，生成后的商品还有可能换了位置。仅仅把维度 reshape 对齐，不足以保证原图区域与生成对象在语义上对齐。

## 11 动手实验 · 不占 GPU，也不新生成成片

### 11.1 先核对本次运行到底用了什么

以下命令适用于项目的 Linux 环境。在本机终端用 `ssh lab-gpu` 登录后执行。`export CUDA_VISIBLE_DEVICES=""` 只对当前终端及子进程生效，练习完成后退出该终端即可。无需暂停 vLLM。

```bash
cd ~/projects/ProductGuard
source ~/miniconda3/etc/profile.d/conda.sh
conda activate productguard-qwen
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=""
W=../productguard-workspace
cat "$W/outputs/qwen21-dev-v1/072/target/record.json"
nl -ba scripts/run_qwen21.py | sed -n '115,158p'
```

按实际环境定位库文件。这里使用 Python 找安装目录，避免照抄环境的绝对路径。

```bash
D=$(python -c 'import diffusers, pathlib; print(pathlib.Path(diffusers.__file__).parent)')
P="$D/pipelines/qwenimage21/pipeline_qwenimage21.py"
T="$D/models/transformers/transformer_qwenimage21.py"
S="$D/schedulers/scheduling_flow_match_euler_discrete.py"
nl -ba "$P" | sed -n '657,696p'
nl -ba "$P" | sed -n '766,828p'
nl -ba "$T" | sed -n '922,976p'
nl -ba "$S" | sed -n '506,526p'
```

### 11.2 运行配套的 CPU 伴读脚本

```bash
python scripts/trace_qwen21.py
# 可选，额外加载本地 VAE 做一次 FP32 参考图编码
python scripts/trace_qwen21.py --vae
```

脚本需要仓库同级工作区已有的权重、冻结输入及历史记录。它不下载文件，不写入结果目录，不调用生成管线的完整 40 步，也不依赖 vLLM。第一次学习只运行第一条就够了。

- [layout L36](../../scripts/trace_qwen21.py#L36) 调用安装版本的 `encode_prompt`。一个拦截对象在真实 Processor 完成后截取输入并抛出专用信号，在昂贵的图文前向前停下。它没有伪造语言模型输出。脚本根据真实 token ID 与图像形状重建槽位，并用模型的 `build_token_metadata` 校验。
- [scheduler_lab L75](../../scripts/trace_qwen21.py#L75) 读取真实调度配置，输出时间表并用 `0.8` 和 `0.3` 验证一次标量更新。
- [cache_lab L90](../../scripts/trace_qwen21.py#L90) 建立第 06 节的十位置小模型。第一次前向保存前缀，第二次改变目标与时间。再用第二次的同一输入完全重算，比较目标四行。当前 CPU 运行的最大绝对差为 0，脚本使用 `1e-5` 容差。该结果只覆盖这个小例子。
- [main L109](../../scripts/trace_qwen21.py#L109) 用有序整数检查 pack 与 unpack 可逆。`--vae` 还调用真实的 `prepare_latents`，打印参考与目标形状。该检查不代表 VAE 的压缩与解码无损。

读输出时优先找这几行：

```text
072 T2 ref_wh [(1024, 1024)] target_wh (1024, 1024) vae_input (1, 4, 1, 1024, 1024)
  pixels (4096, 1536) grid [[1, 64, 64]] ids (1, 1106) drop 14 kept 1092
  ref_slots 1024 other 68 slots_total 2116 prefix 4164 target 4096 joint 8260
pack/unpack OK (1, 4096, 64)
toy only: full, cached, prefix K, max diff (1, 10, 64) (1, 4, 64) (1, 6, 1, 128) 0.0
072 CPU FP32 noise, reference (1, 4096, 64) (1, 4096, 64)
```

### 11.3 三个不用改模型的练习

1. **检查顺序。** 在 L709（`pipeline_qwenimage21.py`） 找返回顺序，在 L780（`pipeline_qwenimage21.py`） 找拼接顺序，在 L796（`pipeline_qwenimage21.py`） 找切片顺序。用红笔圈出每处的 X。
2. **练习推导。** 把 072 T2 换成 Q3，先遮住第 10 节表格。写出参考 latent 长度、目标 latent 长度、首步和缓存步块内新算的查询长度。
3. **定位失败。** 如果出现 `img_shapes accounts for ...`，回到 T L842（`transformer_qwenimage21.py`），检查参考输入是否按同一规则缩放、槽位是否按四倍展开、目标槽位是否只追加了一次。先核对计算关系，不要为了绕开异常截掉 token。

## 12 把源码读回到商品编辑问题

### 12.1 一个具体、尚未执行的后续验证

**问题**　008 圆盒去手后主标题可辨，原本可读的使用说明却出现变形。下一次动生成算法前，怎样区别压缩损失和其余生成过程带来的变化？

**先做一个重建对照。** 保留原图，沿 VAE 编码路径（`pipeline_qwenimage21.py`） 取得参考潜变量，正确撤销标准化后直接交给 VAE 解码，跳过随机目标和全部去噪步骤。把原图、重建图、已有 T2 成片的可读局部并排比较。前两张用相同坐标，生成图另取对应标签区域，同时保留未对齐整图。

- 若直接重建已损伤小字，说明这条编码解码路径本身就有风险。应先查原始分辨率、缩放和压缩，不宜直接把全部错误归因于提示词。
- 若直接重建清楚而成片改字，优先研究参考细节如何传入生成过程。一个可验证的入口是 L657–672（`pipeline_qwenimage21.py`） 的条件列表。原图在前，额外加入仅含可见标签的清晰裁图，保持原正向指令、种子和其他参数不变，观察小字是否改善、是否出现重复圆盒或虚构标记。
- 额外参考图会同时改变图文条件和 VAE 条件，所得结果只能支持“增加局部参考是否有用”，不能单独归因到某个编码器。重建对照也无法解释原手指遮住的内容。

这是由源码提出的实验假设，**本次没有执行重建或新编辑**。先把一条路径讲清楚，再决定是否值得做。位置变化只在干扰具体任务时处理。

### 12.2 合上文档后的八道题

1. 072 的 T2 为什么在 `target` 目录？重新执行批次为何可能零推理？
2. 图文编码器和 VAE 分别看到了什么格式的图？哪一路真正提供待解码的目标？
3. `[1,4096,64]` 的两个数各是什么意思？为什么 043 的参考和目标长度不同？
4. 参考图已进入 Qwen3-VL，为什么生成模型还要接收 VAE 的图像序列？
5. 为什么 072 的 T2 是 8260 个联合位置？Q3 呢？
6. 参考和文字能缓存需要哪两个条件？缓存后目标能否读到参考？
7. 为什么 40 步会用 41 个 sigma？更新式中是正号还是负号？
8. 桌子消失、椅子保留，能否说明程序给椅子做了像素锁定？

### 12.3 核对答案

1. 早期点名诊断正好匹配后来的 T2 规格，映射到原证据。通过检查的记录直接复用，只有缺项才会被调度。
2. Qwen3-VL 看白底合成的 RGB 副本和指令，VAE 看归一化 RGBA 单帧张量。最终待解码的是独立随机初始化并反复更新的 X。
3. 4096 是位置数，64 是每个位置的特征维数。043 的图像条件按面积变化，目标按指定宽高生成。
4. 图文上下文化与潜空间参考提供两种信息。生成模型用真实图像潜变量填充展开后的视觉位置，保留非图像位置的上下文特征。
5. T2 为 `68 + 4096 + 4096 = 8260`。Q3 为 `100 + 8192 + 4096 = 12388`。Q3 缓存步的块内查询仍为 4096。
6. 前缀无法读取目标，且前缀时间调制固定。目标仍可通过每层缓存的 K、V 读取前缀。
7. 40 个区间需要 41 个端点。公式是加上 `(下一 σ − 当前 σ) × 预测速度`，其中本例括号为负。
8. 不能。项目用正向指令和参考图提供条件，生成整幅新画布。效果要看具体成片。

**今晚的完成标志**　不用背整份代码。能独立画出两条输入路径，解释 `R、C、X` 的关系，手算 8260 和第一次更新，再说清一个可以验证的编辑问题，就达到了本次学习目的。

---

## 附录　关键张量速查卡

L 为单样本去前缀后图文长度，072 T2 中 L = 1092。表中“推导”来自源码和实测的输入布局，不代表读取过真实 GPU 中间张量。

| 执行位置 | 变量 | 072 T2 形状 | 依据 |
|---|---|---|---|
| 像素处理 | `vae_images[0]` | `[1,4,1,1024,1024]` | CPU 核对 |
| 图文预处理 | `pixel_values` | `[4096,1536]` | CPU 核对 |
| 图文预处理 | `input_ids` | `[1,1106]` | CPU 核对 |
| 去系统段 | `prompt_embeds` | `[1,1092,4096]` | 推导 |
| 参考编码 | `input_images_latents` | `[1,4096,64]` | CPU 真实 VAE |
| 目标初始化 | `latents` | `[1,4096,64]` | CPU 核对形状 |
| 图像拼接 | `latent_model_input` | `[1,8192,64]` | 推导 |
| 追加目标槽位 | `img_mask` | `[1,2116]` | CPU 重建布局 |
| 首步整条序列 | `joint_hidden_states` | `[1,8260,4096]` | 推导 |
| 单层缓存 | 前缀 K 或 V | `[1,4164,32,128]` | 推导 |
| 缓存步进入块 | `joint_hidden_states` | `[1,4096,4096]` | 推导 |
| 截取目标后 | `noise_pred` | `[1,4096,64]` | 推导 |
| 解包 | 解码前潜变量 | `[1,64,1,64,64]` | 推导，另有整数往返检查 |
| 文件 | `raw_canvas.png` | RGBA，1024 × 1024 | 历史实跑 |

### 继续查阅

[项目主线](https://github.com/LoveSeele-max/ProductGuard/blob/main/docs/plans/roadmap.md) · [六件商品实验](https://github.com/LoveSeele-max/ProductGuard/blob/main/docs/runs/qwen21-dev.md) · [目标商品实验](https://github.com/LoveSeele-max/ProductGuard/blob/main/docs/runs/qwen21-target.md) · [构图对照](https://github.com/LoveSeele-max/ProductGuard/blob/main/docs/runs/qwen21-t3.md)

核对本地安装文件时，可将 SHA-256 的前 12 位与以下记录比较。若有差异，优先按函数名找当前实现。

| 文件 | SHA-256 前缀 |
|---|---|
| `pipeline_qwenimage21.py` | `e75e4ce38d38` |
| `transformer_qwenimage21.py` | `7a3393f89b1e` |
| `autoencoder_kl_qwenimage21.py` | `1e29f252dbdd` |
| `scheduling_flow_match_euler_discrete.py` | `5448bbfe1532` |
