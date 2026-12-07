# DiffSinger → ggml 推理引擎：调研报告

> 目标仓库：<https://github.com/KakaruHayate/diffsinger.cpp-dev>（本轮为空仓，尚未落地代码）
> 参考权重：`J:\MODEL1116\DiffSinger-merge-pr-333-mulaw\checkpoints`（基于 `KakaruHayate/DiffSinger` 分支 `merge/pr-333-mulaw`）
> 调研环境：Windows 10/11 x64，RTX 2070 8 GB（驱动 630.20），Xeon E5-2675 v3 16C/32T @1.8 GHz，32 GB RAM，Vulkan SDK 1.4.363.0，VS2019/VS2022，CMake 4.4.3
> 本轮只做调研与方案，不写实现代码。

---

## 0. 摘要（结论先行）

1. **模型侧已经“定型”，可以直接按 ONNX 部署图 1:1 拆分**。参考权重的产物 `artifacts/` 里已有官方 exporter 生成的分阶段 ONNX：duration 模型 = `linguistic` + `dur`(+`variance`)，variance 模型 = `linguistic` + `pitch` + `variance`，acoustic = `fs2+aux_decoder+reflow` 合并图，vocoder = 独立图。GGML 引擎按同样的阶段边界建图即可，不需要再发明部署接口。
2. **算力结构决定了优化重点**（20 s 音频，T=1722 帧@86.13 fps，**acoustic 默认 20 步、其余 10 步**，本报告解析模型）：

   | 阶段 | 参数量(f32) | GMAC/20s | 占比 | ONNX-DML 实测（默认步数） | ONNX-CPU 实测 |
   |---|---:|---:|---:|---:|---:|
   | duration（linguistic+dur） | 21.1 M / 84 MB | 6 | 0.3% | 30 ms | 58 ms |
   | variance（linguistic+pitch+variance） | 29.5 M / 118 MB | 220 | 12% | 326 ms | 2 922 ms |
   | acoustic（fs2+aux+reflow×20） | 69.2 M / 277 MB | 1 130 | 64% | 693 ms | 10 078 ms |
   | vocoder（NSF-HiFiGAN mini_nsf） | 14.1 M / 57 MB | 423 | 24% | 272 ms | 5 012 ms |
   | **合计** | **134 M / 536 MB** | **1 779** | 100% | **≈ 1.32 s** | **≈ 18.1 s** |

   → Vulkan 的主战场是 **acoustic 的 20 步 reflow**（纯 matmul 堆出来，占 64%）；cache-dit 式跨步复用（用户实测约“20 步开销 → 11 步开销”）对 acoustic 收益最大。vocoder 占 24%（gsv.cpp 已有 68 ms/3.4 s 的实现可参照）；CPU 的主战场是 acoustic + vocoder。
3. **声码器以 `gsv.cpp` 为参考（用户指定；GAME_GGML/pc-nsf 的旧研究已过时，只保留教训）**。`gsv.cpp` 的 ggml F32 HiFi-GAN 采用 **sub-pixel 上采样 + 全部卷积走 `ggml_conv_direct_1d_fused`（bias/LeakyReLU/输入 scale/slope/残差全部融合进同一个 kernel）**，RTX 2070 上 3.4 s 音频声码器 **~68 ms**（ONNX 旧实现 ~114 ms，即 ggml 已反超 ONNX）；其 ggml 栈是 **llama.cpp @ `f0c41e0` + 一枚 334 KB 总补丁**（learned ops + qvac ops + **GRU 算子** + Vulkan conv_direct/pipeline cache），不是旧的 ggml v0.19.0 五补丁栈。DiffSinger 的 mini-NSF 需要在此之上补“谐波激励源注入”（source_conv，1→128 通道，i=1 级），其余结构直接沿用。
4. **ggml 侧的主要风险不在“能不能算”，而在 Vulkan 的 matmul/conv 效率与精度纪律**。所需算子（matmul、layernorm、conv1d/dwconv、subpixel、softmax、RoPE、sin/cos、tanh、leaky、GRU、融合 op）大多有 CPU/Vulkan 路径（见 §8 与 `_research/ggml_ops_matrix.md`）。**GRU 目标走 Vulkan**（扩 shader/fused kernel）；滑窗注意力用“全 T×T + host bias mask”；谐波激励放宿主 CPU。
5. **精度策略（用户已拍板）**：**只有声码器是 f32 红线**；**其余模块默认 f16 权重 + f32 计算（P1）**，P0 f32 只用于对拍/参考。f16 激活、q8/q4、coopmat2 等**只作为实验档**，不进入默认发布。依据：训练是 16-mixed（AMP）+ Triton fp16 tensor-core Linear+SoftSignGLU（f32 累加），f16 权重推理在训练分布内。
6. **加速清单**（按收益/风险排序）：① conditioner 投影只算一次、每步复用；② reflow 展开成单图（消除 ONNX Loop 的 host 同步）；③ GRU 走 Vulkan（扩 `gru.comp` 到 H=384 + 融合 `Wih·x`）；④ SoftSignGLU 融合 op；⑤ stretch 表预烘 + key_shift/speed/spk 常量预计算 + 时间步表 host 预计算；⑥ Vulkan 持久化 pipeline cache；⑦ CPU 常驻线程池；⑧ **cache-dit 跨步缓存（默认关闭；Knob 需针对 LynxNet2 重新扫描——它不是 DiT，但每个 block 可类比 DiT block）**。
7. **建议的验收线**（RTX 2070，20 s 音频、acoustic 20 步，端到端，暖机后，**cache-dit 默认关**）：
   - Vulkan：**≤ 2.0 s（对齐 ONNX-DML 1.32 s × 1.5）**，冲刺 ≤ 1.5 s；声码器 ≤ 450 ms、acoustic ≤ 800 ms、variance ≤ 250 ms。cache-dit 作为可选优化，开启后目标 ≤ 1.2 s。
   - CPU（16 线程）：**≤ 18 s（≈ ONNX-CPU 18.1 s）**，冲刺 ≤ 15 s。
   - 精度：声码器 f32 单测 corr ≥ 0.9999999（CPU 金标准）、Vulkan ≥ 0.9999998；acoustic/variance 默认 f16 档输出 mel/pitch 曲线 corr ≥ 0.99999；整条链路听感 A/B 不劣于 ONNX。
   - macOS：本期不做 Metal，用 **Vulkan(MoltenVK)** 做兼容验证（后端仍是 Vulkan 路径）。

---

## 1. 任务范围与“定版”结论

### 1.1 定版基线

| 项 | 结论 |
|---|---|
| 上游 | `openvpi/DiffSinger`。本地 `J:\DiffSinger-main` 的 **`merge/pr-333-mulaw` @ `51ec5a4`** 即第一基准：它 = 上游 `cb7869b`（#356） + 手工 merge 的 **PR #333**（`da0436e`） + RMVPE 去 torchaudio。上游 main 现 HEAD `17d8140`（#359）与 `cb7869b` 只差 1 个提交，**无模型/导出数值变化**；PR #333 上游仍 open（`merged:false`），fork 版与 PR head `f38b46f` 逐 blob 相同。 |
| 参考权重 | `J:\MODEL1116\DiffSinger-merge-pr-333-mulaw\checkpoints`（acoustic 80000 步 / duration 46000 步 / variance 44000 步 / pc_nsf_hifigan_2025.02） |
| 代码状态 | 参考权重对应 **committed HEAD `51ec5a4`**（训练/导出参考）；本地 7 个未提交文件是 **inpaint 推理/导出层扩展**（不改变训练与权重；`1115_acoustic` 与 `1115_acoustic_inpaint` 的 133 个具名权重逐字节相同，仅图结构 537→563 节点）。golden = `1115_*`（11-16 导出）；`1115_variance_inpaint`（11-28）是更晚实验变体，**不要当基线**。 |
| 模型组合 | `lynxnet2` backbone（`softsign_glu`，k=31，acoustic 1024ch×6L）+ **attention 型 duration predictor**（滑窗半径 8、4 block、4 head、256 隐） + ConvNeXt shallow-diffusion aux decoder + reflow（T_start=0.4，**acoustic 默认 20 步、variance 10 步**，连续加速） |
| 灵活项 | `use_mix_ln`（0/1，参考=**关闭**，`mix_ln_layer=[0,2]` 待用）、`use_stretch_embed`（参考=**开**，含 1 层 GRU）、`use_key_shift_embed`/`use_speed_embed`（参考=开）、`use_dual_timestep`（推理期无效）、`use_shallow_diffusion`、**variance 值域/clamp（直接存原值，不设 `voicing_domain` 字段）**、variance 多特征数 |
| ggml 栈 | 跟随 `gsv.cpp`：**llama.cpp @ `f0c41e0` + 单枚 334 KB 总补丁**（learned/qvac/GRU/融合算子 + Vulkan conv_direct + pipeline cache），见 §8.1 |
| 配置 | **新增 `model_config.json`（类 HF config）**：arch 维度、`rope_theta/interleaved`、`use_mix_ln`/`mix_ln_layer`、`use_stretch_embed`、各 variance 的 **train range + clamp 原值**（不设 `voicing_domain`）、mel 参数、默认步数、cache-dit 参数；`dsconfig.yaml` 只当 OpenUtau 兼容外皮 |
| 模块化 | **linguistic / dur / pitch / variance / acoustic / vocoder 各自独立 GGUF**，manifest 描述 1-to-many（一个 linguistic 可服务多个头）；duration 的 variance/pitch 陪练头不导出 |
| 部署拆分 | 与官方 exporter 的 `artifacts/<exp>/*.onnx` + `dsconfig.yaml` 语义一致（见 §3） |
| 可变性 | 模型目录 + `model_config.json` 描述能力；引擎按配置选择图分支（不是按模型名硬编码） |

> **注意 A**：本地 `J:\DiffSinger-main` 工作树有 7 个文件未提交改动（inpainting/opec 方向）。参考权重的 `artifacts/` 是 `std`（非 inpaint）导出，`1115_acoustic_inpaint/*` 另有一套。**首版以 std 为准，且不做 inpaint**（用户决定；接口不含 `ref_mel/inpaint_mask`）；pitch/variance 的 **retake 保留**（OpenUtau 编辑需要）。
>
> **注意 B（集成前置风险）**：参考模型的 duration 是 `dur_type: rel`（ONNX 输入强制要 `word_div/word_dur`），但本地 OpenUtau 快照（`J:\github\OpenUtau-allinone4-pre`）的 `DiffSingerConfig.cs` **没有 `dur_type` 字段**、phonemizer 也不喂 `word_div/word_dur`；上游 OpenUtau master 已修复（会探测图输入）。集成前必须先升级 OpenUtau 或写 adapter 补这两个输入（详见 `_research/openutau_integration.md`）。

### 1.2 为什么“定版”可以很窄

ONNX 部署图已经把“模型到底怎么跑”编码成了 4 个阶段的固定子图。只要 GGML 复现这 4 个阶段 + 阶段间的少量宿主侧数值处理（RhythmRegulator、LengthRegulator、mel2ph、f0 换算、方差域变换、谐波激励），就能得到与官方部署一致的音质。**不需要**支持训练期的所有分支（DDPM、非 reflow、非 shallow diffusion、`fs2` 型 duration predictor 等）——这些作为“配置拒绝”明确报错即可。

### 1.3 必须与上游保持同步的两个 recent 语义

1. **PR #333 / μ-law voicing**：voicing 的训练目标从 dB 改为 μ-law 压缩域 `y = log1p(255·rms)/log1p(255)·96 − 96 ∈ [−96, 0]`。**归一化 range 证据**：`param_adaptor.py` 里 mulaw → `(-96, 0)`、db → `(-96, -12)`；`1115_variance.variance.onnx` 反归一化常量 `Mul=[38,48,10] / Add=[−58,−48,0]`（voicing 用 d=48, m=−48 = `[-96,0]`）。对引擎的影响：① 归一化/反归一化范围来自 `model_config.json`，不能写死；② 供 UI 编辑的 voicing 曲线量纲随模型而变——**按用户决定，不引入 `voicing_domain` 字段，直接存 train range + clamp 原值**；③ 声学模型的 voicing embedding 输入是**模型域原值**，不做反变换；④ OpenUtau 侧对 voicing 曲线只做 `(user−100)*12/100` 再 clamp 到模型 range，同一数值在两种模型下含义不同，adapter 需按 range 映射。
2. **PR #352/#353/#354/#356 / `dur_type: rel`**：duration predictor 输出连续“词内相对时长分配”（`softmax(logits) × word_budget`），随后由引擎做 **RhythmRegulator**（含 `word_dur_in/alpha/eps=1e-5`）→ **累计边界 `cumsum().round()`（half-even）后差分**（#353，不再逐项取整、不再 +0.5）→ 整数帧。C++ 必须复刻这套逻辑，否则 mel2ph 错位。`dur.onnx` 实测输出连续值；`[2,2,1]/[8,3,4]` 时每个 word 内和精确等于预算。
3. **配置语义坑**（容易漏）：`rope_theta`/`rope_interleaved` 不在 state_dict 里，需从 config 读（参考=θ1000/interleaved=false）；`use_pos_embed=false` 会连带关闭 RoPE（代码里 `use_rope` 仅在 `use_pos_embed` 为真时生效）；`use_conditioner_cache` 只是把 conditioner 投影从 Linear 换成 Conv1d（导出时被外提），实现时应**无条件外提**；`use_laurel_block` 是死键（不影响推理）。
4. **`dur_type: rel` 下 RhythmRegulator 是否必需？——已查证：不需要它的“按词重归一化”，但仍需要整数化。** 本轮实测（`_research/rr_check.py`，用真实 `dur.onnx` 在 4 组形状 ×10 次随机输入）：
   - rel 输出满足 `Σ_{ph∈word} ph_dur_pred = word_dur`（浮点误差 ≤1e-5）；
   - “RhythmRegulator 重归一化 + cumsum round diff”、“直接 cumsum round diff”、“按词 cumsum round diff”三种算法**逐帧结果完全一致（0 帧不同）**，且每词取整后的帧数和都精确等于预算；
   - 结论：引擎只需 **`ph_acc = round_half_even(cumsum(ph_dur_pred)); ph_dur = diff(ph_acc, prepend=0)`**（f32 累加）；RhythmRegulator 的 `alpha_w` 重归一化在 rel 模型下数学上冗余（可作为 bit-compat 可选开关保留）。variance 阶段内部的 RhythmRegulator 同理。
   - 注意：`word_dur` 仍必须由 UI/宿主给（它是时长预算），只是不需要再按预算二次缩放。

> 详细核对见 `_research/upstream_verify.md`（并行调研产出，含兼容矩阵与逐项“漏实现会怎样”）。

---

## 2. 权重与产物清单

### 2.1 参考 checkpoint（f32 全量）

| 模型 | ckpt | 参数 | f32 体积 | 张量数 | 备注 |
|---|---|---:|---:|---:|---|
| acoustic | `1115_acoustic/model_ckpt_steps_80000.ckpt` | 69 196 288 | 277 MB | 197 | `model.*` 前缀；含 fs2、aux_decoder、diffusion(velocity_fn) |
| duration | `1115_duration/model_ckpt_steps_46000.ckpt` | 21 116 377 | 84 MB | 181 | variance 类模型，`predict_dur=True`、`predict_pitch=False`。**它自带的 variance/pitch 头是训练期“陪练”（duration 梯度不友好、单独训练信息量不足），部署不需要 → 引擎只加载 linguistic + dur 两个子图，可省 23.7 MB** |
| variance | `1115_variance/model_ckpt_steps_44000.ckpt` | 29 522 568 | 118 MB | 250 | `predict_dur=False`、`predict_pitch=True`、melody encoder、3 个方差 |
| vocoder | `pc_nsf_hifigan_.../model.ckpt` | 14 143 234 | 57 MB | 293（含 weight_g/v） | `generator` dict；必须 weight_norm materialize 后使用 |

### 2.2 官方 ONNX 产物（已存在，可直接当“参考实现/金标准”）

`J:\MODEL1116\DiffSinger-merge-pr-333-mulaw\artifacts\`：

| 目录 | 文件 | 大小 | 节点数 | 用途 |
|---|---|---:|---:|---|
| `1115_acoustic` | `1115_acoustic.onnx` | 286 MB | 537（含 Loop body 156） | fs2+aux+reflow 全链，输入含 `depth/steps` |
| `1115_duration` | `.linguistic.onnx` / `.dur.onnx` / `.variance.onnx` | 60/13/24 MB | 330/313/86 | duration 阶段 |
| `1115_variance` | `.linguistic.onnx` / `.pitch.onnx` / `.variance.onnx` | 60/51/24 MB | 306/406/86 | variance 阶段 |
| `pc_nsf_hifigan_...`（`J:\GGML-GAME\pc-nsf-hifigan-benchmark\bin\nsf_hifigan.onnx`） | 56.6 MB | 272 | 声码器 |

每个目录都有 `dsconfig.yaml`（部署契约，OpenUtau 读它）和 `*.emb`（说话人 mix embedding，f32 `[1,1,384]`）。

### 2.3 体积规划（供 GGUF 设计）

| 策略 | acoustic | duration | variance | vocoder | 合计 |
|---|---:|---:|---:|---:|---:|
| f32 全量 | 277 MB | 84 MB | 118 MB | 57 MB | 536 MB |
| 非声码器 f16 权重 + 声码器 f32 | 138 MB | 42 MB | 59 MB | 57 MB | 296 MB |
| 非声码器 q8_0（仅 matmul 权重）+ 声码器 f32 | ~70 MB | ~21 MB | ~30 MB | 57 MB | ~178 MB |

首版建议 **f32 全量**（与 ONNX 对拍最干净），f16 权重作为可选转换档位（`--dtype f16`），q8 留到“移动端/低内存”需求明确后再评估。声码器无论哪个档位都**不得低于 f32**。

---

## 3. 推理管线与逐阶段图

### 3.1 总管线

```
score (notes + 歌词/音素)
  │  [OpenUtau / 宿主侧] 音素切分、word_div/word_dur、note_midi/note_rest/note_dur、spk mix、pitch/expr/retake 曲线
  ▼
(duration) linguistic → dur_predictor → ph_dur_rel
  │  [宿主侧] RhythmRegulator(word_dur) → LengthRegulator → mel2ph；ph_dur(整数)
  ▼
(variance) linguistic → pitch_reflow → pitch 曲线（MIDI）
  │                        └→ variance_reflow → breathiness/voicing/tension（帧级）
  │  [宿主侧] pitch → f0 = 440·2^((pitch−69)/12)；按 mel2ph 展开/重采样到帧
  ▼
(acoustic) fs2(condition) + aux_decoder(aux_mel) + reflow×10 → mel [T,128]（log-e 域，spec_min=-12/spec_max=0 反归一化）
  ▼
(vocoder) mel + f0 → 谐波激励（宿主） → conv_pre → 5×subpixel 上采样 + 15 ResBlock1 → conv_post → tanh → wav 44.1 kHz
```

### 3.2 各阶段图事实（来自 ONNX 图逐节点核对）

**(a) duration 阶段**
- `linguistic`（word 模式）：输入 `tokens[1,T_ph]`、`languages[1,T_ph]`、`word_div[1,T_w]`、`word_dur[1,T_w]`；词级 onset embedding + word_dur embedding；4 层 384-d encoder（2 head、RoPE θ=1000、interleaved=false、ffn k=3 内宽 1536、GELU）；输出 `encoder_out[1,T_ph,384]`、`x_masks[1,T_ph]`。
- `dur`：`midi_embed`(ph_midi∈[0,127]) + encoder_out → 4×SlidingWindowBlock（d=256，4 head，window=17，per-head relative bias，GELU ffn×1024），`out_norm+out_proj` 出 logits；**词内 softmax × word_dur** 得连续相对时长。
- 关键数值：`mel2ph` 由 `word_div` 的 LengthRegulator 语义生成；`x_masks = tokens==0`；空词/零时长有专门 fallback（`clamp_min(0)`，空行 mask 用 −1e4 而非 −inf）。

**(b) variance 阶段**
- `linguistic`（phoneme 模式）：`tokens/languages/ph_dur` → 4 层 384-d encoder → `encoder_out`。
- `pitch`：把 `encoder_out` 按 `ph_dur` 展开（`mel2x_gather`，`F.pad` 左 1）→ `stretch_embed`（**本模型 `use_stretch_embed=false`，无 GRU**）→ melody encoder（note_midi/note_rest/note_dur，4 层 128-d）按 `mel2note` 展开相加 → `pitch_retake_embed`、`delta_pitch_embed(delta/12)`、`spk_embed` → **LYNXNet2 512ch×6L，out_dims=64（repeat_bins），10 步 reflow** → 反归一化取 mean + `base_pitch` + clamp → `pitch_pred[T]`。
- `variance`：`encoder_out` 展开 → `+pitch_embed(pitch/12)` → 3 个方差 embedding（`×retake mask`）→ **LYNXNet2 384ch×6L，out_dims=72（3×24 repeat bins），10 步 reflow** → 反归一化 mean + clamp（breathiness/voicing `[-96,0]`，tension `[-10,10]`）。
- 10 步采样均为 Euler、`t_start=0`（variance 无 shallow diffusion），时间缩放 1000。

**(c) acoustic 阶段**
- `fs2`：`txt_embed×√384` + `dur_embed(log1p(dur))` + `lang_embed(languages×cross_lingual_mask)` + `spk_embed` → 4 层 encoder → 按 `mel2ph` gather 得 `condition[T,384]`；再叠加 `stretch_embed`（表查找 0..1000 + **GRU 384×1 层**）、`pitch_embed(log1p(f0/700))`、方差 embedding（`×1/96`、tension×0.1）、`key_shift_embed(gender×[−5,5]/12)`、`speed_embed(velocity clip[0.5,2])`、`spk_embed`。
- `aux_decoder`（ConvNeXt）：`inconv 384→512 k7` + 6×(dwconv 512 k7 + LN + `pwconv1 512→2048` + GELU + `pwconv2 2048→512` + γ) + `outconv 512→128 k7` → `aux_mel[T,128]`（shallow diffusion 的起点）。
- `reflow`：输入 `condition[T,384]`、`x_aux=aux_mel`、`depth`（标量，`t_start=max(1−depth,0.4)`）、`steps`（默认 20）；`noise` 由引擎 RNG(seed) 生成；`x = t_start·norm(aux_mel) + (1−t_start)·noise`；20 步 Euler，每步 `x += v(x, t·1000, cond)·dt`；`denorm_spec` → `mel = x·6 − 6`。cache-dit 通过跨步复用把有效步数降到约 11。
- **backbone（每步）**：`input_projection`(128→1024) + **conditioner_cache**（`Conv1d(384→1024,k1)` 对 condition 的结果，整句只算一次，每步直接加） + `diffusion_embedding`(sinusoidal 1024 → 4096 → GELU → 1024，按 t) + 6×(LN → dwconv k31(1024 groups) → Linear(1024→2048) → SoftSignGLU → Linear(1024→2048) → SoftSignGLU → Linear(1024→1024)) + LN + `output_projection`(1024→128)。ONNX Loop body 实测 **156 节点/步**。
- 细节：`spec_min=[-12]`，`spec_max=[0]`；`mel_base='e'`；`use_mixed_precision_layer_norm`（LN 强制 f32）；SoftSignGLU = `out·softsign(gate)`（ONNX 里是 Split→Abs→Add→Div→Mul 5 个节点）。

**(d) vocoder**
- mini_nsf：`source_sr=5512.5`、`upp=64`；`f0[T]` → 宿主 fastsinegen → `source[T×64]`；`mel[T,128]` → `conv_pre(128→512,k7)`（含 +bias）。
- 5 级上采样：`rates=[8,8,2,2,2]`、`kernels=[16,16,4,4,4]`、通道 `[256,128,64,32,16]`；采用 **sub-pixel 分解**（K=2 卷积 + 相位交织），第 2 级（i=1）注入 `source_conv(1→128,k1)`。
- 每级 3 个 ResBlock1（k=3/7/11，dilation=1/3/5；每块 3×(k 卷积 + k3 卷积)），三支**并行求和**，末尾 `scale 1/3 + leaky 0.01`、`conv_post(16→1,k7)`、`tanh`。
- 数值红线：conv 是**互相关**（numpy 参考要翻核）、`conv_post` 前 leaky=**0.01**、resblock 并行、bias 恒 f32。

### 3.3 宿主侧（不进图）的数值处理

| 处理 | 位置 | 说明 |
|---|---|---|
| 音素/音符/词分组输入 | OpenUtau → 引擎 | 引擎接收 phoneme id + word_div/word_dur + note 曲线，不负责 G2P/分词 |
| RhythmRegulator | duration → variance 之间 | 相对时长 → 整数帧（累计边界 round，无 0.5 offset） |
| LengthRegulator / mel2ph | 同上 | `mel2ph[t]` ∈ [1,T_ph] 或 0 |
| pitch → f0 | variance 后 | `f0 = 440·2^((midi−69)/12)`；unvoiced 帧 f0=0；acoustic 内部再做 `log1p(f0/700)` |
| 方差域 | variance 后 | 输出即模型域（参考权重为 μ-law `[-96,0]`）；曲线量纲/范围由 `model_config.json` 的 variance ranges 决定（不设 domain 字段） |
| 谐波激励 | vocoder 前 | mini_nsf fastsinegen（相位累计/模 1/差分插值）在 CPU 上算，结果 f32 上传；确定性、与 PyTorch 逐位对齐 |
| mel 反归一化 | acoustic 后 | `x·6−6`（由 spec_min/max 元数据决定） |
| 噪声生成 | reflow 采样 | 引擎自带 RNG（可 seed），用于复现实验；与 ONNX 的 RandomNormalLike 不追求逐位一致 |

### 3.4 可选/后续能力

- **retake / 局部重绘（pitch/variance）**：图输入已含 `retake`/`expr`，宿主侧按 mask 混合；M6。
- **inpainting（acoustic）**：`artifacts/1115_acoustic_inpaint/` 已提供 `ref_mel/inpaint_mask` 变体；`depth` 连续加速 + `rectify_inpaint` 逻辑在 `deployment/modules/rectified_flow.py` 中；M6。
- **speaker mix**：`*.emb` 是 `[1,1,384]` 的 mix 结果，引擎只做 `condition += spk_embed`；多说话人切换 = 换 emb 文件。
- **glide / 其他可选 embedding**：`use_glide_embed=false`（参考模型），接口保留字段即可。

---

## 4. 计算量模型与性能预算

### 4.1 解析算力（T=1722、300 音素、100 词/音符；1 MAC=2 FLOP）

| 子图 | GMAC | 说明 |
|---|---:|---|
| duration.linguistic + dur_pred | 6.0 | 编码器 4 层 + 滑窗注意力 |
| variance.linguistic + melody | 3.6 | |
| **variance.pitch_reflow** | **138.2** | 512ch×6L×10 步 |
| **variance.variance_reflow** | **78.4** | 384ch×6L×10 步（3×24 bins） |
| acoustic.linguistic + 条件 embedding | 5.7 | 含 conditioner 投影 0.7 |
| acoustic.aux_decoder | 24.9 | ConvNeXt 6 block |
| **acoustic.reflow_20step** | **1 099.0** | 1024ch×6L×**20 步**（默认），单点最大项 |
| **vocoder** | **423.0** | 92 个 conv：lvl1 169.7 / lvl0 84.9 / lvl2 95.7 … |
| **合计（默认步数）** | **1 779** | ≈ 3.56 TFLOP / 20 s 音频 |

> 由表可知：**acoustic reflow（64%）+ vocoder（24%）占 88%**；variance 12%；duration 可忽略。cache-dit 若把 acoustic 有效步数降到 ~11/20，则 acoustic 从 1 099 → ~604 GMAC，总 GMAC 降到 ~1 280（-28%）。
> 任何“先做 duration/variance”的里程碑都必须尽快进入 acoustic/vocoder 的性能验证，否则会在最后才发现瓶颈。

### 4.2 本机 ONNX 实测基线（同一台机器、同一输入形状，n=3 中位；acoustic 测了 10/20 步）

| 阶段 | CPU（16 线程） | DML（RTX 2070） |
|---|---:|---:|
| duration（ling+dur） | 58 ms | 30 ms |
| variance（ling+pitch+variance，10 步） | 2 922 ms | 326 ms |
| acoustic（10 步） | 5 228 ms | 390 ms |
| **acoustic（20 步，默认）** | **10 078 ms** | **693 ms** |
| vocoder | 5 012 ms | 272 ms |
| **端到端（默认步数）** | **≈ 18.1 s** | **≈ 1.32 s** |

（首次运行含会话/管线预热：DML acoustic 首跑 2.6 s、vocoder 首跑 1.0 s；引擎必须做 warmup。DML acoustic 10→20 步实测 390→693 ms，说明每步还有约 15 ms 的固定开销——单图展开可吃掉这部分。）

### 4.3 性能目标（建议写入验收；acoustic 默认 20 步）

| 指标 | Vulkan（RTX 2070） | CPU（16 线程） |
|---|---|---|
| 声码器 / 20 s | ≤ 450 ms（gsv 68 ms/3.4 s 外推 ≈ 350–450） | ≤ 6 s（M3 实测校准） |
| acoustic / 20 s（20 步） | ≤ 700 ms（DML 693）；开 cache-dit 后 ≤ 500 ms | ≤ 11 s（DML/ORT 10.1 s） |
| variance / 20 s（10 步） | ≤ 250 ms（DML 326） | ≤ 3.5 s |
| duration / 20 s | ≤ 30 ms | ≤ 80 ms |
| **端到端（默认）** | **≤ 2.0 s（冲刺 1.5 s）；cache-dit 后 ≤ 1.2 s** | **≤ 18 s（冲刺 15 s）** |
| 交互延迟（1 s 短句） | ≤ 300 ms | ≤ 1.5 s |
| 冷启动首跑 | ≤ 2.5 s（含管线缓存） | ≤ 1 s |

> 依据：DML 端到端 1.32 s（20 步）；gsv.cpp 的 Vulkan 声码器已反超同模型 ONNX（68 vs 114 ms）；若 acoustic 的 matmul 能达到 2–3 TFLOPS 有效算力且 20 步单图展开消除 per-step 开销，1.5–2.0 s 可达；cache-dit 再省 ~25–30%。

---

## 5. 精度合同（红线与验收）

### 5.1 红线与默认档（用户已拍板）

- **只有声码器是 f32 红线**：权重 f32、激活 f32、禁止 f16/HMMA/BF16 路径、禁止量化；权重不得裁剪/稀疏化。
- **其余模块默认 `f16` 权重 + f32 计算（P1）**；P0（全 f32）只用于参考对拍/调试。
- **其它精度（f16 激活、q8/q4、coopmat2）只做实验**，不进入默认发布。
- 依据：训练是 16-mixed（AMP fp16 激活 + f32 master 权重），LYNXNet2 的 Linear+SoftSignGLU 训练期走 Triton **fp16 tensor-core** kernel（f32 累加，eager 与 fused 只差 fp16 舍入 ~1e-3），因此 f16 权重推理在训练分布内。
- 精度/算子选择要同时看 ggml 的条件与速度效率：例如 coopmat2 在 Turing 上不一定触发、q4_K 要求 ne0%256=0（384 维不满足）、conv 权重不可量化等（见 §8.3）。

### 5.2 验收指标（建议）

| 对象 | 指标 | 阈值 |
|---|---|---|
| 单算子（CPU vs numpy/torch fp64） | max abs | ≤ 1e-6（conv1d/dwconv/subpixel/LN/attention/GLU） |
| 阶段输出（CPU，f32，固定噪声） | max abs / corr | ≤ 1e-5 / ≥ 0.9999999 |
| 阶段输出（Vulkan，f32） | corr / SNR | ≥ 0.999999 / ≥ 90 dB |
| 声码器 wav | corr / SNR | ≥ 0.999999 / ≥ 100 dB（CPU）；Vulkan ≥ 0.99999 / ≥ 80 dB |
| 整链 mel | corr | ≥ 0.99999（同噪声种子注入时） |
| 听感 | A/B vs ONNX | 无爆音/无金属声/无节奏漂移 |

> 前作经验：Vulkan fp32 的实测上限约 corr 0.99999985 / maxabs 6.1e-4（对 torch CPU 金标准）；DML 自己只有 0.99999697 / 2.1e-3。因此 Vulkan 门槛按“≥ DML 同级”定，CPU 按 1e-5 级定。

### 5.3 精度风险点与“降精度实验矩阵”

**风险点**

1. **SoftSignGLU**：f32 下无问题；训练本身在 fp16 激活上跑，但推理若用 f16 激活，gate 大幅值会饱和——需 A/B，不能只看 corr。
2. **LayerNorm eps** 因模块而异：encoder 的 `LayerNorm` eps=1e-12、`MixedPrecisionLayerNorm` 默认 1e-5、ConvNeXt 是 1e-6、duration 的 LN 默认 1e-5。**实现必须逐模块取 eps**，不能统一。
3. **RoPE**：θ=1000、interleaved=false（从 config 读，不入 state_dict）。
4. **Vulkan 隐式 f16**：旧栈发现 coopmat2 会把 f32 隐式转 f16（corr 掉到 0.999990）。新栈需用探针图确认；但**用户已允许把 coopmat2 当作“降精度候选”正式实验**，不再默认禁用。
5. **噪声不可复现**：ONNX 用 RandomNormalLike 无 seed；GGML 引擎自己管 RNG（seed/注入），对拍走“同噪声注入”，不与 ONNX 逐位比。

**降精度实验矩阵（P0 对拍用；P1 为默认；P2–P4 仅实验）**

| 档位 | 权重 | 激活/计算 | 定位 | 预期 |
|---|---|---|---|---|
| P0 | f32 | f32 | **参考/对拍/调试** | 基线 |
| **P1** | **f16** | **f32** | **默认（非声码器）** | 训练分布内，风险低 |
| P2 | f16 | f16（coopmat2 / HMMA） | 实验 | 取决于 kernel 路径，需实测 |
| P3 | q8_0（仅 matmul 权重） | f32 | 实验（低内存） | CPU 带宽收益；Vulkan 有激活 Q8_1 现场量化 |
| P4 | q4_K（仅 matmul 权重） | f32 | 实验（仅 ne0%256=0） | 384 维不可用 |

> 声码器只用 P0。P2–P4 若将来要转正，需重新过指标+听感 A/B。



---

## 6. 加速机制分析（对应需求“二”）

### 6.1 conditioner_cache（已有机制，必做）

ONNX exporter 已经把 `conditioner_projection`（`Conv1d(384→1024,k1)`）提到 reflow 循环外（图里 `/diffusion/backbone/cache.0`）。GGML 实现要点：
- 整句只算一次 `cond_cache[T,1024] = condition·W + b`，作为**常驻后端 buffer**；
- 每步（acoustic 默认 20 步）里直接 `x = input_projection(mel_t) + cond_cache + time_emb(t)`；
- 进一步：`input_projection` 不可与第一步合并（每步 mel 不同）；但 `cond_cache` 可跨“重新采样/换噪声/换 steps/换 seed”复用（只要 condition 不变），OpenUtau 的“重渲染”场景收益明显。

### 6.2 stretch_embed 查表（已有机制，必做）

- 声学模型：`stretch = round(1000·sr(mel2ph,dur))` ∈ [0,1000]，表 = `stretch_embed(arange(1001))`（SinusoidalPosEmb + 2 层 MLP）。
- **转换期预烘表**：把 1001×384 的表算好存进 GGUF（1.5 MB f32），运行期只做 `get_rows`；省掉每次 1.18 GMAC 的表构建与 3 个节点的 MLP。
- 表查找后接 **GRU（384 隐、1 层）**：逐帧串行，2000 帧约 885 MMAC 但依赖链长。**目标是用 Vulkan 实现**（方案 B：扩 `gru.comp` 到 H≤384；方案 C：fused kernel 把 `Wih·x` 也融进去，参考 ggmlR 的逐式语义）；CPU 兜底仅作为回退路径。
- variance 模型本权重 `use_stretch_embed=false`，但接口要支持开启（模型变体）。

### 6.3 key_shift / speed / spk embedding（部分时间恒定）

- `key_shift`（gender 曲线）和 `speed`（velocity 曲线）在 OpenUtau 里通常是**整句常量**；`spk_embed` 也通常是整句常量 → 可预计算成 `[1,384]` 向量、图里 broadcast add。
- **`breathiness/voicing/tension` 是 variance 模型的生成数值（逐帧曲线），不能当常量**（这里之前写错了，已更正）；它们只能逐帧算 embedding。
- 声学模型里还叠加 `pitch_embed`（逐帧，不可省）与 `dur_embed`（逐音素）。
- 预期收益：条件图中 3–4 个逐帧 384-d 线性层可省，对 1 s 级短句约 5–10 ms。

### 6.4 reflow 单图展开（本方案新增，收益最大）

- ONNX 的 `Loop` 导致每步 host 同步（DML acoustic 10 步 390 ms、20 步 693 ms → 每步约 30 ms，其中约 15 ms 是固定开销）。
- GGML 图**一次建 N 步（acoustic 20、variance 10）**，全部节点一次提交；Vulkan 内部批量 dispatch，消除 N 次 graph/loop 开销。
- 代价：图规模 ×N（acoustic ≈ 3.2k 节点、variance ≈ 1.2k 节点），建图 CPU 时间几 ms；T 变化时按需重建（尺寸桶缓存）。
- 预期：variance 阶段 DML 326 → ggml Vulkan 150–250 ms；acoustic 693 ms → 500–800 ms（20 步）。
- 与 cache-dit 配合：展开的图天然适合做“跨步缓存”——把某些 block 的输出做成持久 tensor，按 DBCache 策略跳过若干步重算（见 §6.7）。

### 6.5 Vulkan 专项

- **持久化 pipeline cache**（gsv 总补丁内）：冷启动图内 1.06 s → 0.35 s（旧栈实测，量级可参考）；交互式场景必做。
- **direct conv 1D**：vocoder 的 conv 全部走它；K≥3 gate 必须保留（subpixel 用 M=3 满足；source_conv K=1 用 mul_mat）。
- **coopmat2**：不再默认禁用；作为降精度候选（P2）显式实验。
- 避免每步/每句重建 pipeline；gallocr 复用 buffer。

### 6.6 CPU 专项

- gsv/llama.cpp 栈的 **fused direct conv**（`conv_direct_1d_fused`）+ `IM2COL_FAST_1D`；gsv 在 Vulkan 上 3.4 s 音频 68 ms；CPU 路径同源。
- 常驻 `ggml_threadpool`（默认 12–16 线程；本机 16C/32T，24 线程仅 +25%，进入访存墙）。
- **GGML_LLAMAFILE 保持 OFF**（前作实测在 Intel+MSVC 上是减速/不触发；llama.cpp 栈先保持默认）。
- matmul：acoustic 的 GEMM（M=T,N=2048,K=1024）形状对 CPU 友好；若慢，优先查线程数与 `repack`，而不是换算法。

### 6.7 cache-dit（默认关闭；参数需重扫）

- 用户实测：acoustic 20 步的开销可缩到约 11 步，收益高；但 **LynxNet2 不是 DiT**（只是每个 block 可类比 DiT block），gsv 的 DBCache 参数（`Fn=8`、`threshold=0.02`、warmup、downsample）不能直接照搬，**需要针对 LynxNet2 重新扫描**。
- 设计（作为可选加速，默认 `enable=false`）：在展开的 20 步图里对 backbone block 输出做跨步持久缓存；按 `Fn/threshold/warmup` 决定复用/重算，建图期生成跳步图变体；支持 API 覆盖与关闭。
- 实现要点：① 缓存 tensor 常驻后端 buffer；② 复用模式在建图时确定（避免动态控制流）；③ 先只在 acoustic 启用；④ 提供命中率/实际步数统计。
- 验收：默认关闭；开启时 mel corr、听感 A/B 与命中率/提速数据写入 benchmark。若 A/B 不稳定，保持默认关闭、仅作为高级选项。

---

## 7. 声码器专项（以 `gsv.cpp` 为准；GAME_GGML/pc-nsf 旧研究已过时）

> 用户指示：声码器看 `gsv.cpp` 的参考，GAME_GGML 之前的研究过时了。因此本节以 `J:\GPT-SoVITS\gsv.cpp`（本地完整源码，含 `src/gsv_vocoder_ggml.cpp`、`tools/export_gguf/export_vocoder_gguf.py`、`patches/0001-ggml-audio-patch-port-on-llamacpp.patch`）为第一依据；GAME_GGML 的 `pc-nsf-hifigan` 只保留“K≥3、f32 纪律、工程纪律”等历史教训，不再作为实现方案来源。

### 7.1 gsv.cpp 的声码器实现（直接作为蓝本）

- **图结构**（`gsv_vocoder_ggml.cpp`，48 kHz V5 HiFi-GAN，无 NSF 源）：
  `conv_pre(100→512,k7)` → 5 级 ×（subpixel 上采样 → 3×ResBlock1 并行求和）→ `conv_post(16→1,k7)` → `tanh`。
- **sub-pixel 上采样（关键，用户已拍板采用 M=3）**：把 ConvTranspose1d 换成**输入网格上的 3-tap conv1d + 相位交织**。导出器固定 `M=3`（`W = zeros((3, Cin, Cout*s))`，`kk=(1-m)*s + r + pad` 取原核），这样 **K=3 满足 Vulkan `conv_direct_1d` 的 `K>=3` 前提**，避免旧实现 K=2 的 shader 环形窗口 bug，也不需要 im2col 回退。
- **权重代价（已接受）**：subpixel M=3 比 M=2 多 50% 上采样权重：DiffSinger 声码器 M=2 约 **2.66 M 参数（10.7 MB f32）**，M=3 约 **4.00 M（16.0 MB f32）**，即 +1.33 M / **+5.3 MB**（声码器总参数 +9.4%）。用户决定采用 M=3，M=2 方案不再列入首版。
- **全部卷积走 `ggml_conv_direct_1d_fused`**：bias、LeakyReLU、输入侧 `in_scale/in_slope`（把上一级的 `/3` 与 leaky 折进下一级卷积的输入打包）、残差 add 全部融合进同一个 kernel；`conv_post` 用 `slope<0` 选择 tanh epilogue。整个声码器图基本只有：`CONV_DIRECT_1D` + `ADD`（resblock 求和）+ subpixel 的 `RESHAPE/PERMUTE/CONT` + 1 个 tanh。
- **加载/执行**：GGUF `no_alloc` → 前缀切片 `gsv_alloc_prefix_tensors` → 单 backend buffer 常驻；每次 forward 新建 `ggml_context`（no_alloc）+ `ggml_gallocr` + `ggml_backend_graph_compute`（**不用多后端 sched**；sched 只在 `GSV_VOC_PROFILE` 剖析时用）。
- **权重格式**：F32；`conv1d=[K,IC,OC]`（torch `[OC,IC,K]` 经 gguf-py 反序，不 transpose）；subpixel 权重按 `(CS,Cin,M)` 写出；bias `np.tile`；GGUF KV：`gsv.voc.{mel,sr,hop,ups,ups_k,res_k,res_dil,res_blocks,f32}`。

### 7.2 性能（RTX 2070，gsv.cpp 实测）

| 实现 | 3.4 s 音频声码器耗时 |
|---|---:|
| `ggml_conv_transpose_1d` 旧路径 | ~140 ms |
| sub-pixel + im2col | ~115 ms |
| sub-pixel + per-conv direct conv（无融合） | ~75 ms |
| **sub-pixel + direct conv + epilogue 融合（现态）** | **~68 ms** |
| ONNX 旧声码器（对照） | ~114 ms |

→ **ggml Vulkan 已反超同模型的 ONNX**。按 20 s/44.1 kHz/128 mel 线性外推，DiffSinger 声码器约 **350–450 ms**（实际以 M3 实测为准；mini-NSF 额外注入 1→128 的 source_conv，开销很小）。

### 7.3 迁移到 DiffSinger mini-NSF 的差异点

1. **谐波激励**：在宿主 CPU 用上游 `models.py::Generator.fastsinegen` 的公式生成 `source[T*64]`（f0→相位累计/模 1/差分插值），f32 上传；在 **i==1 级**（8×8 上采样后，采样率 5512.5 Hz）执行 `source_conv(1→128,k1)` 并加到主路。**source_conv 是 K=1**：Vulkan 的 `conv_direct_1d` 在 K=1 会崩，必须用 `mul_mat + transpose/cont + add`（gsv 同款）。
2. **通道/上采样**：DiffSinger 是 `rates=[8,8,2,2,2]`、`kernels=[16,16,4,4,4]`、通道 `[256,128,64,32,16]`、128 mel；subpixel 的 `M = (K+s-1)//s` 需按导出器同样固定为 3（零 pad 一个 tap），并保持 `kk` 映射公式。
3. **source 注入位置**与 mini_nsf 的 `source_sr/upp` 由 config 决定，不要写死 48k 参数。
4. 数值红线不变：全 f32、`conv_post` 前 leaky=0.01、内部 0.1、resblock 三支并行、conv 互相关。

### 7.4 历史教训（GAME_GGML 旧研究，仅保留结论，不作为方案）

- Vulkan `conv_direct_1d` 的 `K>=3` 前提（K=2 会确定性算错）——gsv.cpp 用 M=3 从设计上规避。
- f32 红线、`corr≥0.9999999`（CPU）/“≥DML 同级”（GPU）的验收口径。
- 前作 CPU 4.4 s vs ORT-CPU 4.7 s 的 fused direct conv 结论；ggml CPU 默认 16 线程（SMT 超订会变慢，gsv.cpp 同样验证 16>32）。
- 工程纪律（测量绑定、env 清理、patch 幂等、算子单测）见 §10.1。

---

## 8. GGML 算子与后端现状（缺口清单）

> 详细矩阵见 `_research/ggml_ops_matrix.md`（并行调研产出）。这里只列与本模型直接相关的结论与决策。

### 8.1 建议的 ggml 基线（跟随 gsv.cpp）

- **pin `llama.cpp` @ `f0c41e0168dfd4b5ef72b21d1a311b24cc7a894a` + `gsv.cpp/patches/0001-ggml-audio-patch-port-on-llamacpp.patch`（334 KB，单枚总补丁）**。补丁内容（实测自 patch 头 + 本地源码核对）：
  - learned ops：`IM2COL_FAST_1D`、`CONV_TRANSPOSE_1D` 扩展（groups/padding/output_padding）、`REL_POS_BIAS`、`SCATTER_ELEMENTS`、`ADD_LEAKY_RELU`、`CONV_DIRECT_1D(_fused)`；
  - qvac ops（CPU 融合核 + Vulkan shader）：`GRU`（batched、PyTorch 语义）、`ZERO_UPSAMPLE`、`CHANNEL_SHUFFLE`、`AFFINE_PRELU`、`SNAKE`、`SUPERTONIC_*`（layer_norm_channel / depthwise_1d / pw2_residual / bias_gelu / edge_pad_1d）；
  - transformer 融合：`LAYERNORM_AFFINE`（norm+affine 一趟）、`ADD_ACT`（add+bias广播+activation）；
  - Vulkan：grouped `conv_transpose_1d` shader、`conv_direct_1d.comp`（**本地源码实测 5 个 tile 变体**：e16/e32/e64/w64/w128）、`VK_EXT_shader_atomic_float` 探测、**磁盘持久化 pipeline cache**（本地源码已含 `ggml_vk_init_pipeline_cache` / 节流保存）；
  - CPU/CUDA/Metal 的 dispatch 与 `supports_op` 同步更新；ggml op 数 116→118。
  - 本地 `llama.cpp/ggml` 版本为 **ggml 0.26.0**（`project(ggml)` + `GGML_VERSION 0.26.0`），不是旧栈的 v0.19.0。
- 构建（gsv.cpp `docs/build.zh.md` 实测配方）：VS2022 x64 + Vulkan SDK；`-DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON`，Release；**不要 `GGML_NATIVE=ON`**（gcc 下代码生成退化 8–10×；MSVC 走 `/arch:AVX2` 不受影响）；Windows 产物是 `ggml*.dll`，需随 exe 分发。
- 维护策略：把 gsv 总补丁作为 vendored base（幂等 `PATCH_COMMAND` + stamp/marker），我们只追加一枚**小增量补丁**：
  1. `CONV_2D_DW`/或自写 `DWCONV1D` 支持 k=31（LYNXNet2）与 k=7（ConvNeXt）的 channel-major 直算；
  2. `GRU` 的 Vulkan 变体支持 `H=384`（现 shader `GRU_MAX_H=128`）；
  3. 可选：`SOFTSIGN_GLU` 融合 op（acoustic 每步 12 个 GLU 的 Split/Abs/Add/Div/Mul 5 节点 → 1 节点）；
  4. 可选：`LN+affine` 已由 LAYERNORM_AFFINE 覆盖，mix_ln 变体可直接用。
- 若 llama.cpp 上游继续前进：预期需少量 rebase；短期固定在 gsv 的 pin 上，避免上游 f16/coopmat 路径影响 f32 红线。

### 8.2 逐算子决策

| 算子 | 用途 | 决策 |
|---|---|---|
| `mul_mat` | 所有 Linear/attention/ffn | llama.cpp ggml 原生；Vulkan f32 GEMM 是性能核心 |
| `norm`+`mul`/`add` 或 `LAYERNORM_AFFINE` | LayerNorm（4 种 eps；可选 mix_ln） | 原生 / 融合算子（Vulkan shader 已有），eps 逐模块传 |
| `conv_direct_1d_fused` | 声码器全部 conv、ConvNeXt/ffn 的 k3 稠密 conv（可选） | 补丁算子；bias/leaky/in_scale/in_slope/residual 融合；**K≥3**（subpixel 固定 M=3 满足） |
| `conv_1d` + `im2col_fast_1d` | 无 direct 时的回退、dense k7/k11 | 原生+补丁；Metal 回退路径 |
| depthwise conv1d k=31（1024ch）/ k=7（512ch） | LYNXNet2 6 层、ConvNeXt 6 层 | `SUPERTONIC_DEPTHWISE_1D` 只支持 K∈{3,5}（causal {3,5,7}）→ 不够；方案 A：`CONV_2D_DW`（H=1，Vulkan 有 upstream shader）；方案 B：在增量补丁里把 supertonic dw 泛化到任意 K（channel-major `[C,T]` + 因果/对称 pad）。M1 基准后定 |
| `conv_transpose_1d` | 声码器上采样 | **不用**：固定 M=3 的 subpixel 分解（gsv 导出器公式），逐位等价且满足 K≥3 |
| `soft_max` | fs2/duration attention | 原生 |
| `rope_ext` | fs2 encoder（θ=1000，interleaved=false） | llama.cpp `ggml_rope_ext` 支持；参数需逐项核对（n_dims/theta/mode/位置） |
| `rel_pos_bias` | duration 滑窗注意力 | 补丁算子；或“主机生成 [T,T] bias 矩阵 + 全 attention + mask”（T_ph 小，更简单） |
| `gelu`/`silu`/`leaky_relu`/`tanh`/`sin`/`cos` | 激活 | 原生；`ADD_ACT` 可把 residual+gelu 融合 |
| `softsign` | SoftSignGLU | 无原生：`x/(1+|x|)` 3 节点；或增量补丁加融合 op（收益：acoustic 每步省 ~60 节点） |
| `get_rows` | embedding、stretch 表、mel2ph | 原生 |
| `ggml_gru` | acoustic stretch_embed_rnn（1 层 384，h0=0，batch_first） | **直接用补丁的 GRU op**（PyTorch 语义：gate r,z,n；reset 作用在 hh 新门上；`gi_all = Wih·x+bih` 可先在图中一次 matmul 得到）。Vulkan 现限 H≤128 → 需扩到 384（shared mem 4×384 float ≈6 KB，可扩）或退回 CPU/宿主 |
| 滑窗注意力 | duration predictor | 全 attention + 主机 bias/mask（T_ph ≤ 数千，代价可忽略） |
| `pad/split/concat/slice/repeat/cont/permute/reshape` | 形状/布局 | 原生；**布局设计要避免不必要 cont**（vocoder 里 cont 是隐形税） |

### 8.3 已知缺口与精度陷阱（G1–G11，详见 `_research/ggml_ops_matrix.md`）

| # | 缺口/陷阱 | 结论/对策 |
|---|---|---|
| G1 | depthwise k=31/1024ch | `supertonic_depthwise_1d` 只支持 K∈{3,5,7} 且 CPU-only → GPU 用 `CONV_2D_DW`（H=1，kernel `[31,1,1,1024]`；Vulkan shader 为标量 gather，**必须实测** k31 性能）；不达标再给 `conv2d_dw.comp` 加 tiling 或新增 1D dw kernel |
| G2 | ConvTranspose1d 精确语义 | 本栈 Vulkan 要求 `p0==0 && d0==1`；沿用 gsv 的 subpixel（M=3）即可；若必须原生 convT 可用 `mul_mat + ggml_col2im_1d` |
| G3 | GRU H=384 | Vulkan 硬门 `H≤128`；方案 A：宿主/CPU 兜底 + 预投影 `gi_all`（先做）；方案 B：扩 `gru.comp` 到 H≤384；方案 C：fused kernel 把 `Wih·x` 也融进去 |
| G4 | duration 滑窗相对偏置 | 不新增 op：音素级 T 小，做全 T×T attention + host 侧生成 `[T,T,H]` 常量 bias mask，走 `soft_max_ext` |
| G5 | SoftSignGLU | 无 native softsign → `out·gate/(1+|gate|)` 组合（3–4 节点）；参考模型 `glu_type=softsign_glu`，**不是 atanglu** |
| G6 | 正弦激励/相位 cumsum | host 生成后上传（避开 Vulkan cumsum 门限与 GPU sin 精度差异） |
| G7 | word-level log-softmax | word 数很小 → host 侧算（取回 logits 按词做 logsumexp），最精确 |
| G8 | timestep embedding 公式 | 原生 `ggml_timestep_embedding` 是 cos 前半/sin 后半 + `max_period` 分母；DiffSinger 是 sin 前半/cos 后半 + `half-1` 分母 → **host 预计算 `[steps,dim]` 表**，不要用原生 op 直接对拍 |
| G9 | `ggml_conv_1d` 默认 im2col dst=F16 | **静默降精度**；f32 红线路径改用 `im2col_fast_1d(..., F32, 1)` 或 `CONV_2D`/`conv_direct_1d` |
| G10 | Metal 覆盖 | 补丁自定义 op 在 Metal 上**无实现**（只有 IM2COL_FAST_1D alias），会回退 CPU；图构建期必须做能力查询 + 替代图，否则单后端 graph_compute 会失败 |
| G11 | 原生 op 限制 | PAD 仅右 pad；SCALE/ARANGE F32-only；get_rows 索引仅 I32；Metal 的 ADD/MUL 要求同类型；Vulkan NORM 仅 F32 |

### 8.4 后端注意事项

- **Vulkan**：默认 P1（非声码器 f16 权重 + f32 计算），声码器全 f32；P0 对拍时全 f32。用探针图确认没有隐式 f16 降级；coopmat2 仅实验（默认不启用）；`conv_direct_1d` 的 K≥3/halo≤72 前提要守住；pipeline cache 默认开启；shader 由 llama.cpp 的 glslc 流程编译（VS2022 可用）。
- **CPU**：`/arch:AVX2`（MSVC）、16 线程默认（gsv 实测 16 线程优于 32，barrier spin + SMT 超订）；常驻 threadpool；fused direct conv。
- **macOS**：本期不做 Metal 后端，用 **Vulkan(MoltenVK)**；gsv 补丁只更新了 Metal 的 dispatch/supports_op 枚举，自定义 op 在 Metal 上无实现——MoltenVK 走 Vulkan 路径不受影响。若未来做 Metal，图构建层需能力查询与回退（im2col+mul_mat、普通 LN、CPU GRU）。
- **CUDA**（可选）：补丁已更新 CUDA dispatch，但不在本期验收范围。

---

## 9. 参考项目与可复用资产

> 详见 `_research/prior_art.md`、`_research/vocoder_lessons.md`、`_research/openutau_integration.md`。结论（按用户指示，声码器以 gsv.cpp 为准；GAME_GGML 旧研究只保留教训）：

| 来源 | 可复用内容 | 用途 |
|---|---|---|
| **`KakaruHayate/gsv.cpp`**（本地 `J:\GPT-SoVITS\gsv.cpp`） | **llama.cpp ggml 栈 + 单枚 334 KB 总补丁**（learned/qvac/GRU/融合 ops、Vulkan conv_direct_1d + pipeline cache、grouped convT）；**声码器实现**（subpixel M=3、`conv_direct_1d_fused`、epilogue 融合、gallocr + 单后端）；GGUF 导出/加载范式；`docs/build.zh.md` 构建配方 | **声码器与 ggml 栈的第一蓝本** |
| `KakaruHayate/ggml-audio-patch` | 旧 5 补丁（内容已被 gsv 总补丁覆盖） | 历史/对照 |
| `KakaruHayate/pc-nsf-hifigan.cpp`（GAME_GGML 前作，**已过时**） | 仅保留：K≥3 shader 前提、f32 精度纪律、fused conv CPU 收益、工程纪律 | 历史教训 |
| `KakaruHayate/game.cpp`（GAME_GGML，**已过时**） | 仅参考：PIMPL C++ API、GGUF I/O、CLI+测试组织、补丁幂等 | 工程组织参考 |
| `KakaruHayate/libmininsf` | mini-NSF 的 C 实现（MPL-2.0：可独立链接+保留许可，或按算法重写；前作实测源端误差在合同内） | 宿主侧 fastsinegen |
| `0xShug0/audio.cpp`、`nyosegawa/speech.cpp`、`Zabis13/ggmlR`、`mmwillet/TTS.cpp` | im2col/convT/rel_pos/scatter/GRU 等算子来源（已吸收进 gsv 补丁） | 补丁谱系 |
| `vipshop/cache-dit` | 扩散步间缓存思路（gsv.cpp 在 DiT 上已有 DBCache 实践：26.6% 命中、总时降 12%） | M6 实验，不作为首版承诺 |
| **OpenUtau**（本地 `J:\github\OpenUtau-*`、上游 master） | DiffSinger renderer 契约、曲线语义、ONNX 调用路径、缓存失效、部署目录（`F:\OpenUTAU\Singers\YousaV1.65c`） | 集成设计（见 `_research/openutau_integration.md`） |

> 许可证：用户已明确“参考基本都是本人项目”，因此不作为方案约束；只需保留第三方（llama.cpp、pocketfft 等）的 NOTICE/来源。DiffSinger 权重许可由发布者自行决定。
>
> 对任务书前提的更正（并行调研实测）：
> 1. **`ggml-audio-patch` 不含 ConvNeXt 算子**；ConvNeXt 用 conv+Linear+LN 自行组块（结构见 §3.2）。
> 2. **`libmininsf` 是 MPL-2.0**；mini-NSF 的谐波激励按上游 `models.py::fastsinegen` 自己写（约 40 行，逐位可对）。
> 3. 本机 `J:\GGML-GAME\.repo_review\` 多数是空壳；可读源码在 `_pcnsf_fix\repo\`、`_audit\audio-patch\`、`_audit\ggml-upstream\`。**gsv.cpp 本地仓库是完整的**（含 llama.cpp 子目录与补丁）。
> 4. 本机 OpenUtau 快照（`OpenUtau-allinone4-pre`）的 4 个变体 DiffSinger 实现一致，但**不支持 `dur_type: rel`**（上游 master 已修）；集成时要先升级或写 adapter。

---

## 10. 风险清单与对策

| # | 风险 | 影响 | 概率 | 对策 |
|---|---|---|---|---|
| R1 | Vulkan f32 GEMM 效率不足（目标 2–3 TFLOPS） | 端到端 > 2 s | 中 | 尽早做 M1 的 microbench（M=T×K×N 真实形状）；对比 DML；必要时 f16 权重-only（精度 A/B） |
| R2 | CPU 声码器性能 | CPU 端到端 > 15 s | 中 | gsv 栈的 fused direct conv + subpixel（CPU 亦可用）+ 16 线程；实测校准 |
| R3 | Metal 无本地环境；自定义 op（conv_direct/GRU/layernorm_affine/add_act）在 Metal 上不支持 | macOS 交付延期/性能差 | 高 | 图构建层做 backend capability 查询 + 回退（im2col+mul_mat、普通 LN、宿主 GRU）；Metal 只作兼容验收，性能线后置 |
| R4 | 精度不达标（Vulkan 隐式 f16、LayerNorm eps、RoPE 参数、softsign 语义） | 音质劣化/对拍失败 | 中 | 逐算子单测 + 后端开关固化 + 三档精度对比；mel/pitch 与 wav 分开验收 |
| R5 | 权重转换错误（weight_norm、维度反序、subpixel 翻核、key 映射） | 输出噪声 | 高（历史高发） | 转换器单元测试 + 逐张量 shape/统计校验 + 阶段对拍 |
| R6 | 上游继续演进（PR333/352 之后还有改动） | 模型不兼容 | 中 | 版本元数据 + 配置驱动能力 + 支持多模型目录 |
| R7 | reflow 噪声不可复现导致对拍困难 | 验证效率低 | 高 | 参考路径注入固定噪声；对拍用 mel/pitch 统计 + 听感 |
| R8 | 图/显存峰值超限（RTX 2070 8 GB） | OOM | 低 | gallocr 复用 + 分阶段释放 + peak 测量 |
| R9 | 构建链（llama.cpp pin/patch 幂等、VS 版本、Vulkan SDK） | 环境不可复现 | 中 | 固定 `LLAMA_CPP_COMMIT`（gsv 的 f0c41e0）+ vendored patch + 幂等脚本 + 文档 |
| R10 | 与 OpenUtau 的接口/缓存语义不一致（尤其 `dur_type: rel` 与 `word_div/word_dur`） | 集成返工 | 高 | 先定 C ABI（阶段可单跑）+ CLI 对齐 dsconfig；adapter 补齐 `word_div/word_dur`；缓存键显式含 backend/模型版本 |
| R11 | 参考模型 10 步展开图的建图/编译开销 | 短句延迟 | 中 | 尺寸桶缓存图；短句减少 steps；Vulkan pipeline cache |
| R10 | 与 OpenUtau 的接口/缓存语义不一致 | 集成返工 | 中 | 先定 C ABI（阶段可单跑）+ CLI 对齐 dsconfig；OpenUtau 侧 adapter 后置 |

### 10.1 从前作继承的工程纪律（比具体优化更值钱）

1. **每个性能数字必须绑定**：commit SHA + ggml pin + 补丁 hash + CMakeCache 关键行 + 完整 env 快照 + exe mtime；否则当“没测过”。
2. **bench 前清 env**（`PCNSF_*`/`GGML_*`/`HF_*` 全删）；GPU bench 永不并行；每档 n≥3 取中位。
3. **“两台 exe 并存”教训**：MSBuild 增量曾出现“先链接后编译”，导致同一目录里新旧 kernel 混跑、数字凭空变化；构建后必须核对 binary mtime 与补丁文件 mtime/内容指纹。
4. **文档与张量冲突时以张量为准**（前作 `source_conv` 真实是 128 通道而注释写 256）。
5. **算子移植按固定清单过文件**（ggml.h → ggml.c 两张表+static_assert → CPU ops → backend supports_op/dispatch → shader）；新算子必须有手写参考值的单测，而不是“两个实现互相对照”。
6. **Vulkan 上的 K/形状假设要显式 gate**（K=2 打破 shader 的 K≥3 前提 = 确定性算错）。
7. **孤立 shape 的最优参数不能外推到生产大图**（前作变体横评教训）。
8. **f32 精度合同 = 逐位可复现 + 不劣于目标 EP 的误差指纹**；“corr 够高”不等于“路径正确”。

---

## 11. 待确认问题（已按用户答复收敛）

> 已答复：首版**不做 inpaint**（retake 保留）；**仅声码器 f32**，其余默认 f16 权重 + f32 计算，其它精度只做实验；**cache-dit 默认关、参数需重扫**；**subpixel M=3**；macOS 用 **MoltenVK**；OpenUtau 先 CLI/服务后原生；模型通用性=模块化 GGUF；不要求 CUDA；G2P 由宿主提供；“模块分解”指**工序上分步实现**（不是分布式部署）。

仍待确认（不阻塞开工）：

1. **默认发布形态**：f16 权重包是转换器直接产出（`--dtype f16w`）还是运行时从 f32 权重转换？建议前者（可离线校验）。
2. **OpenUtau `dur_type: rel`**：升级上游 master，还是我们写 adapter 补 `word_div/word_dur`？
3. **cache-dit 参数扫描范围**：`Fn`/`threshold`/`warmup` 的候选集与听感评测由谁定（M4 前需要一次小规模试听）。

---

## 附录 A：调研方法与产物

- ONNX 图逐节点核对：`_research/inspect_onnx.py`、`inspect_acoustic_graph.py`、`inspect_loop.py`、`inspect_io.py`
- checkpoint 结构/参数统计：`_research/inspect_ckpt.py`、`ckpt_shapes.json`、`inventory.py`
- 解析算力模型：`_research/flops_model.py`
- ONNX Runtime 基线（本机 CPU/DML）：`_research/bench_ort3.py`、`ort_baseline.json`
- 前作教训汇编：`_research/vocoder_lessons.md`
- 并行调研：`_research/ggml_ops_matrix.md`、`prior_art.md`、`openutau_integration.md`、`upstream_verify.md`

## 附录 B：本报告中的“实测”与“推断”

- **实测**：ONNX 图节点/形状/参数量、本机 ORT CPU/DML 延迟、前作声码器 Vulkan/CPU/DML 数字（引用自 `ROOTCAUSE_NOTES.md`）。
- **推断**：GMAC 表（按结构与形状解析计算，忽略 elementwise/attention 的 O(T²) 小项与内存开销）、端到端目标（按 DML 实测 × 1.5 与算力推算）、显存峰值（未实测）。
