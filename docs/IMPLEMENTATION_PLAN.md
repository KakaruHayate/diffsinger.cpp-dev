# DiffSinger ggml 推理引擎：实现方案

> 配套调研报告：`docs/RESEARCH_REPORT.md`
> 目标：在 **Vulkan / CPU** 两个 ggml 后端上实现 DiffSinger 三模型 + NSF-HiFiGAN 的完整推理（macOS 用 Vulkan/MoltenVK 兼容），精度与官方 ONNX 部署一致（**仅声码器 f32 红线**），性能对齐 ONNX Runtime（Vulkan ≈ DML×1.5 内，CPU ≈ CPU EP），并提供可被 OpenUtau 集成的 C ABI / CLI。配置类 HF `config.json`，权重模块化 GGUF；acoustic 支持 cache-dit 与引擎级噪声 seed。
> 本文是“怎么建”的工程方案；调研事实与数字见配套报告。

---

## 1. 目标、范围与验收

### 1.1 功能范围（首版，M0–M4）

1. 加载参考权重的**转换后模型目录**（模块化 GGUF + `model_config.json` + 兼容用 `dsconfig.yaml`），支持多说话人（`.emb` mix）与多语言（`languages`）。
2. 四阶段推理，且每阶段可单独调用（供 OpenUtau 做增量缓存）：

   | 阶段 | 输入 | 输出 |
   |---|---|---|
   | `duration` | tokens, languages, word_div, word_dur, ph_midi, spk_embed | ph_dur（相对，连续） |
   | `variance` | linguistic encoder_out, ph_dur, note_midi/note_rest/note_dur, pitch/expr/retake, spk_embed | pitch 曲线 + breathiness/voicing/tension |
   | `acoustic` | tokens, languages, durations(mel2ph), f0, 方差曲线, gender, velocity, spk_embed, depth, **steps（默认 20）**, seed, cache-dit 参数 | mel [T,128] |
   | `vocoder` | mel, f0 | wav f32 44.1 kHz |

3. 宿主侧数值处理与官方部署逐位一致：LengthRegulator/mel2ph、dur 整数化（rel 模型下**不再需要 RhythmRegulator 的按词重归一化**，只需 f32 cumsum + round-half-even + diff，见 §3.1）、pitch→f0、mel 反归一化、mini-NSF 谐波激励、方差 clamp。
4. 后端：CPU、Vulkan 首版必须绿；macOS 用 **Vulkan(MoltenVK)** 做兼容验证（本期不做 Metal 后端）。
5. **噪声由引擎管理**（seed / 注入接口 / 可复现）；acoustic 可选用 **cache-dit** 跨步缓存（默认关）。
6. 对外交付：`libdiffsinger`（C ABI + C++ 封装）+ `diffsinger-cli`（含 `serve`）+ 模型转换工具 + 基准/对拍工具 + 文档。

### 1.2 非目标（首版不做）

- 训练、G2P/分词、RMVPE/PE 提取、数据预处理；
- DDPM / 非 reflow / 非 shallow diffusion / `fs2` 型 duration predictor 等训练期分支；
- **inpaint/retake 的交互**（用户明确首版不做；接口不暴露相关字段，模型层能力保留待后续）；
- 除 44.1 kHz/hop512/128-bin NSF-HiFiGAN 以外的声码器（配置字段预留）；
- Metal 后端（macOS 走 MoltenVK）。

### 1.3 验收指标

| 类别 | 指标 | 阈值 |
|---|---|---|
| 精度 | 阶段张量 vs PyTorch 参考（固定噪声，CPU f32=P0） | max abs ≤ 1e-5，corr ≥ 0.9999999 |
| 精度 | 同（Vulkan f32=P0） | corr ≥ 0.999999，SNR ≥ 90 dB |
| 精度 | **默认发布档 P1（非声码器 f16 权重/f32 计算）** | mel/pitch corr ≥ 0.99999；听感 A/B 无差异 |
| 精度 | 声码器 wav（f32 红线） | CPU corr ≥ 0.9999999；Vulkan corr ≥ 0.99999、SNR ≥ 80 dB |
| 精度 | 整链 mel（同噪声） | corr ≥ 0.99999；听感 A/B 不劣于 ONNX |
| 精度 | 实验档 P2–P4 | 只做实验记录，不进入默认 |
| 性能 | Vulkan 20 s 音频端到端（acoustic 20 步，暖机，**cache-dit 默认关**） | ≤ 2.0 s（冲刺 1.5 s）；cache-dit 可选开启后 ≤ 1.2 s |
| 性能 | CPU 20 s 音频端到端（16 线程） | ≤ 18 s（冲刺 15 s） |
| 性能 | 冷启动首跑（Vulkan） | ≤ 2.5 s（启用 pipeline cache） |
| 稳定性 | 连续 100 次合成 | 无崩溃/无泄漏（RSS 平稳），固定 seed 输出可复现 |
| 兼容 | macOS Vulkan(MoltenVK) | 编译+运行通过冒烟；精度同 Vulkan 门槛 |

---

## 2. 总体架构

### 2.1 工程结构

```
diffsinger.cpp/
├─ CMakeLists.txt                  # 顶层；llama.cpp 作为 subproject / 预编译库 + 补丁
├─ cmake/
│  ├─ Dependencies.cmake           # llama.cpp 定位/拉取 + 补丁注入（参考 gsv.cpp CMake）
│  ├─ ApplyGgmlPatches.cmake       # gsv 总补丁 + 增量补丁的幂等状态机（stamp+marker）
│  ├─ patches/                     # gsv 总补丁（vendored）+ 我们的增量补丁（dwconv/GRU H/softsign）
├─ include/diffsinger/
│  ├─ diffsinger.h                 # C ABI（稳定）
│  ├─ engine.hpp                   # C++ 便捷封装（PIMPL）
│  └─ version.h
├─ src/
│  ├─ common/                      # 日志、错误、文件、哈希、RNG(PCG32/xoshiro)、WAV I/O、计时
│  ├─ backend/                     # backend 选择/初始化、threadpool、buffer 管理、pipeline cache、能力查询
│  ├─ gguf/                        # GGUF 读取 + 张量映射（mmap/读入 + backend buffer）
│  ├─ config/                      # model_config.json 解析（arch/flags/ranges/rope 等）
│  ├─ graph/                       # 建图工具：LN/GLU/attention/rope/conv/dwconv/direct conv/fusion ops
│  ├─ ops_host/                    # 宿主侧数值：dur 整数化、length_regulator、f0、sinegen、postproc、RNG
│  ├─ models/
│  │  ├─ linguistic.cpp            # linguistic encoder（word/phoneme 两种模式，可被多个头共享）
│  │  ├─ duration.cpp              # attn duration predictor（滑窗注意力+相对偏置+词内 softmax）
│  │  ├─ variance.cpp              # pitch reflow + multivariance reflow（10 步展开）
│  │  ├─ acoustic.cpp              # fs2 条件图 + convnext aux + 20 步 reflow + conditioner cache + cache-dit
│  │  └─ vocoder.cpp               # mini-NSF（subpixel M=3 + fused direct conv + source 注入）
│  ├─ engine/                      # 会话、缓存、管线编排、stage 调度、模块映射（1-to-many）
│  └─ api/                         # c_api.cpp、cli/main.cpp、serve
├─ tools/
│  ├─ convert_ckpt_to_gguf.py      # PyTorch ckpt → 模块化 GGUF + model_config.json
│  ├─ dump_reference.py            # PyTorch/ONNX 参考张量 dump（对拍用，支持噪声注入）
│  ├─ parity_check.py              # 数值对比（corr/maxabs/SNR/分段统计）
│  ├─ bench_stages.py              # ORT CPU/DML 基线
│  └─ package_model.py             # 模型目录打包（modules + config + dsconfig + emb + dicts）
├─ tests/                          # 单算子/阶段/端到端/精度矩阵/确定性
├─ models/                         # 转换产物（LFS/发布包）
└─ docs/                           # 本文档 + 调研报告 + GGUF 规格 + 精度/性能报告
```

> 工程骨架以 **gsv.cpp** 为主参考：`CMakeLists`（llama.cpp 作为 subproject/预编译库、按设备选择、CLI+server）、`src/gsv_*`（PIMPL 模块划分）、`tools/export_gguf`（GGUF 导出）、`tools/gsv_server`（常驻进程/请求调度）、`docs/build.zh.md`（构建配方）。`game.cpp` 只借鉴 PIMPL C++ API / GGUF I/O / 测试组织（其 ggml 栈已过时）。
> 声码器/补丁的权威源码：`J:\GPT-SoVITS\gsv.cpp`（完整仓库，含 `llama.cpp/`、`patches/`、`src/gsv_vocoder_ggml.cpp`、`tools/export_gguf/export_vocoder_gguf.py`）；旧 GAME_GGML 资产（`_pcnsf_fix\repo\`、`_audit\audio-patch\`、`_audit\ggml-upstream\`）只作历史对照。
> 许可证：参考项目基本为本人项目，不作为方案约束；保留第三方（llama.cpp、pocketfft 等）NOTICE/来源即可。

### 2.2 运行时层次

```
C API / CLI / serve
   │
Engine (PIMPL)  ── ModelPackage（manifest + model_config.json + 模块 GGUF + emb/dicts）
   │                 ModuleRegistry：linguistic / dur / pitch / variance / acoustic / vocoder
   │                 StageExecutor × 4（duration / variance / acoustic / vocoder）
   │                    ├─ GraphBuilder（按 (T, T_tok, steps[…]) 建图；N 步展开；cache-dit 图变体）
   │                    ├─ WeightStore（后端常驻 buffer，只读）
   │                    └─ ComputeAllocator（ggml_gallocr 复用激活；缓存 tensor 常驻）
   ├─ HostOps（dur 整数化、length_regulator、pitch→f0、sinegen、postproc、RNG/seed、cache-dit 判定）
   ├─ Cache（condition/conditioner/aux_mel/阶段输出，按输入 hash + backend/模型版本/dtype）
   └─ BackendManager（CPU/Vulkan + 后端能力查询；macOS≈MoltenVK；threadpool；pipeline cache）
```

### 2.3 关键设计决策（汇总）

| 决策 | 选择 | 理由 |
|---|---|---|
| ggml 基线 | **llama.cpp @ `f0c41e0` + `gsv.cpp` 的 `0001-ggml-audio-patch-port-on-llamacpp.patch`（334 KB 总补丁）**；再追加我们的小增量补丁 | 跟随用户指定的 gsv.cpp 参考栈：learned+qvac ops（含 **GRU**）、`CONV_DIRECT_1D(_fused)`、`LAYERNORM_AFFINE`、`ADD_ACT`、Vulkan direct conv + pipeline cache 全部在内；旧 ggml v0.19.0 五补丁栈已过时 |
| 构建 | llama.cpp 作为 subproject/预编译库（gsv 方式：`-DGSV_LLAMA_DIR`/`GSV_GGML_LIB_DIR`）；VS2022 x64 + Vulkan SDK；`GGML_VULKAN=ON -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON` | gsv.cpp 实测配方；**不要 `GGML_NATIVE=ON`**（gcc 代码生成退化）；Windows 产物 `ggml*.dll` 随包分发 |
| 图策略 | **按句重建 + 尺寸桶缓存；reflow 展开为单图（acoustic 20 步、variance 10 步）；cache-dit 生成“跳步图”变体** | 消除 ONNX Loop 的逐步同步；cache-dit 的复用模式在建图期确定（避免动态控制流） |
| 布局 | acoustic/variance/duration：**channel-major `[C,T]`**；vocoder：**time-major `[T,C]` + direct conv（gsv 方式）** | 前者天然服务 matmul/LN，省掉 ONNX 的 46 个 transpose；后者复用 gsv 已验证的 subpixel+融合 direct conv（3.4 s→68 ms） |
| 深度卷积 | LYNXNet2 k=31 / ConvNeXt k=7 | `SUPERTONIC_DEPTHWISE_1D` 只支持 K∈{3,5,7} 且 CPU-only → GPU 用 `CONV_2D_DW`（H=1）；M1 实测，差则增量补丁加 1D dw kernel |
| 稠密 conv（声码器） | **`ggml_conv_direct_1d_fused` + subpixel M=3（用户已定）**；bias/leaky/in_scale/in_slope/residual 融合；conv_post 用 slope<0 选 tanh | gsv.cpp 现态：3.4 s 音频 68 ms（vs ONNX 114 ms）；M=3 满足 K≥3。**代价：上采样权重 +5.3 MB（+9.4% 声码器参数）**，已接受；不再考虑 M=2 方案 |
| 图执行 | **`ggml_gallocr` + 单后端 `ggml_backend_graph_compute`**（sched 仅用于 profile） | gsv.cpp 生产路径即如此；多后端 sched 在旧 fork 有分配异常 |
| GRU（1 层 384） | **目标 Vulkan 实现**：先做 CPU 兜底（预投影 `gi_all` 后只跑循环）保证正确性；然后 **方案 B：扩 `gru.comp` 到 H≤384**（shared ~6 KB），**方案 C：fused kernel 把 `Wih·x` 也融进去**（参考 ggmlR 的 `reset_after=TRUE` 逐式语义） | 用户要求争取 Vulkan；stretch GRU 在 acoustic 条件路径，20 s 音频 ~2000 帧，CPU 兜底可能 0.1–1 s，会拖累端到端 |
| 谐波激励 | 宿主 CPU `fastsinegen`（按上游 models.py 自写） | 确定性、与 PyTorch 逐位一致；避免图内 cumsum 语义差异 |
| SoftSignGLU | **融合 op**（增量补丁加 `GGML_OP_SOFTSIGN_GLU`：split+abs+add+div+mul → 1 节点） | acoustic 每步 12 个 GLU、20 步 = 240 次 ×5 节点 ≈ 1.2k 节点；融合后大幅减少 dispatch |
| 后端能力回退 | 图构建前查询 `ggml_backend_supports_op`/后端类型；自定义 op 不支持时走替代表达（im2col+mul_mat、普通 LN、CPU GRU 子图） | Metal/部分 CPU 对 GRU/conv_direct/layernorm_affine 支持不全；保证可跑 |
| 精度 | **仅声码器 f32 红线**；**非声码器默认 f16 权重 + f32 计算（P1）**，P0 f32 只用于对拍；f16 激活/q8/q4/coopmat2 只做实验 | 训练 16-mixed + Triton fp16 tensor-core kernel；用户已拍板默认 f16 |
| 噪声 | 引擎自管 RNG（PCG32/xoshiro）+ `seed` API + 可注入噪声测试接口 | ONNX 的 RandomNormalLike 不可 seed（历史缺口）；GGML 下可复现 |
| cache-dit | **默认关闭**；参数（Fn/threshold/warmup）需针对 LynxNet2 重新扫描 | LynxNet2 不是 DiT（每个 block 可类比 DiT block），不能照搬 gsv 参数 |
| 配置 | 新增 **`model_config.json`（类 HF config）**：arch 维度、rope_theta/interleaved、use_mix_ln/mix_ln_layer、use_stretch_embed、**各 variance 的 value range/clamp 原值**（不引入 `voicing_domain` 字段）、mel 参数、默认步数、cache-dit 参数等；`dsconfig.yaml` 仅作 OpenUtau 兼容外皮 | 用户要求；比塞进 GGUF KV 更易读易改，且支持同一权重多套配置实验 |
| 模块化 | **linguistic / dur / pitch / variance / acoustic / vocoder 各自独立 GGUF**，manifest 描述“linguistic → 一个或多个头”的 1-to-many 组合；**实现按大模块分步（工序）推进**（见 §2.4） | 用户要求；未来可能出现一个 linguistic 共享给多头的模型 |
| 后端选择 | 全局默认 + 每阶段覆盖（如 duration 走 CPU、其余 Vulkan）；macOS 用 Vulkan(MoltenVK) | 小模型在 GPU 上 dispatch 开销大；本期不做 Metal |
| 缓存 | condition / conditioner cache / aux_mel / 阶段输出；cache-dit 缓存（默认关）；输入 hash 失效；键含 backend/模型版本/dtype | OpenUtau 编辑单条曲线时只重跑受影响阶段；避免 ONNX 与 GGML 缓存互相命中 |

### 2.4 模块分步实现（工序拆分）

> 用户澄清：“模块分解分布实现”指**工序上按大模块分步实现**，不是多进程/分布式部署。据此给出实现顺序与每步验收；每步都能独立对拍、独立 demo。

| 步骤 | 大模块 | 依赖 | 单独验收 |
|---|---|---|---|
| S0 | 基础设施：GGUF loader + `model_config.json` + 模块 manifest + 后端选择/线程池 + 单算子测试框架 | — | `inspect` 可列模块/张量/配置；CPU/Vulkan 可初始化 |
| S1 | **fs2 encoder 公共件**：embedding、LayerNorm、RoPE 多头注意力、FFN conv k3、mask | S0 | 与 torch 逐层对拍（corr ≥0.9999999, CPU f32） |
| S2 | **duration 头**：word 模式输入（onset/word_dur）+ attn predictor + 词内 softmax + 整数化 | S1 | `dur.onnx` 对拍；每词帧和=预算；整数帧逐帧一致 |
| S3 | **stretch_embed + GRU**（acoustic 条件路径；含预烘表） | S1 | 与 torch 对拍（GRU 先 CPU 后 Vulkan） |
| S4 | **LYNXNet2 block**：LN + dwconv k31 + 3×Linear + SoftSignGLU（+融合 op） | S0/S1 | 单 block 对拍；N 层堆叠对拍；Vulkan 精度/性能微基准 |
| S5 | **ConvNeXt aux decoder**（dw k7 + pw + GELU + γ） | S0 | 对拍 + 与 torch aux_mel 一致 |
| S6 | **reflow 采样器**：noise/seed、t_start/depth、N 步 Euler、denorm、conditioner cache；10/20 步展开 | S4/S5 | 单阶段（variance pitch → acoustic）对拍；固定噪声注入 |
| S7 | **variance 两图**：linguistic(phoneme) + pitch reflow + multivariance reflow + postproc | S1/S4/S6 | `pitch.onnx`/`variance.onnx` 对拍（10 步） |
| S8 | **acoustic 条件图拼装**：fs2 + variance/key/speed/pitch embeddings + aux + conditioner cache | S1–S6 | `acoustic.onnx` mel 对拍（20 步） |
| S9 | **vocoder 子模块**：conv_pre/HiFi-GAN ResBlock/subpixel/conv_post/source 注入/宿主 fastsinegen | S0 | 逐子模块 + 整图对拍；f32 精度；性能 |
| S10 | **宿主工具**：mel2ph、pitch→f0、variance clamp、WAV I/O、缓存/plan | 各阶段 | 端到端与 OpenUtau adapter 联调 |

> 每个步骤产出：模块代码 + 该模块的对拍用例 + 一份小型 benchmark；先把“能对上”钉死，再做 Vulkan 调优（S4/S6/S9 是性能重点，可分步提前做 microbench）。

---

## 3. 逐阶段图设计

### 3.0 公共约定

- 张量命名：`<model>.<module>...`，与 PyTorch `state_dict` 一一对应（`model.` 前缀去掉）；GGUF 存储用 ggml `ne` 序。
- 所有 Linear 权重布局：`W[in, out]`（ggml `ne0=in, ne1=out`）；`ggml_mul_mat(W, x)`，x 为 `[in, T]`。
- LN：`ggml_norm(x, eps)`（沿 ne0）→ `mul γ` → `add β`；不同模块 **eps 不同**（encoder 1e-12 / LYNXNet2 1e-5 / ConvNeXt 1e-6 / duration 1e-5）。融合可用 `LAYERNORM_AFFINE`（Vulkan shader 已有；mix_ln 变体正好用它，`wb=[1+scale, shift]` 由 condition 线性层算）。
- GLU（SoftSignGLU/SwiGLU）：`split → out·f(gate)`；f=softsign 用 `x/(1+|x|)`；若后续加融合 op 可把每步 5 节点降为 1。
- attention：`qkv = mul_mat(W_qkv, x)`；按 head 取 view；`scores = mul_mat(K, Q)`（ne0=Dh 天然）；mask + `ggml_soft_max`（沿 ne0）；`ctx = mul_mat(V, attn)`；`out = mul_mat(W_o, ctx)`。无 transpose。
- RoPE：`ggml_rope_ext(..., theta=1000, interleaved=false, n_dims=head_dim)`，位置 = token 位置（注意参考权重 `use_pos_embed=true` 且 `use_rope=true`，二者耦合）。
- 残差/激活融合：`ADD_ACT`（add+bias 广播+activation）用于 residual+GELU 链；`ADD_LEAKY_RELU` 用于 vocoder。
- 深度卷积：channel-major `[C,T]` 下用 `CONV_2D_DW`（H=1 视图）或增量补丁的泛化 1D dw direct kernel；不要用 im2col 展开 k=31。
- 所有 host 输入（int64/曲线）以 f32/f32 索引张量上传；索引类用 `ggml_get_rows`。
- 图外常量（stretch 表、时间步 embedding、smoothing 核等）能预烘就预烘（见 §6）。
- **时间步 embedding**：DiffSinger 的 `SinusoidalPosEmb` 是 `sin` 前半 / `cos` 后半、频率分母 `half-1`；原生 `ggml_timestep_embedding` 是 `cos` 前半 / `max_period` 分母。两条路：① **host 预计算 `[steps,dim]` 表**（推荐，支持 depth 连续变化，且不依赖原生 op 语义）；② 交换第一层 Linear 的权重行（cos/sin 两半对调）+ 修正频率基——只在前者不可行时考虑。
- **精度陷阱**：`ggml_conv_1d` 默认 im2col dst=F16（静默降精度）→ f32 路径显式用 `im2col_fast_1d(...,F32,1)`/`CONV_2D`/`conv_direct_1d`；`conv_direct_1d` 要求全 F32/连续/K≥3/halo≤72；`ggml_conv_1d` 的 K=1 不要走 direct conv。
- 图构建前做**后端能力查询**：direct conv/GRU/layernorm_affine/add_act 不支持时选替代图（保证 CPU/未来 Metal 可跑）。

### 3.1 duration 阶段

**图 D1（linguistic，word 模式）**
```
tokens[T_ph] → txt_embed (get_rows) ×√384
word_div[T_w] → LengthRegulator → ph2word[T_ph]（宿主或图内）
onset = ph2word > pad_prev(ph2word) → onset_embed (get_rows, 2)
word_dur[T_w] → gather(ph2word) → word_dur_embed(·)
lang_embed(languages × cross_mask) + 上述 → extra
4 × EncSALayer(d=384, 2 head, RoPE θ=1000, FFN conv k3 1536, GELU, post-LN, mask)
→ layer_norm → encoder_out[T_ph,384]（channel-major [384,T_ph]）
x_masks = tokens==0（宿主）
```
**图 D2（dur predictor，attn）**
```
encoder_out + midi_embed(ph_midi) [+ spk_embed]
in_proj → 4 × SlidingWindowBlock(d=256, 4 head, radius=8, window=17, rel_bias)
  attn: qkv(no bias) → 全 T×T scores + 每句 bias/mask 常量（host 生成 [T,T,H]）→ softmax → ctx → out_proj
  ffn: LN → ffn1(1024) → GELU → ffn2
out_norm → out_proj → logits[T_ph]
宿主：word_log_softmax(logits; ph2word, mask) × word_budget(=word_dur gather) → ph_dur_rel
```
> 实现提示：**不需要 RhythmRegulator 的按词重归一化**（已实测，见调研报告 §1.3）：rel 输出本身满足每词和=预算；只需要 `ph_acc = round_half_even(cumsum(ph_dur_rel)); ph_dur = diff(ph_acc, prepend=0)`（f32 累加）。`word_log_softmax` 在 host 做（词数小、最精确）。滑窗用全 T×T + host 常量 bias mask，避免自定义窗口 gather。

### 3.2 variance 阶段

**图 V1（linguistic，phoneme 模式）**：`tokens/languages/ph_dur → 4L encoder → encoder_out`。

**图 V2（pitch，合并 pre+reflow+post，10 步展开）**
```
pre:  encoder_out[384,T_ph] → gather(mel2ph) → [384,T]
      [+ stretch_embed 查表 + GRU]（本权重关闭；开启时表来自 GGUF、GRU 目标走 Vulkan）
      melody_encoder(note_midi/note_rest/note_dur, 4L d=128) → gather(mel2note)
      + pitch_retake_embed(retake) + delta_pitch_embed(delta/12) + spk_embed → pitch_cond[384,T]
reflow: x0 = randn[64,T]（引擎 RNG/seed）；for step in 0..9:
          v = LYNXNet2_512(x_t, t·1000, cond_cache_512)   # 6L, dwconv k31, softsign_glu
          x += v·dt
post:  x → denorm(mean over 64 bins) + base_pitch → clamp([-12,12]) → pitch[T]
```
- `base_pitch` 由宿主用 `SinusoidalSmoothingConv1d(midi_smooth_width)` 从帧级 MIDI 阶梯曲线平滑得到（卷积核固定 sin²，可从 PyTorch 生成后存 GGUF 常量，避免图内建核）。
- `ref_delta/retake` 混合按 `PitchRectifiedFlowONNX.forward` 语义：重采样后 `where(retake, x, ref_delta)`。**retake 保留**（OpenUtau 的 pitch 编辑需要），inpaint 不做。
- 10 步展开；t 表 host 预计算 `[10,512]` 上传。

**图 V3（multi-variance，10 步展开）**：结构同 V2，`LYNXNet2_384`、输入 `72 = 3×24`、3 个特征通道；条件 `encoder_out(gather) + pitch_embed(pitch/12) + Σ variance_embed(curve×scale×retake_mask) + spk_embed`；输出反归一化+clamp（值域**从 `model_config.json` 读**：breathiness/voicing `[-96,0]`、tension `[-10,10]` 为参考权重，不引入 `voicing_domain` 字段）。

### 3.3 acoustic 阶段

**图 A1（condition 图：fs2 + aux_decoder）**
```
tokens/languages/durations/f0/方差曲线/gender/velocity/spk
→ txt_embed×√384 + dur_embed(log1p(dur)) + lang_embed
→ 4L encoder（RoPE θ=1000/interleaved=false）→ layer_norm → gather(mel2ph) → condition[384,T]
→ + stretch 表查表 + GRU([384,T]) + pitch_embed(log1p(f0/700))
→ + Σ variance_embed(·/96 或 ×0.1) + key_shift_embed(gender→[-5,5]/12) + speed_embed(velocity)
→ condition[T,384]
aux: ConvNeXt(384→512, 6 block k7 dw, 4× MLP, γ, GELU, 512→128) → aux_mel[T,128]
cond_cache: Conv1d(condition, 384→1024, k1) → [1024,T]（持久化，供 A2 每步复用）
```
- **stretch 表**转换期预烘成 GGUF 常量 `[1001,384]`，运行期 `get_rows`；GRU 用补丁的 `ggml_gru`：先做一次 `gi_all = Wih·x + bih`（图内 matmul），再 `ggml_gru(whh, gi_all, bhh, reverse=false)`；`h0=0`、`batch_first` 与 PyTorch 一致。**语义核对**：PyTorch/cuDNN 是 `reset_after=TRUE`：`r,z=σ(gi[:2H]+gh[:2H])`（一次 sigmoid 覆盖 2H）、`n=tanh(gi[2H]+r⊙gh[2H])`、`h'=n+z⊙(h−n)`；不要用 Keras/ONNX 的 `reset_after=FALSE` 变体。Vulkan H≤128 限制见 §8.1/增量补丁；不支持时该节点走 CPU 子图（数据量小）。
- `use_stretch_embed=false` 的模型跳过表与 GRU；`use_mix_ln=true` 的模型把 LN 换成 `LAYERNORM_AFFINE`（affine 由 spk/condition 线性层算）。
- 方差曲线/性别/速度若整句恒定，宿主预计算成 `[1,384]` 再 broadcast，减少逐帧线性层。

**图 A2（reflow，默认 20 步展开 + cache-dit 跳步变体）**
```
x = t_start·norm(aux_mel) + (1−t_start)·noise      # t_start = max(1−depth, 0.4)；noise 由引擎 RNG(seed) 生成
for step 0..19:
   v = input_proj(x, 128→1024) + cond_cache + time_emb(t)
       + 6 × LYNXNet2Block(1024, k31, softsign_glu)
       + norm + output_proj(1024→128)
   x += v·dt
mel = denorm(x) = x·6 − 6
```
- 每步结构相同 → 单图展开，节点数 ≈ 156×20 + 条件图 ≈ 3.3k；建图耗时几十 ms 级（尺寸桶缓存后摊销）。
- `input_proj` 权重 `[128,1024]`；`x` 为 `[128,T]`（mel bins 即通道）。
- 时间步表 host 预计算 `[steps,1024]` 上传（支持 depth 连续变化；避免原生 timestep embedding 的公式/权重交换问题）。
- `aux_mel` mask：`mel2ph>0` 之外清零（与 torch 一致）。
- **cache-dit（默认关）**：按 `Fn/threshold/warmup` 在建图期生成“哪些步复用哪些 block 缓存”的图变体；缓存 tensor 常驻后端 buffer；先只在 acoustic 启用；参数需针对 LynxNet2 重扫。
- 不做 inpaint（首版无 `ref_mel/inpaint_mask` 接口）。

### 3.4 vocoder 阶段（以 `gsv.cpp` 为蓝本）

```
mel[T,128] → conv_pre(128→512,k7)  [conv_direct_1d_fused: +bias, 融合 leaky 0.1]
source[T*64]（宿主 fastsinegen）→ source_conv(1→128,k1) → 在 i==1 级加上
for i in 0..4:
    x = upsample_subpixel(i)           # 输入网格上 3-tap conv1d (M=3, pad=1) + 相位交织
                                       #   进入 i>0 时把上一级 mean(1/3)+leaky(0.1) 折进 in_scale/in_slope
    if i==1: x = add(x, source_conv(source))
    x = mean(3 × ResBlock1(x))         # 三支并行求和（ggml_add）
x = conv_post(16→1,k7)                 # 折进 mean(1/3)+leaky(0.01)，slope<0 选择 tanh epilogue
→ wav
```
- 与 gsv.cpp 的差异只有：128 mel/44.1k/`rates=[8,8,2,2,2]`/`kernels=[16,16,4,4,4]`/`channels=[256..16]`，以及 **mini_nsf 的 source 注入**（gsv 的 V5 声码器无 NSF 源）。
- **source_conv 是 1×1 conv（K=1）**：Vulkan 的 `conv_direct_1d` 在 K=1 会崩（gsv 自身记录），必须用 `mul_mat + transpose/cont + add` 实现（gsv 同款）。
- subpixel 的 `M` **固定为 3**（对 K<3 的相位用零权重补齐），`kk=(1-m)*s + r + pad`；这样所有 conv 的 K≥3，Vulkan 不需要 im2col 回退，也规避旧 K=2 shader bug。`conv_direct_1d` 还有 `halo=(K-1)*dil<=72` 限制（k=11、dil=1 时 halo=10，安全；resblock 的 dilation 只作用在 convs1 的 k 上，注意检查最大 halo）。
- 每级 ResBlock1：3 个 block（k=3/7/11）× 3 个 dilation(1,3,5) 的 `convs1` + 3 个 k=3 的 `convs2`；`convs2` 把残差 add 折进 epilogue，`convs1` 把输入 leaky 折进 in_slope。
- 数值语义：conv 互相关；内部 leaky=0.1、`conv_post` 前 leaky=0.01；bias 恒 f32；权重 `[K,IC,OC]`（torch `[OC,IC,K]` 经 gguf 反序，不 transpose）；subpixel bias 用 `np.tile`。
- 输出长度 = `T*512`；与 torch convT 的 offset 由 subpixel crop 决定（需对拍确认，gsv 实测 offset=0）。
- 回退：若后端不支持 `CONV_DIRECT_1D`（如 Metal），图构建器改用 `conv_1d`+`im2col_fast_1d`（正确但慢）；声码器仍全 f32。

---

## 4. 权重转换与 GGUF 规格

### 4.1 转换路径（推荐：从 PyTorch ckpt 直接转，不经 ONNX）

```
conda env diffsinger
  python tools/convert_ckpt_to_gguf.py \
     --exp-dir J:\MODEL1116\...\checkpoints\1115_acoustic \
     --out models/1115/acoustic.gguf [--dtype f16w(default)|f32|f16a|q8w]
```
- 复用上游 `deployment` 模型类构造 + `load_ckpt`：正确处理 `prefix_in_ckpt='model'`、`weight_norm`、`frozen_*` buffer，得到与 exporter 相同的参数语义。
- **模块化拆分**（用户要求，1-to-many）：`linguistic / dur / pitch / variance / acoustic / vocoder` **各自独立 GGUF**；`manifest.json` 描述组合关系。例如：
  ```json
  {"pipelines": [
    {"name": "default",
     "duration": {"linguistic": "linguistic.dur.gguf", "dur": "dur.gguf"},
     "variance": {"linguistic": "linguistic.var.gguf", "pitch": "pitch.gguf", "variance": "variance.gguf"},
     "acoustic": "acoustic.gguf", "vocoder": "vocoder.gguf"}
  ]}
  ```
  同一 linguistic 可被多个头引用（未来一拖多模型）。
- **duration 只加载 linguistic + dur**：其自带的 variance/pitch 头是训练期陪练，转换时直接丢弃（省 23.7 MB，用户已确认）。
- 逐张量写入 GGUF：名字 = PyTorch key（去 `model.`）；shape 用 ggml 序（conv `[K,IC,OC]`、linear `[in,out]`）。
- **预烘常量**（转换期算好，运行时只读）：
  - `stretch_table[1001,384]`（acoustic；variance 若开启也烘）；
  - pitch 的 `SinusoidalSmoothingConv1d` 核（base_pitch 平滑）；
  - 时间步表不预烘（随 depth/steps 变化，host 运行时算 `[steps,dim]`）；
  - 可选：`spk_embed[50,384]` 全表（保留 `.emb` 兼容）。
- **`model_config.json`（新增，类 HF config；用户要求）**：所有非权重设定集中在这里，不再依赖 `dsconfig.yaml` 或 GGUF KV：
  ```json
  {
    "format": 1, "upstream_commit": "51ec5a4", "ggml_stack": "llama.cpp@f0c41e0+gsv-patch",
    "arch": {"hidden_size": 384, "enc_layers": 4, "enc_ffn_kernel": 3, "num_heads": 2,
             "rope_theta": 1000, "rope_interleaved": false, "use_pos_embed": true},
    "flags": {"use_mix_ln": false, "mix_ln_layer": [0,2], "use_stretch_embed": true,
              "use_key_shift_embed": true, "use_speed_embed": true, "use_conditioner_cache": true,
              "use_shallow_diffusion": true, "use_dual_timestep": false},
    "duration": {"type": "rel", "attn_radius": 8, "attn_blocks": 4},
    "variance_ranges": {                     // 直接存值域/裁剪，不设 voicing_domain 字段
      "breathiness": {"min": -96, "max": -20, "clamp": [-96, 0]},
      "voicing":     {"min": -96, "max": 0,   "clamp": [-96, 0]},
      "tension":     {"min": -10, "max": 10,  "clamp": [-10, 10]}
    },
    "pitch": {"repeat_bins": 64, "norm": [-8, 8], "clip": [-12, 12]},
    "acoustic": {"steps_default": 20, "t_start": 0.4, "max_depth": 0.6,
                 "spec_min": [-12], "spec_max": [0], "cache_dit": {"fn": 8, "threshold": 0.02, "warmup": 8}},
    "variance_steps_default": 10,
    "mel": {"sample_rate": 44100, "hop_size": 512, "fft_size": 2048, "win_size": 2048,
            "num_mel_bins": 128, "fmin": 40, "fmax": 16000, "base": "e", "scale": "slaney"}
  }
  ```
  `dsconfig.yaml` 只作为 OpenUtau 兼容外皮由 `model_config.json` 生成（不再作为引擎配置真源）。

### 4.2 模型目录（发布包）

```
model_dir/
├─ manifest.json           # 管线/模块组合（1-to-many）、dtype、版本
├─ model_config.json       # 所有非权重设定（上述）
├─ linguistic.dur.gguf     # duration 的 linguistic（word 模式）
├─ dur.gguf
├─ linguistic.var.gguf     # variance 的 linguistic（phoneme 模式）
├─ pitch.gguf
├─ variance.gguf
├─ acoustic.gguf
├─ vocoder.gguf
├─ dsconfig.yaml           # OpenUtau 兼容（生成物）
├─ phonemes.json / languages.json / dictionaries/*.txt
└─ speakers/*.emb          # [1,1,384] f32
```
> 模块化而非“每阶段一个 GGUF”的原因（用户要求）：① linguistic 可能被 dur/pitch/variance 共享（1-to-many）；② 各模块可独立更新/量化/分发；③ 便于“模块分解、分布实现”（不同模块可放不同进程/后端）。发行时仍可整目录打 tar/zip。

### 4.3 dtype 档位

| 档位 | 非声码器权重 | 声码器权重 | 计算 | 用途 |
|---|---|---|---|---|
| `f16w`（**默认发布**） | f16 | f32 | f32 | 用户拍板默认 |
| `f32`（对拍/调试） | f32 | f32 | f32 | P0 参考、精度验收 |
| `f16a`（实验） | f16 | f32 | f16 激活（coopmat2/HMMA） | 仅实验 |
| `q8w`（实验） | q8_0（仅 matmul 权重） | f32 | f32 | 仅实验 |
| `q4w`（实验，谨慎） | q4_K（ne0%256 条件） | f32 | f32 | 仅实验；384 维不可用 |

规则：**声码器永远 f32**；非声码器的 norm/embedding/bias/γ/1D conv 权重保持 f32；f16/q 只作用于 2D Linear（matmul）权重。所有档位必须过 A/B（指标+听感）后才作为默认。
> 声码器 GGUF 走 gsv.cpp 的导出范式：张量前缀 `voc.`、`conv1d=[K,IC,OC]`、subpixel 权重 `[M=3, Cin, Cout*s]`、bias `np.tile`、KV `voc.*`（详见 `docs/GGUF_FORMAT.md` §4.4）。

### 4.4 转换验证

1. 张量级：逐 key 比对 PyTorch state_dict（shape/数值，max abs = 0）；
2. 模型级：用转换后的权重在 PyTorch 里“重新加载”跑一遍参考输出（确保映射无遗漏）；
3. ONNX 对齐：把 ONNX 初始值按名字映射到我们的权重（shape 转换后）抽样比对；
4. 运行时：`diffsinger-cli inspect model.gguf` 打印张量表 + 元数据，加载日志打印“N tensors / X MB”。

---

## 5. 精度策略（用户已定：仅声码器红线，非声码器默认 f16）

1. **P0 = f32 全量**：仅用于逐阶段对拍/调试（参考实现用 PyTorch f32 + 固定噪声）。
2. **声码器红线**：图/权重/激活全 f32；禁止 f16 张量核、量化、剪枝。
3. **默认发布档 P1 = 非声码器 f16 权重 + f32 计算**（Turing 上走 f32 累加 kernel；训练 16-mixed，分布内）。
4. **其它精度只做实验**：
   - P2 f16 权重 + f16 激活（coopmat2/HMMA）；
   - P3 q8_0 仅 matmul 权重（CPU 带宽收益；Vulkan 会触发激活 Q8_1 现场量化，误差更大）；
   - P4 q4_K（仅 ne0%256=0 的矩阵；384 维不可用）。
   - 依据：训练是 16-mixed（AMP），LYNXNet2 训练期用 Triton **fp16 tensor-core** fused Linear+SoftSignGLU（f32 累加；eager 与 fused 只差 fp16 舍入 ~1e-3）。
5. **后端级降级探针**：初始化后跑一张 f32 matmul/conv/LN 探针图，验证没有被隐式降精度；若走 coopmat2 等路径，记录到 profile 并纳入实验记录（默认不启用）。
6. LayerNorm eps、RoPE 参数、softsign 公式、split 顺序、mask 值（−1e4 vs −inf）、泄漏值（0.1/0.01）、`conv_post` 的 0.01 逐模块核对。
7. 噪声：引擎 RNG（PCG32/xoshiro），API 暴露 `seed`；测试提供 `inject_noise` 与参考共用噪声；固定 seed 同 backend 输出可复现。
8. 精度报告：P0 对拍 + P1 默认档的 corr/maxabs/SNR + 分段 + 听感 A/B；P2–P4 只做实验记录。

---

## 6. 加速与缓存设计

### 6.1 阶段内（无损）

| 优化 | 位置 | 预期 |
|---|---|---|
| conditioner 投影只算一次、每步复用 | acoustic A2 | 省 20×0.39M MAC/帧 |
| reflow 展开单图（acoustic 20 / variance 10） | acoustic/variance | 消除 Loop host 同步；variance 326→~150–250 ms |
| **cache-dit 跨步缓存（默认关）** | acoustic | 20 步 → 约 11 步开销（用户实测）；参数需针对 LynxNet2 重扫 |
| 时间步表 host 预计算 `[steps,C]` | acoustic/variance/pitch | 省 sin/cos+2 GEMM；支持 depth 连续变化 |
| stretch 表预烘进 GGUF | acoustic | 省 1.18 GMAC/句 + 3 节点 |
| GRU 用 `ggml_gru`（目标 Vulkan） | acoustic 条件图 | 2000 帧顺序扫描变成 1 节点；Vulkan 需扩 H≤384/fused kernel |
| SoftSignGLU 融合 op | acoustic | 每步 12 个 GLU ×5 节点 → 12 节点；20 步省 ~1.2k 节点 |
| 谐波激励走宿主 | vocoder | 避免图内 cumsum 语义问题 |
| 常量曲线批量预计算（key_shift/speed/spk） | acoustic | 短句 5–10 ms（**variance 曲线不可常量化**） |
| 布局免 transpose（channel-major） | acoustic/variance | 省 ONNX 46 个 transpose 的大部分 |
| 算子融合（conv+leaky+bias+residual、LN+scale） | vocoder/acoustic | gsv：subpixel 115→68 ms |
| Vulkan pipeline cache | 全局 | 冷启动 2–3× |
| CPU 常驻 threadpool | 全局 | 嵌入式反复调用省 spawn |
| 降精度档 P1（默认）/P2–P4（实验） | 非声码器 | 带宽/算力收益；P1 发布，其余仅实验 |

### 6.2 阶段间（缓存）

- **缓存键**：`hash(tokens, languages, durations/ph_dur, curves, spk mix, gender/velocity, depth/steps, seed) + backend + 模型/转换器版本 + dtype` 分级：
  - `L1` condition（fs2 输出）+ conditioner cache + aux_mel：仅当 melody/曲线/时长/音素变化时失效；
  - `L2` mel：当 noise/seed/steps 变化时失效，L1 可复用；
  - `L3` wav：当 mel/f0 变化时失效。
- OpenUtau 场景：编辑 pitch/表情 → 只重跑 variance(pitch) + acoustic + vocoder；编辑歌词/音符 → 全跑；换种子/重采样 → 复用 L1。
- 缓存容量：按句（utterance id）保存最近 N 条，显存/内存双份管理（GPU 后端缓存住后端 buffer；CPU 用 host 内存）。
- 接口暴露 `run(stage, inputs, reuse=...)` 与 `cache_key`，让宿主决定复用。

### 6.3 后端/调度

- 默认：acoustic/variance/vocoder → Vulkan，duration → CPU（小、延迟低，省一次 GPU 提交）；可配置。
- 阶段串行执行（先不做跨句/跨阶段流水线）；为将来留 `submit/async` 接口。
- macOS：只保留 Vulkan 后端，用 **MoltenVK** 跑；不做 Metal 后端（用户决定）。
- 说明：模块按“实现工序”分步推进（§2.4），不是多进程/分布式部署。

### 6.4 近似加速与可调项

- **cache-dit**：**默认关闭**；开启时 acoustic 20 步 → 约 11 步开销；`Fn/threshold/warmup` 走 `model_config.json` + API 覆盖，**参数需针对 LynxNet2（非 DiT）重新扫描**；M4 做参数扫描与 A/B，若不稳定保持默认关、仅作高级选项。
- 减少采样步数（acoustic 20→12/8，variance 10→6）：引擎透传，文档给出质量/速度曲线。
- 降精度档：P1 默认；P2–P4 仅实验（见 §5）。
- 不做 inpaint；retake（pitch/方差）保留。

---

## 7. 运行时、线程与内存

- **初始化**：解析 manifest + `model_config.json` → 加载模块 GGUF 到后端 buffer（按需）→ 创建 backend/threadpool/pipeline cache → 预热（可选：跑一次短句图）。
- **CPU**：`ggml_backend_cpu_set_n_threads` + 常驻 `ggml_threadpool`（默认 `min(16, cores)`）；析构顺序 buf→tpool→backend。
- **Vulkan**：单 device/单 queue；`GGML_VK_PIPELINE_CACHE_PATH` 默认 `%LOCALAPPDATA%/diffsinger/`；图执行串行；coopmat2 作为精度/速度实验项（记录是否触发）。
- **macOS**：Vulkan(MoltenVK)，同一套 Vulkan 路径；无 Metal 专属代码。
- **内存**：
  - 权重常驻（f32：约 536 MB；f16w：约 296 MB；模块化可按需加载）；
  - 激活用 `ggml_gallocr` 按图复用，单图峰值估算：acoustic T=1722 约 100–200 MB、vocoder 约 300–500 MB（**需实测**）；
  - cache-dit 的跨步缓存 tensor 常驻（acoustic 6 层 × [1024,T] × 若干）；缓存池可配置上限。
- **确定性**：固定 seed 时同 backend 输出可复现（Vulkan 同 vendor 内应确定；跨后端不要求逐位）。
- **错误处理**：C ABI 返回错误码 + `ds_last_error()` 字符串；不可恢复错误（OOM、图构建失败）带阶段与形状信息。

---

## 8. API 设计

### 8.1 C ABI（草案，稳定后冻结）

```c
typedef struct ds_engine ds_engine;
typedef struct ds_model ds_model;      /* 一个模型目录（模块 manifest） */

typedef enum { DS_BACKEND_AUTO=0, DS_BACKEND_CPU, DS_BACKEND_VULKAN } ds_backend; /* macOS: Vulkan=MoltenVK */
typedef enum { DS_STAGE_DURATION=1, DS_STAGE_VARIANCE=2, DS_STAGE_ACOUSTIC=4, DS_STAGE_VOCODER=8 } ds_stage;

typedef struct {
    ds_backend backend;          /* 全局默认 */
    ds_backend stage_backend[4]; /* 可选，AUTO=跟随全局（如 duration→CPU） */
    int32_t n_threads;           /* CPU 线程数，0=auto(16) */
    int32_t dtype;               /* 0=f32(P0/对拍), 1=f16w(P1,默认), 2=f16a, 3=q8w, 4=q4w */
    int32_t seed_default;        /* 默认噪声 seed */
} ds_options;

typedef struct {
    const int32_t* tokens;      int32_t n_tokens;
    const int32_t* languages;   /* 可空 */
    const int32_t* word_div;    int32_t n_words;   /* dur_type=rel 必需 */
    const int32_t* word_dur;    int32_t n_words;   /* dur_type=rel 必需（帧预算） */
    const int32_t* ph_midi;
    const float*   curves;      /* pitch, breathiness, voicing, tension, gender, velocity, expr, retake ... */
    int32_t n_frames;
    int32_t spk_id;             /* 多说话人 id 或 -1（用 spk_embed） */
    const float* spk_embed;     /* [384] 或 [n_frames,384] */
    int32_t depth;              /* 0..1000 连续加速（映射 t_start=max(1-depth/1000,T_start)） */
    int32_t steps_acoustic;     /* 0=用 config 默认（20） */
    int32_t steps_variance;     /* 0=用 config 默认（10） */
    uint64_t seed;              /* 噪声 seed；同 seed+backend 可复现 */
    const float* noise_acoustic; int32_t noise_frames;      /* 可空：注入噪声（对拍/调试） */
    const float* noise_pitch;    int32_t noise_pitch_frames; /* 可空 */
    const float* noise_variance; int32_t noise_var_frames;  /* 可空 */
    /* cache-dit（默认关；0/负值=用 config 默认） */
    int32_t cache_dit_enable; int32_t cache_dit_fn;
    float   cache_dit_threshold; int32_t cache_dit_warmup;
} ds_request;

typedef struct {
    float* ph_dur;              /* [n_tokens] 相对时长（未整数化） */
    float* pitch;               /* [n_frames] MIDI */
    float* breathiness, *voicing, *tension;
    float* mel;                 /* [n_frames * 128] */
    float* wav;                 /* [n_samples] */
    int32_t n_samples;
} ds_result;

int  ds_engine_create(const char* model_dir, const ds_options*, ds_engine**);
int  ds_engine_stage_supported(ds_engine*, ds_stage);
int  ds_run_stage(ds_engine*, ds_stage, const ds_request*, ds_result*, uint32_t reuse_flags);
int  ds_run_plan(ds_engine*, const ds_request*, uint32_t stages, ds_result*,
                 ds_plan** out_plan);            /* 预览缓存计划：记录 L1/L2/L3 命中 + cache-dit 步数 */
int  ds_run_pipeline(ds_engine*, const ds_request*, ds_result*);
void ds_plan_free(ds_plan*);
void ds_engine_destroy(ds_engine*);
const char* ds_last_error(void);
```
- 每阶段可单跑；`reuse_flags` 控制 L1/L2/L3 缓存复用；`ds_plan` 让宿主（OpenUtau）知道哪一级命中，从而只重跑必要阶段。
- 输入约定：音素 id 来自模型目录 `phonemes.json`；曲线按 OpenUtau 语义（pitch=MIDI 半音、expr 0..1、retake bool、gender 0..1、velocity 倍率）；**inpaint 相关字段不存在（首版不做）**。
- 输出约定：wav f32（44.1 kHz）+ 中间结果（mel/pitch/方差）供 UI 显示/缓存。
- 生命周期/内存：输出 buffer 由调用方提供或引擎分配（`ds_result_free`）；同一 engine 内串行执行 stage；取消接口 `ds_cancel`（M5）。
- 确定性：同 seed + 同 backend 逐位可复现；跨 backend 不保证。
- **能力查询**：`ds_model_capabilities()` 返回模块清单、`dur_type`、各 variance 的 **value range/clamp**（原值，不再有 `voicing_domain` 字段）、`use_mix_ln/use_stretch_embed`、smoothing/bins 等，OpenUtau 据此决定流程与曲线映射。

### 8.2 CLI

```
diffsinger-cli synth  --model <dir> --score score.json --out out.wav \
    [--backend auto|vulkan|cpu] [--steps-acoustic 20] [--steps-variance 10] \
    [--seed 0] [--depth 0.5] [--cache-dit on|off] [--cache-dit-fn 8] [--cache-dit-threshold 0.02] \
    [--dump-mel|--dump-pitch|--stage dur,variance,acoustic,vocoder] [--json-metrics]
diffsinger-cli inspect --model <dir>      # 模块表/model_config/后端能力
diffsinger-cli bench   --model <dir> --frames 512,1024,1722 [--iter N] [--steps-acoustic 20]
diffsinger-cli serve   --model <dir> [--backend ...]   # stdin/stdout JSON-Lines 协议（供 OpenUtau 阶段一使用）
```
- `score.json`：简化版谱面（tokens/languages/word_div/word_dur/ph_midi/notes/curves/spk），由 OpenUtau adapter 生成；也支持 `--from-utau` 的导出格式（M6）。
- `serve` 模式按句接收请求、返回 wav/mel + 各阶段耗时 + 缓存命中 + cache-dit 实际步数，避免进程启动开销（管线缓存/权重常驻）。
- 调试：`--noise-file` 注入噪声（与参考对拍）；`--seed` 控制噪声，固定 seed 输出可复现。

### 8.3 OpenUtau 集成路线

1. **阶段一（快）**：CLI/`serve` 进程级替换 —— OpenUtau 调外部进程生成 wav；验证音质/性能，不改进程。
2. **阶段二（推荐）**：`libdiffsinger` 的 C ABI + OpenUtau 原生 backend（C# P/Invoke），按 stage 调用 + 缓存复用，替换 ONNX Runtime 路径。
3. **阶段三**：参与 OpenUtau 的 DiffSinger renderer 抽象，作为可选后端与 ONNX 并行。

**集成前置条件/坑**（详见 `_research/openutau_integration.md`）：
- **`dur_type: rel`**：参考模型要求 `word_div/word_dur`；本机 OpenUtau 快照不支持（无 `dur_type` 字段、phonemizer 不喂这两个输入），**上游 master 已修复**。要么升级 OpenUtau，要么 adapter 侧补 `word_div/word_dur`（注意尾部 SP 约定）。
- **整数化差异**：OpenUtau 的 `DurationsMsToFrames` 是 `round(x+0.5, ToEven)`，训练端是 `cumsum().round()`；引擎提供两种模式（OpenUtau 兼容 vs DiffSinger 精确），默认精确并在集成时对齐。
- **曲线换算**：pitch/dyn/genc/brec/voic/tenc/ene/velc/pexp/shfc/cl01 → 模型输入的公式以 OpenUtau 源码为准；voicing 用户曲线 `(user−100)*12/100` 再 clamp 到模型 range（range 从 `model_config.json` 读，**不再有 `voicing_domain` 概念**）。
- **缓存键**：现有 wav 缓存名不含 backend/模型版本/dtype → 必须扩展，否则 ONNX 与 GGML 产物会互相命中。
- **模型包布局**：在 OpenUtau 歌手目录里以 sibling `.gguf` + 原 `dsconfig.yaml` 共存（零侵入）；具体 40+ GGUF 元数据键见 `_research/openutau_integration.md`。

---

## 9. 测试与验证

### 9.1 单算子

- 每个算子在 CPU 上对 numpy/torch fp64 参考做随机形状测试（含 k=3/7/11/31、groups、padding、dilation、非连续输入）。
- 关键回归项：conv1d 互相关/翻核、subpixel 等价 convT、softsign GLU、LN eps、RoPE、滑窗注意力 relative bias、mask 语义。
- Vulkan：同样的测试跑一遍（阈值放宽到 1e-5），并检查逐位可复现。

### 9.2 阶段对拍（核心）

- `tools/dump_reference.py`：用 conda 环境加载 PyTorch deployment 模块，**注入固定噪声**（替换 `torch.randn`/`RandomNormalLike` 路径为固定张量），dump 每阶段输入/输出到 `.f32`（含 shape 元数据）。
- `diffsinger-cli` 增加 `--dump-stage` / `--noise-file` 模式，产出同布局的 `.f32`；`tools/parity_check.py` 比对 corr/maxabs/RMS/SNR + 分段。
- 覆盖形状：T=256/1024/1722/2048，token 数 50/300/800，短句与长句；acoustic 固定 20 步（另测 10 步）。
- **duration 整数化专项**：用参考 `dur.onnx` 输出验证“cumsum round diff”与 RhythmRegulator 结果逐帧一致（已离线验证 4 组形状 0 帧差异，`_research/rr_check.py`），并对边界情况（.5 附近、零时长、尾部 SP）做 fuzz。
- 验收：见 §1.3。

### 9.3 端到端

- 固定 seed 跑整链，与 PyTorch 参考比 mel/wav；再与 ONNX Runtime DML 比听感（ONNX 噪声不同，不能逐位比）。
- 音频指标：SNR/corr、DC、削波、静音段、响度；听感 A/B（至少 3 个说话人 × 中英日）。
- 边界：空句/单音素/超长句（>60 s）/零时长音素/静音 f0=0/多说话人 mix/**`word_dur` 尾部 SP**。
- **cache-dit A/B（默认关）**：开启/关闭的 mel 差异、听感、实际步数/耗时统计；针对 LynxNet2 扫描 `Fn/threshold/warmup`（不照搬 DiT 参数）。
- **精度矩阵**：P0（f32）对拍 → **P1（f16 默认）验收**；P2–P4 只做实验记录（声码器只跑 P0）。
- **噪声确定性**：同 seed 两次运行输出逐位一致；不同 seed 产生不同噪声但统计一致；`--noise-file` 注入与参考一致。
- **OpenUtau roundtrip**：用真实歌手目录（`F:\OpenUTAU\Singers\YousaV1.65c`）跑一遍 adapter → 引擎 → wav；校验缓存键（backend/模型版本不同不会误命中）。

### 9.4 性能基准

- `bench_stages`：每阶段 warmup×1 + 计时×N（中位），表格输出；同时跑 ORT CPU/DML 基线（复用 `_research/bench_ort3.py`，注意 acoustic 默认 20 步、其它 10 步）。
- 记录：commit、llama.cpp pin、补丁 hash、CMake flags、env、GPU 驱动、二进制 mtime（前作血泪规约）。
- 报告：`docs/BENCHMARKS.md`，冷/热分离，Vulkan/CPU（及 macOS Vulkan/MoltenVK 冒烟数据），含 cache-dit on/off 与降精度档。

---

## 10. 里程碑与排期（单人估算，约 5–6 周）

| 里程碑 | 内容 | 交付验收 | 估时 |
|---|---|---|---|
| **M0 骨架** | 仓库/CMake；拉取 **llama.cpp @ `f0c41e0` + gsv 总补丁**（+ 增量补丁）；backend/GGUF loader；`model_config.json` 解析；模块化转换器（linguistic/dur/pitch/variance/vocoder/acoustic）；`inspect` CLI | CPU 加载全部模块；张量级/配置校验通过；CPU+Vulkan build；macOS MoltenVK 至少编译 | 4–6 d |
| **M1 小模型阶段** | duration 图（rel 整数化，无 RR 重归一化）+ variance 两图（10 步展开、宿主 postproc）；stage 对拍；Vulkan GEMM 微基准 | duration/variance corr ≥ 0.99999（CPU）；Vulkan 有效算力结论 | 4–6 d |
| **M2 acoustic** | fs2 条件图 + ConvNeXt aux + **20 步** reflow + conditioner cache + `ggml_gru`（先 CPU 兜底）+ SoftSignGLU 融合 op；Vulkan GRU 方案 B/C | acoustic mel corr ≥ 0.99999（CPU），Vulkan 初步 | 7–9 d |
| **M3 vocoder** | gsv 蓝本：subpixel M=3 + `conv_direct_1d_fused` + source 注入 + 宿主 fastsinegen | wav CPU corr ≥ 0.9999999；Vulkan ≥ 0.99999；性能接近 gsv 比例 | 4–6 d |
| **M4 性能/精度** | Vulkan 调优（dwconv/pipeline cache/布局/GRU）+ CPU 线程 + **P1 默认档验收 + P2–P4 实验** + **cache-dit 默认关的参数扫描/可选优化** + bench 报告 | 达到 §1.3 性能线；BENCHMARKS + PRECISION 报告 | 6–8 d |
| **M5 API/集成** | C ABI 冻结（seed/cache-dit/模块查询）、CLI/`serve`、OpenUtau adapter（含 `word_div/word_dur` 补齐或升级 OpenUtau）、模型打包、文档 | 外部调用示例 + OpenUtau 端到端 demo | 4–5 d |
| **M6 可选** | retake 完整交互、inpaint（后续）、q8/q4 实验转正评估、Metal 后端、CUDA | 按需求取舍 | 视情况 |

> 关键路径：M1 → M2 → M4。M3（声码器）风险最低，可与 M2 并行/前置验证。
> Vulkan 早期验证：M1 结束即用 variance 图（纯 matmul）测出该后端 GEMM 有效算力，提前决定 f16/coopmat2 档是否作为默认。
> **前置依赖**：`dur_type: rel` 需要 OpenUtau 上游 master 或 adapter；若走 adapter，M5 前需先与用户确认采用哪种方式。

---

## 11. 风险与回退

| 风险 | 触发信号 | 回退方案 |
|---|---|---|
| Vulkan GEMM 不达标 | M1 后 variance 阶段 > 300 ms | ① P2 f16 激活/coopmat2 实验（需 A/B）；② 调 tile 组合；③ 降低 acoustic steps 默认（20→12） |
| 深度卷积性能差 | acoustic 每步 > 30 ms 或 vocoder > 600 ms | ① `CONV_2D_DW`（H=1）先上；② 增量补丁加 1D dw direct kernel；③ 与 dense conv 融合 |
| GRU 拖慢条件图 | CPU 兜底 > 100 ms/句 | 扩 `gru.comp` 到 H≤384（方案 B）→ 仍慢则 fused kernel 融合 `Wih·x`（方案 C，参考 ggmlR） |
| CPU 不达标 | 声码器 > 6 s 或 acoustic > 11 s | subpixel+fused direct conv；16 线程；P1/P3 降精度档；必要时 acoustic 用 cache-dit（步数减少对 CPU 同样有效） |
| MoltenVK 不兼容/性能差 | macOS 冒烟失败 | 图构建期能力查询 + 回退；MoltenVK 下避免依赖 Vulkan 1.3/扩展特性；必要时 macOS 只跑 CPU 兜底 |
| 精度对拍失败 | P0 阶段 corr < 0.999 | 逐算子二分（dump 中间张量）；优先查 LN eps / RoPE / mask / subpixel 翻核 / timestep 表 |
| **P1 默认档听感劣化** | f16 档 A/B 有差异 | 定位敏感模块（LN/GLU/attention/ConvNeXt）→ 这些模块权重回 f32（混合档），或回退 P0；声码器永 P0 |
| cache-dit 听感劣化/命中率低 | mel corr 下降或提速 <15% | 调 `Fn/threshold/warmup`；默认保持关闭，仅作可选加速 |
| 模型变体（mix_ln/stretch_embed 开） | 加载报错 | 图 builder 按 `model_config.json` 分支；M1 就把两种开关的图路径写好（参考权重关闭，用 PyTorch 构造开关版测试） |
| OpenUtau 接口不匹配 | adapter 返工 | 先 CLI 后库；C ABI 以阶段为单位（兼容任意 UI 缓存策略） |

---

## 12. 交付物清单

1. `docs/RESEARCH_REPORT.md`（调研）、`docs/IMPLEMENTATION_PLAN.md`（本文）、`docs/BENCHMARKS.md`（M4）、`docs/GGUF_FORMAT.md`、`docs/PRECISION.md`（精度矩阵报告）。
2. 可构建源码（CMake，Windows/Linux/macOS）与 **vendored gsv.cpp 总补丁 + 我们的增量补丁**（幂等应用）。
3. `tools/convert_ckpt_to_gguf.py` + **模块化模型包**（linguistic/dur/pitch/variance/acoustic/vocoder + `model_config.json`），默认产出 **f16w 档**（非声码器）+ f32 声码器；另产出 f32 P0 参考包。
4. `libdiffsinger` C ABI + C++ 封装 + `diffsinger-cli`（含 `serve`）。
5. 测试：单算子/阶段/端到端/精度矩阵/噪声确定性 + parity 脚本；CI（至少 CPU）。
6. 基准报告：Vulkan/CPU vs ONNX CPU/DML（RTX 2070 + 本机 CPU；acoustic 20 步/其它 10 步），含 cache-dit on/off、冷/热、分阶段、分形状。
7. OpenUtau 集成说明（adapter 草案 + 模块化模型目录格式 + `word_div/word_dur` 方案）。
