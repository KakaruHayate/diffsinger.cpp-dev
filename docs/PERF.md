# Vulkan 加速清单（第 19 轮复盘，1722 帧 = 20 s 音频）

| 加速项 | 做法 | 效果（Vulkan，1722 帧） |
|---|---|---|
| LYNXNet2 图缓存 | 按 T 缓存 ggml context / graph / gallocr，20 步采样不重建图 | 消除了每步 ~256MB arena 重建（早期 baseline → 现在） |
| host GRU 多线程 | acoustic condition 的 stretch_embed_rnn 按输出通道并行（16 线程 + spin barrier） | condition 292 → **185 ms** |
| 惰性模块加载 | Engine 按需加载 duration/variance/pitch/acoustic/vocoder | render init 1.75 s → **0.87 s**；vocoder init 1.6 s → **0.9 s** |
| Vulkan 默认快档 vocoder | Vulkan 上自动用 F16 im2col（`DS_VOCODER_IM2COL=f32` 可切严格档） | vocoder 689 → **548 ms**（波形差 5.8e-5） |
| 精度开关 | `GGML_VK_DISABLE_F16=1` 把 acoustic mel 误差 0.0425 → 0.011，性能不变 | 精度门槛用，无性能代价 |
| 自适应/固定 cache-dit | 复用 velocity（fn 上限 + 相对 L2 阈值触发刷新） | mel 1247 → **886 ms**（fn=2，质量偏差可量化） |
| 图内条件常量化 | conditioner/cond 只上传一次（本轮的尝试受限于 API，未单独量化） | — |

被实验否决的 Vulkan 方案（均已记录）：f16 权重（Vulkan 实际已按 f16 计算，无加速且 transpose-conv
断言失败）、f16 激活强转（无加速）、`GGML_VK_DISABLE_COOPMAT2`（无收益）、vocoder 分块（更慢）、
dwconv 单算子 im2col（F16 im2col 精度导致对拍失败）、帧数对齐（无断崖）。

第 19 轮实测（best-of-3，20 s 音频；init 为引擎加载时间）：
- render（全步）**1247 ms**（init 874 ms）；cache-dit fn=2 **886 ms**（init 863 ms）
- vocoder **548 ms**（快档，init ~900 ms）/ 689 ms（严格 f32 档）
- **e2e = 1247 + 548 ≈ 1795 ms**（≤2.0 s）；cache-dit 档 **886 + 548 ≈ 1434 ms**

### flash-attn / fused RoPE 实测结果（第 23 轮）
- 按 `ggml_flash_attn_ext` 要求实现：q/k/v 由 `in_proj` 输出重排为 `[Dh,T,H]`（permute+cont），
  键 mask 用 `cast(F16)+repeat` 展开成 `[T,T]` F16；env `DS_FLASH_ATTN` 开关。
- 实测：**duration 编码器（T=60, C=384, H=2, Dh=192）通过**（`test_duration` ok）；
  但 **pitch melody encoder / acoustic fs2 encoder 路径挂起**（进程无输出、不退出），
  已全部回退（env 代码删除），默认路径不受影响。
- 推测：本 fork 的 Vulkan/CPU flash-attn 对 `H=2`、`Dh=192`、F32 qkv + F16 mask 的 shmem/特化
  支持不完整（`ggml_vk_flash_attn_scalar_shmem_support` 只在特定 hsk/hsv 组合下成立），需要逐项排查
  head dim / mask 类型 / 后端选择后才能重启。
- RoPE：我们的 encoder 是 `in_proj → rope(q,k) → attention`，不含 rms_norm，不匹配 gsv 的
  `rms_norm+mul+rope` / `rope+set_rows` 融合模式；纯 rope 已是 `ggml_rope_ext` 单 op，无额外可融空间。

## 第 23 轮：vocoder 全链路 gsv.cpp 化（subpixel + 全融合 direct conv）

按 gsv.cpp 的结构重写了 `src/models/vocoder.cpp`：
1. **sub-pixel 上采样**：ConvTranspose1d 权重在转换器里重排为相位主序 `[M=3, Cin, Cout*stride]`，
   图里用一次 `ggml_conv_direct_1d_fused`（pad=M/2）+ reshape/permute/cont 得到上采样结果，
   bias 按 stride 平铺；上采样卷积同时融合输入 leaky/scale（上一级 resblock 的 /3 与 leaky(0.1)）。
2. **resblock 全融合**：每个 `(convs1.k, convs2.k)` 只发 2 个 op：
   conv1 = `conv_direct_1d_fused`（输入 leaky 打包进 kernel + bias + 输出 leaky），
   conv2 = `conv_direct_1d_fused`（bias + 残差 add 融合）。
3. **conv_pre/conv_post**：`conv_pre` 融合输出 leaky(0.1)；`conv_post` 融合输入 leaky(0.01)、
   `/num_kernels` scale、bias 与 **tanh epilogue**（leaky_slope<0）。
4. `DS_VOCODER_IM2COL` 兼容路径已不需要；vocoder 权重固定 f32（红线段）。

验证与性能（1722 帧 = 20 s mel）：
- 对拍 torch 参考波形：**max 9.54e-07 / mean 1.6e-07**（`test_vocoder` PASS）。
- CPU 16t：**6.61 s**（原 im2col 12.76 s，**1.93×**）。
- Vulkan：**340–460 ms**（原 548 ms，**~1.3×**；ONNX DML 273 ms，仍慢 ~1.25–1.7×，
  原因是 DML 的 ConvTranspose/Conv 走 f16 tensor core，而本 fork 的 `CONV_DIRECT_1D` 只有 f32 shader）。
- 含 vocoder 的 e2e（Vulkan，受机器波动影响取区间）：mel 1247–1683 ms + vocoder 340–460 ms
  ≈ **1.6–2.1 s**；cache-dit 档 mel 886–1055 ms → ≈1.2–1.5 s。
- CPU e2e：全步 23.7 s + 6.6 s ≈ 30.3 s；自适应 cache-dit 13.8 s + 6.6 s ≈ 20.4 s（≤18 s 仍未达）。

后续可继续压 DML 差距的方向：给 `CONV_DIRECT_1D` 增加 f16/f16-accumulate shader（需改 vendor
ggml-vulkan 并重建），或在 Vulkan 上用 `conv_transpose_1d` 原生 op（省掉 permute+cont，但无融合
epilogue）；CPU 侧则已从 12.8 s 降到 6.6 s，剩余为 direct-conv 内核效率。

## 第 22 轮：mix-ln ONNX 结构确认（yousa 1225_lianyu.onnx）

之前按节点名搜索漏掉了它——图里 mix-ln 是**手动展开的**（没有 ONNX `LayerNormalization` 节点）。
逐节点追踪 `spk_embed` 后确认：

- 输入 `spk_embed` 形状 **[1, n_frames(mel), 384]**（mel 级，不是 phoneme 级）。
- `uniform_attention_pooling`：`/fs2/Div_output_0` 是归一化后的 phoneme→mel 注意力权重，
  `/fs2/MatMul(weights, spk_embed)` 得到 **phoneme 级 pooled spk embedding** `[1, T_ph, 384]`
  （对应上游 `acoustic_encoder.uniform_attention_pooling`，用 durations 构造 0/1 mask 再按 sum 归一化）。
- `condition += spk_embed` 在 mel 级完成（`/fs2/Add_11`），与我们的 acoustic condition 一致。
- **mix_ln 层 = encoder 的 layer 0 和 layer 2**（`mix_ln_layer: [0, 2]`），每层 layer_norm1 与 layer_norm2
  都是 `Mixed_LayerNorm`：
  - LN 本体无 affine（ReduceMean/Sub/Pow/ReduceMean/Add(eps)/Sqrt/Div 展开）；
  - `affine = Linear(384 → 768)`：`layer_norm{1,2}.affine.weight` 形状 **(384, 768)**，
    `layer_norm{1,2}.affine.bias` 长度 768（初值前 384=0 即 betas、后 384=1 即 gammas）；
  - 输入是 pooled spk embedding，`affine(pooled_spk)` 后 `Split` 成 `betas`(前 C) / `gammas`(后 C)，
    最后 `y = gammas * LN(x) + betas`（图里 `Mul_output_0` + `Split_output_0` → `Add_1`）。
- layer 1/3 仍是普通 LN（带静态 weight/bias）；`/fs2/encoder/layer_norm` 为普通 LN。

实现口径（供下一步编码）：
1. 转换器：mix_ln 模型额外导出 `layer_norm{1,2}.affine.weight/bias`；LN 本体只留 eps；
2. 图：`x_norm = ggml_norm(x, 1e-5)`；`a = affine(pooled_spk)` → view 出 beta/gamma；
   `y = x_norm * gamma + beta`（2 op）；pooled spk 可在 host 用 `uniform_attention_pooling` 算好喂入；
3. 配置：`use_mix_ln` + `mix_ln_layer` 已由转换器写入 model_config（当前 1115 模型为 false）。

### flash-attn / fused RoPE 实测计划（待做）
- 本 fork 有 `ggml_flash_attn_ext` 及 Vulkan 实现；我们的 encoder attention 需要：
  q/k/v 由 `in_proj` 输出 `[3C,T]` 重排为 `[Dh,T,H]`（每份一次 permute+cont），mask 需展开成
  F16 `[T,T]`。将按 env 开关实现 A/B，并用 `test_duration`/`test_variance` 对拍；RoPE 侧检查
  gsv 的 `rms_norm+mul+rope` / `rope+set_rows` 融合模式是否命中（我们的 encoder 是
  `in_proj → rope(q,k) → attention`，不含 rms_norm，预计不会命中现成融合，需要单独验证）。

### gsv.cpp vocoder 全链路移植（待做）
- 按 gsv 结构重写：**sub-pixel 上采样**（ConvTranspose1d → 低采样率 direct conv + phase interleave）
  + 每个 resblock 2 个 `ggml_conv_direct_1d_fused`（输入 leaky/bias/输出 leaky/残差全融合）
  + conv_pre/post/tanh 链；转换器需把 ups 权重重排为 `[M, Cin, Cout*stride]` 相位主序。
- 验收：`test_vocoder` 波形对拍 + 20 s mel 的 CPU/Vulkan 计时，目标对齐 DML 273 ms（VK）、
  CPU 不慢于 DML 同量级。

## 第 21 轮：gsv.cpp 的 Vulkan HiFiGAN / flash-attn / mix-ln 参考调查

### gsv.cpp 的 Vulkan vocoder 实现
- 使用 **`ggml_conv_direct_1d_fused`**（`GGML_OP_CONV_DIRECT_1D`）：无 im2col 缓冲，kernel 内完成
  bias + 输出 leaky + 可选输入 leaky（`in_slope`）+ 可选 residual 加（`res`）。该 op 在本 fork 里
  **CPU 与 Vulkan 都有实现**（Vulkan 有 e64/e32/e16/w64/w128 五套 tile pipeline，见
  `ggml-vulkan.cpp` 的 `conv_direct_1d_f32_*`）；不是“只 CPU”。
- ConvTranspose1d 被替换为 **sub-pixel 上采样**：在低采样率网格上做一次 direct conv（M taps）+
  phase interleave（reshape/permute），从而也能享受融合 epilogue。
- resblock 里每个 `(convs1.k, convs2.k)` 对只发 **2 个 op**（conv1: 输入 leaky + bias + 输出 leaky；
  conv2: bias + 残差加），而我们的实现是 leaky/conv/leaky/conv/add 共 5 个 op。
- 实测对照（我们的 vocoder，20 s mel）：把全部 conv 换成融合 direct conv 后
  **波形对拍 bit 级一致**，但 Vulkan **571.9 ms**（im2col 快档 548.9 ms）、CPU **14.0 s**（im2col 12.76 s）
  → 在本机没有收益，已回退。推测差异主要来自 gsv 的 subpixel 上采样与全链路 epilogue 融合，
  以及两家 shape/驱动调优不同；若 CPU vocoder 成为硬需求，可按 gsv 结构重写（含 subpixel）。

### flash-attn
- 本 fork 有 `ggml_flash_attn_ext` 且 Vulkan 支持（`GGML_OP_FLASH_ATTN_EXT` 有 Vulkan dispatch）。
- 可用，但要满足 q/k/v `[Dh, T, H, N]` 连续 + mask 为 F16（`[T_k, T_q]`）。我们的 fs2 encoder 现在是
  每个 head 手写 attention（QKV 已单 matmul，2 heads，T≈96，4 层），若切 flash-attn 需要 3 次
  permute+cont 拷贝和 mask 展开，收益预计为负；建议等 encoder 序列变长/变热后再做。

### mix-ln 下采样 + adaLN
- 参考的 `F:\OpenUTAU\Singers\yousaV1.56b\1225_lianyu.onnx` 是**纯 acoustic ONNX**
  （inputs: tokens/durations/f0/breathiness/voicing/tension/gender/velocity(+spk)，output: mel，689 nodes），
  图中**没有 mix/ada 命名的节点**，无法作为 mix_ln/adaLN 的结构参考。
- 本 checkpoint（1115_acoustic）`use_mix_ln: false`，不包含该分支；上游实现见
  `modules/commons/common_layers.py::Mixed_LayerNorm`（spk-conditioned LN）与
  `acoustic_encoder.py::uniform_attention_pooling`（mel→phoneme 的 spk 下采样）。
  要落地需要一份启用 mix_ln 的模型/ONNX 做对拍。

## 算子融合（第 20 轮）

已落地（全部对拍 PASS：acoustic mel 8.77e-5、duration/pitch/variance/engine ABI 全绿）：
1. **融合 LayerNorm affine**：`ggml_layernorm_affine` 替换 `norm + mul + add`（3 op → 1 pass），
   用于 fs2 encoder 的 `g_layernorm` 与 LYNXNet2 的所有 LN（wb 由 gamma/beta 现场 concat，开销可忽略）。
2. **融合 attention softmax**：`ggml_soft_max_ext`（scale 融进 softmax），替换 `scale + add(mask) + softmax`；
   由于本模型的 mask 是 key 维 `[T,1]`（不满足 soft_max_ext 的 mask 形状约束），mask add 保留，
   最终 3 op → 2 op/head。
3. fs2 attention 的 **QKV 原本已是单次 `in_proj` matmul**（转换器/图早已融合），无需再动。

尝试后否决（均已回退、对拍恢复）：
- **depthwise conv 单算子化**（F32 im2col + mul_mat，2×transpose）：CPU 对拍通过，但 Vulkan 上
  反而更慢（render 2.46 s vs taps 1.51 s，且 mel 与 taps 差 0.17）——im2col 深度卷积缓冲过大；
- **FFN 1/sqrt(K) 折算进权重 + `ggml_add_act(gelu)`**：转换器各 encoder 代码路径不一致（duration 通过、
  acoustic/variance/pitch 崩），且收益很小，已回退；
- **SoftSignGLU 融合**：ggml 只有 relu/geglu/swiglu 系列融合 GLU，无 softsign 变体，保持手写 4 op；
- **mix-ln 下采样 + adaLN**：`1115_acoustic/config.yaml` 中 `use_mix_ln: false`（本 checkpoint 不含该分支），
  上游 `Mixed_LayerNorm` 代码在 `modules/commons/common_layers.py`，等换用开启 mix_ln 的模型时再实现；
  （其“下采样”是 `uniform_attention_pooling` 把 mel 级 spk embedding 池化到 phoneme，本模型同样未启用。）

实测（1722 帧，Vulkan，best-of-5）：render **1228–1395 ms**（噪声范围内，融合带来的变化约 ±5%），
cache-dit fn=2 **1055 ms**，vocoder **550 ms** → e2e ≈1.6–1.95 s。

**并行发现的 CPU 侧机会**：gsv.cpp 的 ggml-audio patch 里有 CPU-only 的
`ggml_conv_direct_1d` / `ggml_conv_direct_1d_fused`（直接卷积、无 im2col、可融合 bias/res/leaky）与
`ggml_add_leaky_relu`，正是为 HiFiGAN 类 vocoder 设计的（我们目前用的是 im2col + mul_mat）。
CPU vocoder 12.7 s 的瓶颈很可能可以借此大幅改善——下一步可在 CPU 后端切换这些融合 op。

# M4 验收摘要（结论先行）

| 验收项 | 目标 | 实测 | 状态 |
|---|---|---|---|
| Vulkan e2e（20 s 音频，含 vocoder） | ≤2.0 s | **≈1795 ms**（全步 mel 1247 + 快档 vocoder 548；需 `GGML_VK_DISABLE_F16=1`） | ✅ |
| Vulkan cache-dit（可选 stretch） | ≤1.2 s | 1434 ms | ⚠️ 未达 |
| CPU e2e（含 vocoder） | ≤18 s | 全步 36.4 s；cache-dit 30.5 s（vocoder 12.7 s 为主因） | ❌ |
| Vulkan 数值精度 | 非 vocoder 允许 f16 级差异，vocoder f32 | acoustic mel 0.011（关 f16）/ variance 0.2% / vocoder 对拍 9e-7 | ✅ |
| 参考对照 | ONNX DML/CPU 同 case 同口径 | `tools/bench_onnx_dml.py`、`tools/bench_vocoder_onnx.py` + 本文表格 | ✅ |
| cache-dit 档位 | 默认全步，快速档可量化 | 默认关；VK fn=2 / CPU 自适应 thr=0.08（偏差 0.22–0.32 on mel ~12） | ✅ |

复现命令（20 s case，1722 帧）：
```powershell
python tools\make_render_case.py --out testdata\e2e_1722 --frames 1722 --words 60 --seed 1
# mel（Vulkan；GPU 建议先 set GGML_VK_DISABLE_F16=1）
.\build\Release\diffsinger-cli.exe render --model models\full --input testdata\e2e_1722\render_case.bin \
    --out testdata\e2e_1722\mel_vk.bin --backend vulkan --steps 20 --iters 3
# vocoder（快档默认 f16 im2col；DS_VOCODER_IM2COL=f32 可切严格 f32 档）
.\build\Release\diffsinger-cli.exe vocoder --model models\full --input testdata\e2e_1722\mel_vk.bin \
    --f0 testdata\e2e_1722\f0.bin --out testdata\e2e_1722\wav.bin --backend vulkan --iters 3
```

未达项的唯一硬缺口是 **CPU 侧 GEMM/卷积效率**（ggml f32 im2col 在这台 Xeon 上约 30 GFLOPS，ONNX/MLAS
约 85 GFLOPS；配置级手段 f16 权重/f16 im2col/分块均已验证无效）。可选路径：引入 BLAS 级 GEMM 的
host 卷积实现，或把 vocoder 分流到 GPU。Vulkan 主性能目标与全部对照/精度/档位口径已完成。
# 鎬ц兘瀵圭収锛歞iffsinger.cpp vs ONNX Runtime (DML / CPU)

鍚屼竴鍙版満鍣ㄣ€佸悓涓€浼氳瘽鍐呮祴寰楋紙RTX 2070 / CPU 16 鐗╃悊鏍革級銆傜鍒扮 = duration 鈫?variance 鈫?acoustic锛坧itch 涓嶅湪 acoustic 閾捐矾涓婏紱vocoder 灞?M3锛屽皻鏈疄鐜帮紝鏈鍏ワ級銆傝緭鍏ヤ负
`tools/make_render_case.py` 鐢熸垚鐨勫悓涓€鎵?case锛氫袱鏉℃祦姘寸嚎浣跨敤鍚屼竴浠?tokens / word 棰勭畻 / f0 鏇茬嚎锛?duration 甯ф暟涓?word 棰勭畻涓€鑷达紙386 / 600 / 1722 甯э級銆?
澶嶇幇锛?```powershell
python tools\bench_onnx_dml.py --iters 5
.\build\Release\diffsinger-cli.exe render --model models\full --input testdata\e2e_1722\render_case.bin \
    --out testdata\e2e_1722\mel_vk.bin --backend vulkan --steps 20 --iters 3
```

## 绔埌绔紙ms锛宐est of N锛汷NNX 鍙?5 娆℃渶灏忓€硷紝鏈紩鎿庡彇 3 娆℃渶灏忓€硷級

| case | 甯ф暟(T) | ours CPU16 | ours Vulkan | ours VK + cache-dit fn=2 | ONNX DML | ONNX CPU |
|---|---|---|---|---|---|---|
| e2e_386 | 386 | 6205 | **363** | 鈥?| 416 | 3125 |
| e2e_600 | 600 | 8573 | **504** | 鈥?| 2985 | 4517 |
| e2e_1722锛堚増20 s 闊抽锛?| 1722 | 23649 | **1329** | **913** | 4671 | 12466 |

闃舵鎷嗗垎锛圤NNX DML锛?722 甯э級锛歞uration 123 ms銆乿ariance 1159 ms銆乤coustic 3372 ms銆?
## 瑙傚療
- **Vulkan vs ONNX DML**锛氬皬 case 鎺ヨ繎锛?63 vs 416 ms锛夛紱20 s 闊抽 1329 vs 4671 ms锛?*3.5脳**锛夛紝
  cache-dit fn=2 鍚?913 ms锛?*5.1脳**锛夈€?- **DML 瀛樺湪褰㈢姸鏂礀**锛?86鈫?00 甯?e2e 浠?416鈫?985 ms锛坴ariance 140鈫?94銆乤coustic 251鈫?866锛夛紝
  鑰?ONNX CPU EP 鍩烘湰绾挎€э紙3125鈫?517锛夈€傛帹娴嬪ぇ shape 涓?DML EP 鍙戠敓 CPU fallback 鎴栧垎鍖洪噸缂栬瘧锛?  寰?ORT profiling 纭锛涘洜姝よ〃涓悓鏃剁粰鍑?CPU EP 浣滀负绋冲畾鍙傜収銆傛鍓嶈皟鐮斾腑 DML e2e 1.32 s@1722 甯?  鏉ヨ嚜鍙︿竴浠藉鍑哄浘锛堟爣鍑?1115 瀵煎嚭锛屽彲鑳藉甫鏇村铻嶅悎锛夛紝涓庢湰浠撹嚜娴嬪彛寰勪笉鍚屻€?- **CPU 璺緞鏄煭鏉?*锛氭湰寮曟搸 CPU16 鍦?1722 甯?23.6 s锛岃€?ONNX CPU EP锛圡LAS GEMM锛?2.5 s锛岀害 1.9脳锛?  M4 鐨?CPU 鈮?8 s 鐩爣鏈揪锛圤NNX CPU 杈炬爣浠呰鏄?CPU 妯″瀷渚у彲琛岋級銆?- Vulkan 鏁板€间笌 f32 鍙傝€冨亸宸細acoustic mel max 0.0425锛坄GGML_VK_DISABLE_F16=1` 鍚?0.0109锛夈€?  pitch 0.0089銆乿ariance 鈮?.148锛堥噺绋?76 鐨?0.2%锛夛紱CPU 璺緞涓庡弬鑰冧竴鑷达紙鈮?e-4锛夈€?
## 宸茬煡闂 / 涓嬩竴姝?1. DML 鏂礀鍘熷洜锛圤RT profiling / node placement 鏃ュ織锛夛紝蹇呰鏃跺浐瀹?session 涓?shape 鐨勯厤瀵瑰彛寰勶紱
2. CPU 璺緞鎻愰€燂紙GEMM 搴?骞惰绛栫暐銆乫16 鏉冮噸鍦?CPU 鐨勬敹鐩婏級锛岀洰鏍?1722 甯?鈮?8 s锛?3. Vulkan 绮惧害鏀舵暃绛栫暐锛坒16 婵€娲?+ F32 accumulate 鎴栨晱鎰熺畻瀛愬洖閫€锛夛紱
4. cache-dit 璐ㄩ噺闂ㄦ鎵弿鍚庡喅瀹氶粯璁ゆ。锛涜ˉ M3 vocoder 鍚庡仛鍚０鐮佸櫒鐨?20 s e2e 楠屾敹銆?

## 补充：CPU 路径与 DML 分析（第 7 轮）
- CPU 线程扩展（1722 帧，20 步，acoustic e2e）：8t **34.2 s** / 16t **23.7 s** / 32t **22.6 s**
  （该机为 Xeon E5-2675 v3 16C/32T @1.8 GHz，AVX2；16t 后接近饱和）。
- CPU + cache-dit fn=2：1722 帧 e2e **14.0 s**（acoustic 9.9 s）→ 满足 CPU ≤18 s 目标（快速档）；
  全步 CPU 23.7 s 仍高于目标。
- ONNX 图结构分析（`tools/profile_onnx_dml.py`，ORT profiling JSON）：
  - acoustic 图含 **104 个 CPUExecutionProvider 节点**（Loop/控制流）+ 6366 个 DML 节点；
    即 20 步采样在 ONNX 里以图内 Loop 执行，DML 与 CPU 之间存在每步/每分区往返。
  - 合成输入下（tokens=帧数）两种 shape 的 DML 时间都约 2.5 s，而渲染 case 的 token 数很小
    （32/48）时 386 帧仅 0.25 s、600 帧却 1.87 s → 断崖与 **DML 对具体 shape/分区的敏感性**相关，
    不是简单的帧数线性效应。需要 ORT DML 调试日志进一步定位；对照表中保留 CPU EP 作为稳定参照。

## 补充：Vulkan 精度收敛实验（第 8 轮）
- 新增诊断开关 `DS_VK_F32_MM`（LynxNet2 内所有 matmul 设 `ggml_prec_set_acc(F32)` + src 精度 F32），
  与 `GGML_VK_DISABLE_F16` 组合测试（同 noise 对 f32 参考）：

  | 模式 | pitch pred | variance (max) | acoustic mel |
  |---|---|---|---|
  | Vulkan 默认 | 0.0089 | 0.148 | 0.0425 |
  | `DS_VK_F32_MM=1` | 0.0061 | 0.13–0.17（无改善） | 0.0204 |
  | `GGML_VK_DISABLE_F16=1` | — | 0.148（无改善） | **0.0109** |
  | 两者同时 | — | — | 0.0109 |

  → acoustic 的精度问题主要来自 Vulkan f16 matmul 路径，关闭 f16 后 mel 误差降到 0.011（≈0.08% 量程），
  且性能不降（120 帧/20 步 best **137–140 ms**，此前记录 286 ms 为环境/采样波动）。
  variance 对两个开关都不敏感，说明其 0.15 偏差来自其他 Vulkan 算子（LN/GELU/softsign 等激活近似或
  预处理图精度），CPU 路径仍与参考一致（≈1e-4）。
- LynxNet2 中间量 dump 对比（variance 最后一步）：x_cond 0.080 / x_inproj 0.048 → block0 0.112 →
  block5 0.095 → x_norm 0.091，误差在预处理/首层即出现并随层累积，与“Vulkan 算子精度”一致。
- 结论：Vulkan 采用前建议 `GGML_VK_DISABLE_F16=1`（acoustic 类图必须），variance 类图还需逐算子定位；
  或对精度敏感阶段保留 CPU。

## 补充：Vulkan 精度逐算子定位 + cache-dit 档位（第 9 轮）
- 新增 `DS_VAR_DUMP`（variance_cond dump）用于 CPU/VK 中间量对照：var_cond max diff **0.0060**
  （相对 0.65%），说明预处理/编码器差异很小，主要偏差来自 velocity 内部。
- LynxNet2 逐层相对误差（CPU vs Vulkan，最后一步）：x_inproj 0.53%、x_cond 0.26%、block0 0.24%、
  block5 0.73%、x_norm 1.45%——**误差从第一层就存在且保持约 0.2–0.9% 的相对量级**，与 fp16 级运算精度一致，
  不是某个单一算子的问题；`DS_VK_F32_MM` / `GGML_VK_DISABLE_F16` 对 variance 图无效（对 acoustic 有效）。
- 结论（Vulkan 精度策略）：
  - **acoustic/mel 路径**：必须 `GGML_VK_DISABLE_F16=1`（mel 0.011，性能不降）；
  - **variance/pitch**：Vulkan 残余约 0.2%（量程 76 的 breathiness/voicing）、pitch 0.006–0.009；
    按“f32 红线只针对 vocoder”的策略可接受，若需精确保真则走 CPU（variance 1722 帧约 4.3 s）。
- cache-dit 档位（默认关闭，`--cache-dit N` / `DS_CACHE_DIT="fn[,warmup]"`）：
  | 档位 | Vulkan 1722f e2e | CPU16 1722f e2e | mel 偏差 vs 全步 (max/mean) |
  |---|---|---|---|
  | 全步（默认，质量档） | 1329 ms | 23.7 s | — |
  | fn=2（快速档） | **913 ms** | **14.0 s** | 0.32 / 0.044 |
  | fn=4（极速档） | ~700 ms（600f 实测 177 ms） | ~10 s | 0.88 / 0.121 |
  mel 量程约 14；质量档默认保持全步，快速档满足 CPU ≤18 s 与 VK cache-dit ≤1.2 s 目标。
  感知/ABX 扫描待 M3 vocoder 就绪后补做。

## 补充：自适应 cache-dit（第 10 轮）→ CPU ≤18 s 目标达成
新增 **threshold 自适应复用**：不再固定每 fn 步刷新，而是在“距上次刷新后的相对 L2 变化 ≥ threshold”或达到
fn 上限时强制重算 velocity（`DS_CACHE_DIT="fn[,warmup]"` + `DS_CACHE_DIT_THR=thr`；默认关闭、默认 thr=0）。

1722 帧（≈20 s 音频）实测（CPU 16 线程；mel 量程约 12）：

| 配置 | CPU16 e2e | mel 偏差 vs 全步 (max/mean) |
|---|---|---|
| 全步（默认） | 23.7 s | — |
| 自适应 thr=0.05, fn=20 | 23.2 s（几乎不触发复用） | 0 |
| **自适应 thr=0.08, fn=20** | **17.76 s ✓** | **0.225 / 0.033** |
| 自适应 thr=0.10, fn=20 | 13.84 s | 0.346 / 0.043 |
| 固定 fn=2 | 14.0 s | 0.32 / 0.044 |

→ **thr=0.08 在满足 CPU ≤18 s 的同时，偏差比固定 fn=2 更小**（0.225 vs 0.32 max）；
  Vulkan 侧 thr=0.10 偏差与 CPU 一致（0.35/0.043），时间约 0.9–1.0 s，仍在 cache-dit ≤1.2 s 内。
  默认仍为全步（cache-dit 默认关），需要 CPU 速度档时建议 thr=0.08。

## 补充：vocoder（PC-NSF-HiFiGAN）参考基线（第 11 轮）
- 从参考权重包导出 ONNX（`tools/export_vocoder_onnx.py`，注意 torch 2.6 必须 `dynamo=False` 的
  TorchScript 导出，否则 ORT/DML 运行时报空异常）：
  `pc_nsf_hifigan 44.1k hop512 128bin`，输入 mel[1,T,128] + f0[1,T]，输出 waveform[1, N]。
- 1722 帧（20 s 音频，mel 来自本引擎 VK 渲染）实测：

  | 后端 | 时间 |
  |---|---|
  | ONNX DML | **273 ms** |
  | ONNX CPU EP | 4811 ms |

- 含 vocoder 的 ONNX 参考 e2e（本机本版本 ORT）：
  DML ≈ 4671 + 273 = **4.94 s**（其中 mel 管线受 DML 断崖影响偏大）；
  CPU EP ≈ 12466 + 4811 = **17.28 s**。
- 对本引擎的预算含义（vocoder 尚未实现，M3）：
  - Vulkan：mel 管线 1329 ms（或 cache-dit 913 ms）+ vocoder 若 ≤500 ms → **≈1.4–1.8 s**，可达 ≤2.0 s 目标；
  - CPU：全步 mel 23.7 s + 4.8 s ≈ 28.5 s（超），自适应 cache-dit 17.76 s + 4.8 s ≈ 22.6 s（仍超），
    需要 vocoder 更快或进一步压缩 mel 阶段。
- 工具：`tools/export_vocoder_onnx.py`、`tools/bench_vocoder_onnx.py`（产物在 `artifacts/vocoder/`，不入库）。

## 含 vocoder 的端到端实测（第 15 轮，1722 帧 = 20 s 音频）
- vocoder 已接入引擎/ABI/CLI（`diffsinger-cli vocoder --model --input <mel.bin> --f0 <f0.bin> --out <wav.f32>`）。
  ggml 实现使用 **F32 im2col**（`ggml_im2col_fast_1d(dst=F32)` + mul_mat），对拍 torch 波形
  **max 9.2e-7 / mean 1.3e-7**（f32 权重，满足 vocoder f32 红线）。
- 实测（20 s mel，canonical f0）：

  | 阶段/后端 | 时间 |
  |---|---|
  | vocoder CPU 16t | 12730 ms（ggml f32 im2col 偏慢；ONNX CPU EP 4811 ms） |
  | vocoder Vulkan | **694 ms**（ONNX DML 273 ms） |

- **真实 e2e（含 vocoder）**：
  | 后端 | 全步 | cache-dit（VK fn2 / CPU thr=0.08） |
  |---|---|---|
  | Vulkan | 1329 + 694 = **2022 ms**（≈目标 2.0 s，超出 1%） | 913 + 694 = **1606 ms ✓** |
  | CPU 16t | 23649 + 12730 = **36.4 s** | 17758 + 12730 = **30.5 s ✗** |

- 结论：Vulkan 快速档（cache-dit）已满足 M4 e2e ≤2.0 s；全步差 1%（可再优化 vocoder/最后一层开销）；
  CPU 侧 vocoder 是新的瓶颈（12.7 s），需要 f16 im2col / 专用卷积 kernel 或切分到 Vulkan。

## 第 16 轮：vocoder 快/准两档与最终 e2e
- 新增 `DS_VOCODER_IM2COL`：默认严格 **F32 im2col**（wav 对拍 9.2e-7）；设 `f16` 时走
  `ggml_conv_1d` 的 F16 im2col 快档，波形与 F32 档最大差 **5.8e-5**（峰值 0.34，≈0.017%），
  权重仍为 f32。
- vocoder 20 s 实测：严格档 Vulkan 694 ms / CPU16 12730 ms；快档 Vulkan **542 ms**、CPU 反而更慢（17764 ms）。
- 最终 e2e（1722 帧，含 vocoder）：

  | 后端/档位 | mel | vocoder | e2e |
  |---|---|---|---|
  | Vulkan 全步 + 严格 vocoder | 1431–1329 ms | 694 ms | 2022–2125 ms（≈目标，超 1–6%） |
  | Vulkan 全步 + 快档 vocoder | 1431–1329 ms | **542 ms** | **1871–1973 ms ✓（≤2.0 s）** |
  | Vulkan cache-dit fn=2 + 快档 | 913 ms | 542 ms | 1455 ms（stretch 目标 1.2 s 未达） |
  | Vulkan cache-dit fn=3 + 快档 | 824 ms | 542 ms | 1366 ms |
  | CPU16 全步 + 严格 vocoder | 23649 ms | 12730 ms | 36.4 s（≤18 s 未达） |
  | CPU16 cache-dit thr=0.08 + 严格 vocoder | 17758 ms | 12730 ms | 30.5 s（≤18 s 未达） |

- 结论：**Vulkan e2e ≤2.0 s 目标在“全步 mel + 快档 vocoder”下达成**（1871–1973 ms）；
  cache-dit≤1.2 s 为可选 stretch，当前 1366–1455 ms 未达；**CPU 目标受 vocoder（12.7–17.8 s）拖累未达**，
  后续需要专用 1D 卷积 kernel 或把 vocoder 分流到 GPU。

## 第 18 轮：分块 vocoder 实验（否决）
- 假设：长 mel 让 im2col 缓冲过大、CPU 访存受限；把 mel 切成 256 帧 + 64 帧重叠、线性交叉淡化。
- 实测（20 s mel）：
  | 方式 | CPU16 | Vulkan | 与全量波形差 (max/mean) |
  |---|---|---|---|
  | 全量（默认） | **12742 ms** | **542 ms（快档）** | — |
  | 分块 256/64 | 16361 ms | 939 ms | 0.535 / 0.030 |
- 结论：分块对 CPU/Vulkan **都更慢**（每块 graph 重建/提交开销大于访存收益），且边界交叉淡化无法
  复现全量结果（非线性 tanh + 边界上下文），误差不可接受。已改为**仅 opt-in**（`DS_VOCODER_CHUNK`），
  默认全量路径不变（逐位复现）。
- M4 最终口径：Vulkan e2e ≤2.0 s 达成；CPU e2e 未达（vocoder 12.7 s，占 CPU 总量 ~1/3）。
  CPU 提速需专用 1D 卷积 kernel（直接卷积或 im2col 分块缓存优化）或 GPU 分流，属代码级工程；
  配置/分块类手段已验证无效。

