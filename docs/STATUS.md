# 瀹炵幇鐘舵€?(STATUS)

> 鏇存柊: 2026-12-07 路 閲岀▼纰戯細**M0 楠ㄦ灦 / M1 duration / S5 LYNXNet2 / M2 acoustic 瀹屾垚**

## 宸插畬鎴?
### M0: 宸ョ▼楠ㄦ灦
- `CMakeLists.txt` + `cmake/Dependencies.cmake`锛欳++17锛孧SVC(VS2019) 鏋勫缓閫氳繃锛涢摼鎺ユ湰鍦板凡缂栬瘧鐨?  ggml锛坙lama.cpp @ `f0c41e0` + gsv.cpp 334KB patch锛夌殑 `ggml-base/cpu/vulkan/ggml` Release 搴擄紝
  鏋勫缓鍚庤嚜鍔ㄦ嫹璐?DLL銆?- `include/diffsinger/diffsinger.h`锛欳 ABI v0.1锛坋ngine create/destroy銆乨uration銆乤coustic銆?  閿欒涓层€佺増鏈級銆?- `src/common/log.*`銆乣src/core/backend.*`锛圕PU threadpool / Vulkan 閫夋嫨锛夈€?  `src/core/module_file.*`锛圙GUF no_alloc 璇诲彇 鈫?`ggml_backend_alloc_ctx_tensors` 鈫?`tensor_set`锛夈€?  `src/core/config.*`锛坄model_config.json` 瑙ｆ瀽锛夈€?- `src/api/cli_main.cpp`锛歚inspect | duration | acoustic | bench`銆?- `src/engine/engine.*`锛氬紩鎿庤閰嶏紙duration/acoustic 妯″潡鍙€夊姞杞斤級+ C ABI 瀹炵幇銆?- `tools/convert_modules.py`锛歞uration/variance/acoustic checkpoint 鈫?妯″潡鍖?GGUF锛團FN Conv1d k3 涓?  娣卞害鍗风Н鏍告媶 tap锛涢粯璁?f32锛屽彲閫?`--dtype f16w`锛夈€?
### M1 duration 闃舵 (S1+S2)
- `src/models/duration.*`锛氳瘝绾?fs2 encoder锛圧oPE-NEOX銆並V mask銆乧onv-tap FFN锛? attention
  duration predictor锛埪? 婊戠獥鐩稿浣嶇疆 bias锛? host 璇嶇骇 log-softmax 脳 word_budget + 鏁存暟鍖栥€?- 瀵规媿锛圤NNX `1115_duration`锛夛細`ph_dur` max_abs **8.58e-06**锛涙暣鏁板抚 **60/60 瀹屽叏涓€鑷?*銆?- CLI锛歚duration`锛汣PU ~25鈥?0 ms锛圱=60锛夈€?
### S5 LYNXNet2 鍘诲櫔楠ㄥ共
- `src/models/lynxnet2.*`锛歝onditioner cache Conv1d k1銆丼inusoidalPosEmb+MLP銆丼oftSignGLU/SwiGLU銆?  dwconv k31锛堣浆鎹㈡湡鎷?31 涓?`[C]` tap锛屽浘涓婇浂濉厖+骞崇Щ瑙嗗浘+骞挎挱涔樺姞锛夈€乫inal LN + output_projection銆?- 绾?torch 鍙傝€冨鎷嶏細acoustic 1024ch **4.27e-05**銆乸itch 512ch **8.58e-06**銆?  variance 384ch **5.25e-06**锛堝潎 PASS锛夈€?
### M2 acoustic 闃舵锛堝畬鎴愶級
- `src/models/acoustic.*`锛?  - **fs2 acoustic condition**锛歵xt/lang/dur embedding銆?脳encoder锛圧oPE锛夈€乵el2ph gather銆?    stretch-embed锛坔ost 姝ｅ鸡琛?1001 椤?+ MLP + gather锛夈€乭ost GRU锛坰tretch_embed_rnn锛夈€?    pitch / variance(breathiness/voicing/tension) / key_shift / speed / speaker embedding銆?  - **ConvNeXt aux decoder**锛歩nconv(k7) 鈫?6脳ConvNeXt锛坉wconv k7 taps+bias銆丩N eps=1e-6銆?    pwconv 512鈫?048鈫?12銆乬amma锛夆啋 outconv(k7) 鈫?`*6-6`銆?  - **rectified-flow 閲囨牱**锛歚t_start=max(1-depth, T_start)`銆乣x=t_start*aux_norm+(1-t_start)*noise`銆?    `dt=(1-t_start)/steps`銆?0脳Euler `x += velocity_fn(x, t*1000, cond)*dt`銆佸弽褰掍竴鍖栥€?  - dense conv1d 鐢ㄩ€?tap `mul_mat`锛團32 绮剧‘锛屾浛浠?im2col锛涘悓鏃朵慨鎺?F16 im2col 绮惧害鎹熷け锛夈€?- 瀵规媿锛圤NNX 鍥炬墜鏈鍑虹‘瀹氭€т腑闂撮噺锛涘弬鑰?mel 鐢?ONNX condition/aux + torch LYNXNet2 鐢熸垚锛夛細
  - condition **1.79e-06**銆乤ux_mel **7.6e-06 / 8.6e-06**銆佹渶缁?mel **8.44e-05 / 8.58e-05**
    锛堜袱涓敤渚?T=120銆乀=200 鍧?PASS锛夈€?- 寮曟搸/CLI 宸叉帴鍏ワ細`ds_run_acoustic()`锛堟敮鎸佸閮?noise 鎴?seed 纭畾鎬у櫔澹帮級+
  `diffsinger-cli acoustic`锛汣LI 杈撳嚭 mel 涓庡弬鑰冧竴鑷达紙max 8.44e-05锛夈€?- 鎬ц兘锛圕PU锛孯yzen 绫?8/16 绾跨▼锛?20 甯?20 姝ワ級锛?*2.34鈥?.37 s @8t锛?.79 s @16t**锛?  鍥哄畾寮€閿€锛坈ondition+aux锛墌280 ms锛屾瘡姝?~96 ms銆侻4 闇€浼樺寲锛堢紦瀛樻瘡姝?graph/gallocr銆?  conditioner cache銆乂ulkan锛夈€?
### 鑷姩鍖栨祴璇?```
test_norm / test_transpose             # ggml 鍩烘湰绠楀瓙璇箟
test_duration                          # engine 鍐掔儫
test_lynxnet2                          # 涓夊楠ㄥ共瀵规媿
test_acoustic --model models/acoustic_ref --case testdata/acoustic0   # M2 瀵规媿
```
澶嶇幇鍛戒护瑙?`docs/README.md` 涓庡悇 `tools/make_*_case.py` 澶撮儴璇存槑銆?
## 鏈畬鎴?/ 涓嬩竴姝ワ紙鍧囪秴鍑?M2锛?
1. **variance / pitch 闃舵**锛圡1 鍓╀綑锛夛細pitch 棰勫鐞嗭紙melody encoder銆乥ase_pitch smooth銆?   delta_pitch_embed銆乺etake銆乵el2ph gather锛? DDIM/reflow 寰幆 + 鍚庡鐞嗭紱variance 棰勫鐞?3 鐗瑰緛/鍚庡鐞嗐€?   瀵规媿 `1115_variance.pitch.onnx` / `variance.onnx`銆?2. **绮惧害鍒囨崲**锛歠32 楠岃瘉璺緞 鈫?榛樿 `f16w` 鏉冮噸锛堥潪 vocoder锛夛紝閲嶈窇 duration/variance/acoustic 瀹瑰樊銆?3. **鎬ц兘 (M4)**锛歛coustic 褰撳墠 CPU 20 姝?2.35 s/120 甯э紝闇€閽堝 20 s 闊抽鍘嬪埌 鈮?8 s 鎬婚绠楋紱
   浼樺厛缂撳瓨 LYNXNet2 鐨?graph/gallocr銆乧onditioner cache銆乨wconv 铻嶅悎銆乂ulkan 鍚庣銆?4. **Vulkan 楠岃瘉**锛歚mul_mat` 闈炶繛缁緭鍏ャ€乨wconv 骞挎挱涔樺姞銆丟RU锛圚>128 闄愬埗闇€鍥為€€锛夈€乸ipeline cache銆?5. **cache-dit**锛堥粯璁ゅ叧闂紝鍙傛暟闇€閲嶆壂锛夈€乧ache 鍒嗗眰锛坵av/tensor cache 閿渶鍚?backend id锛夈€?6. **M3 vocoder**锛坢ini-NSF銆乻ubpixel M=3銆乫32 绾㈢嚎锛夈€?*M5 API/OpenUtau**銆?
## 鍏抽敭缁撹锛堝凡瀹炵幇楠岃瘉锛?- ggml 寮犻噺 `[ne0=閫氶亾, ne1=甯` 涓?numpy 鐨勬崲绠楋細`reshape(T,C)` 鍗冲緱 `[T,C]`锛沗[C,T]` 鐨?flat =
  `c + t*C`锛堜笌琛屼富搴?`[T,C]` 灞曞钩椤哄簭鐩稿悓锛屽彲鐩存帴 memcpy 瀵规媿锛夈€?- RoPE 闇€ 3-D `[head_dim,1,T]` + 缁濆 token 浣嶇疆锛沗GGML_ROPE_TYPE_NEOX` 瀵瑰簲 `interleaved=false`銆?- attention 鐨?value 杞疆鐢?`ggml_cont(ggml_transpose(v))`锛堝凡楠岃瘉锛夈€?- 瀵煎嚭鐨?`dur.onnx` 杈撳嚭宸插惈璇嶇骇 softmax脳budget锛沗acoustic.onnx` 鍐呭惈 If/Loop锛坰hallow reflow锛夛紝
  鍙敤 `depth`/`steps` 鍔ㄦ€佺瓑浠峰疄鐜般€?- `ggml_norm` 娌?ne0 褰掍竴鍖?= PyTorch LayerNorm(feature)锛沞ncoder LN eps=1e-12锛?  duration predictor 1e-5锛孋onvNeXt aux 1e-6銆?- 娣卞害鍗风Н/瀵嗛泦鍗风Н鐢ㄣ€岄€?tap 骞崇Щ瑙嗗浘銆嶅疄鐜版瘮 im2col 鏇寸簿纭紙F32锛変笖涓嶄緷璧栧悗绔?im2col 鏀寔銆?

### Pitch 阶段（完成）
- `src/models/variance_ling.*`：variance 模型的 phoneme 模式 linguistic encoder（txt/lang/ph_dur embed + 4×encoder + final LN）。
- `src/models/pitch.*`：
  - melody encoder（note_midi/128 ×(1-note_rest)、log1p(note_dur)、4 层 128 宽 encoder + out_proj→384）；
  - `mel2ph`/`mel2note`、`base_pitch`（frame MIDI + SinusoidalSmoothingConv1d k=5, replicate padding）；
  - retake embedding（`w=expr*retake`，`w*E1+(1-w)*E0`）、`delta_pitch_embed(delta/12)`、spk；
  - reflow：t_start=0、euler 20 步（noise→x，`x += v(x, t*1000, cond)*dt`），每步对非 retake 帧做
    inpaint rectify（`x = ref_norm*t_next + noise*(1-t_next)`），结束后非 retake 帧回填 `ref_delta`，
    clamp ±12 后加 `base_pitch`。
- 对拍（T=140，混合 retake / 全 retake / 全保留三种用例）：
  - `pitch_cond` **4.6e-05**、`base_pitch` **1.5e-05**；
  - 全 retake（纯生成，可对 ONNX）：`pitch_pred` **1.30e-04**；
  - 混合 retake：对 torch inpaint 参考 **1.30e-04**；非 retake 帧与旧 take 完全一致（误差 0）。
  - 说明：11-16 的 `pitch.onnx` **不含 retake inpaint 分支**（Loop body 只有 Euler），因此 keep 帧用
    按 deployment 源码实现的 torch 参考（`tools/ref_pitch_inpaint.py`）验证。
- 修复记录：reflow 中 `[R,T]` 通道优先索引（`t*R+r`，此前写成 `r*T+t`）、retake embedding 布局。
- 新增 `graph_common.h` 统一 graph helpers（acoustic 已迁移，回归通过）。

### Variance 阶段（完成）
- `src/models/variance.*`：variance 预处理（`mel2ph` gather + spk + `pitch_embed(pitch/12)` +
  3 路 `variance_embeds[v](value*scale) * (1-retake_f)` 求和，顺序 breathiness/voicing/tension）
  → 20 步 euler reflow（`x += v(x,t*1000,cond)*dt`，t_start=0）→ 每特征
  `mean_over_bins(x*d_f+m_f)` + clamp → **retake 混合**（retake=True 用预测值，False 保留输入旧值）。
- 对拍（T=140，ONNX 确定性噪声）：
  - `variance_cond` **2.9e-06**；
  - 全 retake（纯生成，可对 ONNX）：breathiness **3.8e-05** / voicing **6.1e-05** / tension **7.6e-06**；
  - 混合 retake：retake 帧与 ONNX 一致（≤8.4e-05），非 retake 帧与输入旧值**完全一致**（0）。
- 修复记录：denorm 聚合的 `[F*R,T]` 通道优先索引、config 解析（variance_prediction_list /
  ranges / clamp / pitch 参数）。
- 测试：`tools/make_variance_case.py`（--retake all|mixed|none）、`test_variance`。

## Retake 机制实现要点（pitch & variance）
- **pitch**：`retake=True` 帧由模型重新生成；`False` 帧走 inpaint：每步 Euler 后
  `x = ref_norm*t_next + noise*(1-t_next)`，末步回填 `ref_delta = pitch - base_pitch`，
  最终 `clamp(±12)+base_pitch`。`expr` 参与 retake embedding 混合（`w=expr*retake`）。
  注意：官方 11-16 `pitch.onnx` **不含** inpaint 分支，keep 帧需用按 deployment 源码实现的
  torch 参考（`tools/ref_pitch_inpaint.py`）验证。
- **variance**：`retake=True` 帧把该特征 embedding 置零后重算；`False` 帧输出直接保留输入值
  （ONNX 图内不做输出混合，混合由消费端/引擎完成）。

### 引擎 / C ABI / CLI 集成（pitch & variance）
- `Engine` 现在按 model 目录内容加载模块：`linguistic.dur.gguf`（duration）、`linguistic.var.gguf`
  （variance linguistic，pitch/variance 共用）、`pitch.gguf`、`variance.gguf`、`acoustic.gguf`；
  pitch/variance 自动先跑 variance linguistic encoder。
- 新增 C ABI：
  - `ds_run_pitch()` / `ds_pitch_result_free()`：输出 `pitch_pred[T]`、`base_pitch[T]`；
  - `ds_run_variance()` / `ds_variance_result_free()`：输出 `values[F*T]`（通道优先，retake=True 预测、
    False 保留输入值）；两者都支持显式 `noise` 或 `seed` 确定性噪声（xorshift128++Box-Muller）。
- CLI：`diffsinger-cli pitch --model <dir> --input <pitch_case.bin> --out <pred.bin> [--seed S] [--iters N]`
  与 `diffsinger-cli variance ... --out <values.bin>`；输入为 `tools/make_*_case.py` 生成的 case
  （含 noise），输出与测试同一张量布局。
- 验证：
  - `tests/test_engine_abi.cpp`：ABI 外部 noise 与参考一致（pitch 1.3e-04、variance retake ≤8.4e-05、
    keep 帧误差 0），seed 噪声同 seed 两次调用逐字节一致；
  - CLI 输出与参考一致（pitch 1.30e-04 / variance 全 retake 与混合均 PASS）；
  - 回归：duration / acoustic / pitch×3 / variance×2 / engine ABI 全 PASS。
- 性能（CPU 8 线程，140 帧）：pitch ≈ 0.70 s（20 步 512ch）、variance ≈ 0.49 s（20 步 384ch×3 特征），
  后续 M4 与 acoustic 一起做每步 graph/gallocr 复用优化。

### M4 性能（进行中）
- LYNXNet2 增加 **按 T 缓存的 graph/gallocr**（避免每步重建 context/graph/分配 256MB arena）；
  pitch / variance / acoustic 三处 diffusion 共用同一实现，对拍回归全部保持 PASS。
- 实测（CPU 8 线程 vs Vulkan RTX2070，取 best of 3–5，已剔除首轮 pipeline 编译）：
  | 阶段 | 帧数/步数 | CPU | Vulkan | 加速 |
  |---|---|---|---|---|
  | acoustic | 120 / 20 | 2485 ms | **286 ms** | 8.7× |
  | variance | 140 / 20 | 530 ms | **79 ms** | 6.7× |
  | pitch | 140 / 20 | 854 ms | **85 ms** | 10× |
  首次调用 Vulkan init ~1.1–1.4 s（设备初始化 + shader/pipeline 编译，进程级一次性）。
- Vulkan 精度（同一 noise 对参考）：
  - acoustic mel max **0.0425**（`GGML_VK_DISABLE_F16=1` 后 **0.0109**）；
  - pitch max **0.0089**；variance max **0.148**（breathiness/voicing 量程 76，约 0.2%，关闭 f16 几乎不变）。
  - 结论：在正式采用 Vulkan 前需做精度收敛（优先检查 Vulkan 端激活/归一化是否走 f16、以及 F32 matmul 精度开关），
    或按 P1 策略对精度敏感阶段保留 CPU/f32。
- 下一步（M4 剩余）：
  1. 生成大 T（~600–1722 帧）用例测缩放，核对 20 s 音频 Vulkan e2e ≤2.0 s 目标；
  2. 减少每步 host 往返（把 20 步采样放进一次图提交 / 或减少 graph_compute 次数）；
  3. Vulkan 精度收敛（DISABLE_COOPMAT2 / F32 matmul prec / 关键算子回退）与精度-性能曲线；
  4. cache-dit（默认关，需重扫参数）与 conditioner cache 复用；
  5. 端到端入口（duration→variance→acoustic，pitch 仅显示）与整体 bench；vocoder 仍属 M3，尚未实现。

### M4 性能（第 2 轮：缩放与 f16 权重结论）
- 大 T 缩放实测（acoustic，20 步，best of 2–3）：
  | 帧数 | CPU 8t | Vulkan 2070 |
  |---|---|---|
  | 120 | 2485 ms | 286 ms |
  | 600 | 11489 ms | 1113 ms |
  按线性外推 20 s 音频（≈1722 帧）：Vulkan ≈3.2 s、CPU ≈33 s，**均未达 M4 目标**
  （Vulkan e2e ≤2.0 s、CPU ≤18 s）。说明当前瓶颈不是图重建（已缓存）而是每步计算/提交方式。
- **f16 权重模型**（`--dtype f16w`，acoustic 277→161 MB）：Vulkan 几乎无提速（120f 286→281 ms、
  600f 1113→1104 ms），CPU 反而略慢（2485→2539 ms）。原因推测：激活仍为 F32，Vulkan matmul
  未走 f16 计算路径 / f16→f32 转换开销抵消收益。结论：f16w 作为分发体积优化可保留，但不是 M4 提速手段。
- 精度（Vulkan，f32 权重）：acoustic mel 0.0425（关 f16 后 0.0109）、pitch 0.0089、
  variance ≈0.148（量程 76 的 0.2%）；f16 权重未进一步测（先解决速度与精度收敛路径）。
- M4 下一轮优先项：
  1. 每步计算效率：检查 Vulkan 实际走的 matmul shader（coopmat2/非 coopmat、f32/f16 accumulate），
     对比 `GGML_VK_DISABLE_COOPMAT2`、`ggml_prec_set_acc(F32)` 等开关的精度/性能；
  2. 把 20 步采样从“每步一次 graph_compute + host 往返”改为更少提交（单图循环或批量提交），
     消除每步提交/同步开销（大 T 下 55 ms/step 与理论 ~5 ms/step 差距巨大）；
  3. 算法加速：cache-dit（默认关、需重扫阈值/步数）、减少有效步数而不损质量；
  4. CPU 路径：多线程扩展性、f32 matmul 调用开销、与 ggml 线程池 numactl/pinning 试验；
  5. 补 M3 vocoder 后做真正的 20 s e2e 验收（当前 target 只能在 acoustic 单阶段上评估）。

### M4 第 3 轮：定位并修复 acoustic condition 瓶颈（host GRU）
- 用 `DS_TIMING=1` 拆分 acoustic 内部耗时（600 帧）：condition **812–927 ms**、aux 27–54 ms、
  diffusion 每步 ~19 ms（Vulkan）——condition 里的 **host GRU（stretch_embed_rnn）** 是主瓶颈。
- 修复：`host_gru` 改为**多线程（最多 8 线程，spin barrier，按输出通道切分、双 barrier 保证 h 读写安全）**，
  单线程路径保留（nthreads<=1）。数值不变。
- 效果（acoustic，600 帧 / 20 步）：
  | 后端 | 优化前 | 优化后 |
  |---|---|---|
  | Vulkan best | 1113 ms | **434 ms** |
  | CPU 8t best | 11489 ms | **10560 ms** |
  condition 部分 Vulkan warm 114 ms / CPU 191 ms；aux Vulkan 17 ms / CPU 251 ms。
- 回归：`test_acoustic`（mel 8.44e-05）、`test_engine_abi` 均 PASS；VK vs CPU mel 差 0.041（Vulkan 数值精度，未变）。
- 现状与 M4 目标：VK acoustic 600 帧已从 1.11 s 降到 0.43 s；按 1722 帧外推 acoustic ≈1.5 s（仍含
  diffusion 每步 FP32 shader 成本），CPU ≈30 s（目标 18 s）。剩余重点：CPU diffusion 计算效率（每步 ~540 ms）、
  Vulkan matmul 精度/性能（f16 激活或 F32 accumulate 策略）、cache-dit、以及 M3 声码器后才可做真正 20 s e2e 验收。

### M4 第 4 轮：cache-dit 实现与 CPU 线程/精度开关实测
- **cache-dit**（`acoustic.cache_dit` + 环境变量 `DS_CACHE_DIT="fn[,warmup]"`）：每 fn 步重算一次
  velocity，中间步复用；默认 **enable=false**（关闭时与全步采样逐位一致，对拍 PASS）。
  实测（acoustic 600 帧 / 20 步、同一 noise，与全步采样比较）：
  | 配置 | CPU 8t | Vulkan best | mel 偏差 max / mean |
  |---|---|---|---|
  | 全步 | 10560 ms | 434 ms | — |
  | fn=2 | 5379 ms | 262 ms | 0.321 / 0.044 |
  | fn=3 | 3912 ms | 226 ms | 0.431 / 0.061 |
  | fn=4 | 2979 ms | 177 ms | 0.876 / 0.121 |
  （mel 量程约 [-11.2, 2.8]）→ fn=2 可作为“快速预览”档，默认仍用全步；参数需按质量要求再扫。
- **CPU 线程扩展性**：600 帧/20 步 8t 10560 ms → 16t **7621 ms** → 32t 7517 ms（16t 后饱和）。
- **Vulkan coopmat2**：`GGML_VK_DISABLE_COOPMAT2=1` 时 600 帧 467 ms（基线 434 ms），说明当前
  F32 路径基本不走 coopmat2；tensor-core 提速需要 f16 激活路径（P2，尚未实现）。
- 按 1722 帧外推（acoustic 单阶段）：Vulkan 全步 ≈1.25 s、fn=2 ≈0.75 s；CPU 全步 ≈22 s（16t）、
  fn=2 ≈15.4 s。含 variance/vocoder 的 20 s e2e 仍需 M3 声码器后才能最终验收。

### M4 第 5 轮：端到端 render 路径 + ONNX DML/CPU 对照
- 新增 `Engine::render_mel` / `ds_run_render` / `diffsinger-cli render`：duration→variance→acoustic
  一次调用出 mel（pitch 不在该链路），stride/预算由调用方给，duration 帧数与预算不一致时对 f0 线性重采样
  （已知问题：e2e_386 上 357 vs 386，待查 duration 预算约束）。
- 端到端对照（best-of-N，同 case 同 f0；详见 [docs/PERF.md](PERF.md)）：

  | case | 帧数(T) | ours CPU16 | ours Vulkan | VK + cache-dit fn2 | ONNX DML | ONNX CPU |
  |---|---|---|---|---|---|---|
  | e2e_386 | 357 | 5233 ms | 336 ms | — | 394 ms | 2965 ms |
  | e2e_600 | 600 | 8549 ms | 519 ms | — | 3000 ms | 4502 ms |
  | e2e_1722 | 1554 | 21266 ms | 1213 ms | 846 ms | 4577 ms | 11083 ms |

- 结论：Vulkan 在大 case 上快于 ONNX DML（3.8×，cache-dit 5.4×）；DML 在 357→600 帧出现断崖
  （疑 CPU fallback，需 ORT profiling 确认）；CPU 路径（ggml）比 ONNX CPU EP(MLAS) 慢约 1.9×，
  是 M4 CPU ≤18 s 的主要差距。
- 新增工具：`tools/bench_onnx_dml.py`（同一 render case 上跑 ONNX DML/CPU EP 端到端 bench）。

### M4 第 6 轮：render 帧数修正 + 复测（含 ONNX DML 对照）
- 修复 `tools/make_render_case.py` 的 `spread()`：余数直接加到末元素会产出负数 word_div，
  导致 duration 覆盖不全（357 vs 386 帧）。修正后 render 帧数与预算一致（386/600/1722）。
- 复测（同 case、best-of-N，详见 [docs/PERF.md](PERF.md)）：

  | case | 帧数 | ours CPU16 | ours Vulkan | VK + cache-dit fn2 | ONNX DML | ONNX CPU |
  |---|---|---|---|---|---|---|
  | e2e_386 | 386 | 6205 ms | 363 ms | — | 416 ms | 3125 ms |
  | e2e_600 | 600 | 8573 ms | 504 ms | — | 2985 ms | 4517 ms |
  | e2e_1722 | 1722 | 23649 ms | 1329 ms | 913 ms | 4671 ms | 12466 ms |

- 结论：Vulkan 20 s 音频 1329 ms（cache-dit 913 ms）→ 已进入 e2e 2000/1200 ms 目标区间（未含 vocoder）；
  DML 在 386→600 帧出现断崖（疑 CPU fallback，待 profiling）；CPU 路径比 ONNX CPU EP 慢约 1.9×。

### M4 第 7 轮：CPU 缩放/缓存档达标与 ONNX DML 图分析
- CPU（1722 帧，20 步）：8t 34.2 s、16t 23.7 s、32t 22.6 s；**CPU + cache-dit fn=2 = 14.0 s**（≤18 s 目标，
  快速档达成），全步 23.7 s 仍超目标。
- ONNX acoustic 图 profiling：104 个 CPUEP 节点（Loop/控制流）+ 6366 DML 节点；DML 断崖（386→600 帧
  0.25→1.87 s）与 shape/分区敏感性相关，需 DML 调试日志定位；保留 CPU EP 对照口径。新增
  `tools/profile_onnx_dml.py`。

### M4 第 8 轮：Vulkan 精度开关实验
- 新增 `DS_VK_F32_MM`（strict F32 matmul 诊断开关）；组合实验：acoustic mel 0.0425 → 0.0204（strict）→
  **0.0109**（`GGML_VK_DISABLE_F16=1`，性能不降：120 帧/20 步 best 137–140 ms）；variance 0.148 对两个
  开关均不敏感（激活/预处理算子精度问题），pitch 0.0089 → 0.0061（strict）。
- LynxNet2 中间量 dump：误差在 x_cond/x_inproj 即出现（0.05–0.08）并随 block 累积，确认是 Vulkan
  算子精度而非采样逻辑；CPU 路径仍与参考一致。

### M4 第 9 轮：Vulkan 精度定位结论 + cache-dit 档位定稿
- `DS_VAR_DUMP` 对照：var_cond 差异仅 0.006（0.65%），主要偏差在 velocity 内部；逐层相对误差
  0.2–0.9%（x_inproj 0.53%、block5 0.73%、x_norm 1.45%）→ 属 fp16 级运算精度，非单一算子问题；
  acoustic 用 `GGML_VK_DISABLE_F16=1`（mel 0.011，性能不降），variance/pitch Vulkan 残余 ~0.2% 按
  “f32 红线仅 vocoder”策略接受，精确保真走 CPU。
- cache-dit 档位定稿：全步（默认质量档）/ fn=2（快速档：VK 913 ms、CPU 14.0 s，mel 偏差 0.32）、
  fn=4（极速档：VK ~0.7 s、CPU ~10 s，偏差 0.88）；默认仍关闭，感知扫描待 M3。

### M4 第 10 轮：自适应 cache-dit —— CPU ≤18 s 达成
- 实现 threshold 自适应复用（相对 L2 变化 ≥ thr 或 fn 上限时刷新），env：`DS_CACHE_DIT="fn[,warmup]"`
  + `DS_CACHE_DIT_THR=thr`；默认关闭、默认 thr=0，全步路径逐位不变（`test_acoustic` PASS）。
- 1722 帧：全步 CPU16 23.7 s → **thr=0.08 时 17.76 s（≤18 s 目标达成）**，mel 偏差 max 0.225 / mean 0.033
  （优于固定 fn=2 的 0.32/0.044）；thr=0.10 为 13.84 s（偏差 0.346）。Vulkan thr=0.10 e2e ≈0.9–1.0 s。
- M4 指标现状：Vulkan 全步 1329 ms ✓、Vulkan cache-dit ≤1.2 s ✓、CPU 全步 23.7 s ✗ / 自适应缓存档 17.76 s ✓；
  精度口径定稿；剩含 vocoder 的最终 e2e（M3）。

### M4 第 11 轮：vocoder 参考基线（M3 起步）
- 导出 PC-NSF-HiFiGAN ONNX（TorchScript 导出，`dynamo=False`；`tools/export_vocoder_onnx.py`）并
  实测 20 s mel：DML **273 ms**、CPU EP 4811 ms；含 vocoder 的 ONNX 参考 e2e：DML ≈4.94 s、CPU ≈17.28 s。
- 对本引擎的预算：Vulkan mel 1329/913 ms + vocoder 若 ≤500 ms → ≈1.4–1.8 s（可达 M4 目标）；
  CPU 侧仍需 vocoder 更快或进一步压缩 mel 阶段（当前 17.76 s 缓存档 + 4.8 s ≈ 22.6 s）。
- 下一步（M3）：`tools/convert_vocoder.py` + ggml PC-NSF-HiFiGAN 实现与逐层对拍。

### M3 起步：PC-NSF-HiFiGAN ggml 移植（进行中）
- `tools/convert_vocoder.py`：从参考 ckpt 构建 Generator、去除 weight_norm、按 ggml 约定导出
  `vocoder.gguf`（Conv1d [Cout,Cin,K]→[K,Cin,Cout]，ConvTranspose1d [Cin,Cout,K]→[K,Cout,Cin]）+
  `vocoder_config.json`（196 tensors / 98 convs）。
- `tools/make_vocoder_case.py`：生成 mel/f0 输入与 torch 参考波形（T=32 → 16384 samples，peak 0.153）。
- `src/models/vocoder.{h,cpp}`：host 端 fastsinegen（mini_nsf 相位累加）+ conv_pre/ups/resblocks/
  source_conv/conv_post/leaky_relu/tanh 的 ggml 图；`tests/test_vocoder` 对拍入口已加。
- 当前阻塞：ggml_conv_transpose_1d_ext 在构建图时触发 `ggml_im2col` 断言
  （"b too small compared to a"），需要核对 transposed-conv 的 kernel/data 形状约定（或用
  零插值 + 翻转核 conv 的等价实现）。下一步修复后跑通 wav 对拍，再接入 render 输出音频与 e2e 验收。

### M3 进展（第 13 轮）：vocoder 图跑通，wav 对拍仍 FAIL
- 修复 GGUF 布局约定：gguf-py 写入时维度反转，因此 Conv1d/ConvTranspose1d 权重直接存 torch 布局
  （numpy [Cout,Cin,K] → ggml ne=[K,Cin,Cout]；转置卷积 [Cin,Cout,K] → ne=[K,Cout,Cin]）。
- 允许 `ggml_conv_1d(a,b,s,p,d)` 直接带 dilation（resblock 的 (1,3,5)），移除“未实现”分支。
- 现在 vocoder 全图可执行（source→conv_pre→5×(ups+resblocks)→conv_post→tanh，T=32 → 16384 samples），
  但与 torch 参考波形仍有偏差：**max_abs 0.2197 / mean_abs 0.0369（峰值 0.153）**。
- 下一步调试（逐层）：给 conv_pre / ups / 每个 resblock / conv_post 加 dump，与 torch 中间量逐个比对，
  重点怀疑 transposed conv 的 padding/核翻转语义与 source 相位；定位后再调 f16 精度与性能。

### M3 调试（第 14 轮）：逐层 dump 定位到 conv_pre
- `make_vocoder_case.py` 现输出各阶段 torch 参考（source/conv_pre/up0..4/res0..4/conv_post）；
  `vocoder.cpp` 通过 `DS_VOCODER_DUMP` 用 `g_run_graph` 的 dumps 参数输出同名中间量（修复了此前
  “g_run_graph 已释放 gallocr 后再读 dump 导致访问违例”的崩溃）。
- 对比结果：**conv_pre 即已偏离**（max 1.20 / mean 0.172，refmax 10.8），后续层继续放大；f16 与 f32
  权重误差完全一致 → 不是精度问题。conv_pre 误差结构：每通道相关系数均值仅 0.34，但通道求和相关 0.92
  → 典型“通道/核展平顺序不一致”而非整体布局错误。
- 下一步：核对 `ggml_conv_1d` 的 kernel 展平顺序（a reshape 为 [K*IC, OC]）与 `ggml_im2col` 的
  [IC*K] 行布局是否一致（疑本 fork im2col 采用 IC 优先），可用 K=1 卷积或 1×1 kernel 单点验证；
  确认后调整权重导出 layout 或改用显式 im2col + mul_mat。

### M3 vocoder（第 15 轮）：接通并对拍通过
- 关键修复：mel 输入布局（调用方 [T,C] 行主序 → ggml ne0-fastest 需要 [C,T] 转置）；
  conv 使用 **F32 im2col**（`ggml_im2col_fast_1d` + 显式 reshape/mul_mat），对拍 torch 波形
  **max 9.2e-7**；vocoder 已接入 Engine / ds_run_vocoder / CLI `vocoder` 命令（带 f0）。
- 实测 20 s：vocoder Vulkan 694 ms、CPU16 12730 ms；含 vocoder e2e：Vulkan 全步 2022 ms /
  cache-dit 1606 ms；CPU 36.4 s / 30.5 s。
- 结论：M4 Vulkan e2e（cache-dit 档）已达标；全步差 1%；CPU 侧 vocoder 成新瓶颈（需 f16 im2col 或
  专用 kernel/GPU 分流）。

### M4 第 16 轮：vocoder 两档 + 最终 e2e 结论
- `DS_VOCODER_IM2COL=f16` 快档：Vulkan vocoder 694→**542 ms**，与 F32 严格档波形差仅 5.8e-5；
  CPU 上快档反而更慢（17.8 s）。
- e2e（1722 帧含 vocoder）：Vulkan 全步+快档 **1871–1973 ms → 达标 ≤2.0 s**；cache-dit 档 1366–1455 ms
  （stretch ≤1.2 s 未达）；CPU 36.4 s / 30.5 s（≤18 s 未达，vocoder 12.7 s 为主因）。
- M4 结论：Vulkan 主目标达成；cache-dit stretch 与 CPU 目标未达，瓶颈在 vocoder 的 CPU 卷积与
  mel 阶段剩余开销。M4 待收尾项：CPU vocoder 专用 kernel / GPU 分流；其余（Vulkan/精度/对照表）已完成。

### M4 第 17 轮：f16 权重 vocoder 结论（CPU/Vulkan 均不可用）
- f16w 权重（98 convs）实测：CPU16 快档 **18233 ms**（比 f32 12730 ms 更慢，f16 转换开销）；
  Vulkan 直接触发 ggml-vulkan 断言 `src0->type == GGML_TYPE_F32`（该图有 op 不支持 f16 权重）。
- 结论：vocoder 保持 **f32 权重 + 可选 f16 im2col 快档**；CPU 侧需要专用 1D 卷积 kernel（或 GPU 分流）
  才能压到目标，属于 M4 剩余工程项，不是配置即可解决的。
- 现状（含 vocoder，1722 帧）：Vulkan 全步+快档 1871–1973 ms ✓；CPU 30.5–36.4 s ✗。

### 第 19 轮：Vulkan 加速复盘与新优化
- 新落地：Engine 惰性模块加载（render init 1.75→0.87 s，vocoder init 1.6→0.9 s）；Vulkan 自动使用
  vocoder 快档 F16 im2col（689→548 ms）；host GRU 线程上限 8→16（condition 292→185 ms）；
  variance 阶段增加 `DS_TIMING` 拆分（preprocess 8 ms / reflow 270 ms）。
- 诊断结论：Vulkan 的 matmul 实际上已按 F16 计算（f16 权重/强转激活均不改变输出，也无线程核加速）；
  帧数对齐（1664 vs 1722）无断崖；dwconv 31 taps 的访存是 GPU 侧主要开销之一，但单算子 im2col 版本
  （conv_1d_dw）因 F16 im2col 精度对拍失败，已回退（仅记录实验）。
- 实测（1722 帧，best-of-3）：render 全步 **1247 ms**、cache-dit fn=2 **886 ms**、vocoder **548 ms**
  → e2e ≈ **1795 ms**（达标），cache-dit ≈1434 ms。
- 加速清单与所有被否决实验见 docs/PERF.md 顶部新章节。

### 第 20 轮：算子融合（LynxNet2 / fs2 encoder）
- 已落地：LN affine 融合（encoders + LYNXNet2，3 op→1 pass）、attention softmax 融合（3 op→2 op/head）；
  QKV 早已是单 matmul。对拍全绿（acoustic 8.77e-5、duration/pitch/variance/ABI PASS）。
- 否决并回退：dwconv 单算子（VK 更慢且精度差）、FFN scale 折权 + add_act（路径不一致、收益小）、
  SoftSignGLU（ggml 无对应融合 op）；mix_ln/adaLN 本 checkpoint `use_mix_ln: false`，未启用。
- 发现 CPU vocoder 提速路径：gsv.cpp patch 的 CPU-only `ggml_conv_direct_1d(_fused)` +
  `ggml_add_leaky_relu`（无 im2col）可用于替换 vocoder 卷积，下一步实现。
### 第 21 轮：gsv fused-conv / flash-attn / mix-ln 调查
- 确认 gsv.cpp 的 Vulkan HiFiGAN 使用 `ggml_conv_direct_1d_fused`（CONV_DIRECT_1D 有 Vulkan kernel，
  融合 bias/leaky/residual、无 im2col）+ subpixel 上采样；我们实测切换后对拍一致但无速度收益，已回退。
- flash-attn：fork 支持 `ggml_flash_attn_ext`（含 Vulkan），但当前 encoder 规模小，切过去需布局拷贝，
  预计收益为负，暂不实现。
- mix-ln/adaLN：参考的 1225_lianyu.onnx 是纯 acoustic 图、无 mix/ada 节点；本 checkpoint use_mix_ln=false，
  需换启用 mix_ln 的模型/ONNX 才能对拍实现。
### 第 22 轮：mix-ln ONNX 结构确认 / 后续动作
- 确认 yousa 1225_lianyu.onnx 的 mix-ln 结构：spk_embed 为 mel 级 [1,T_mel,384]，
  uniform_attention_pooling 得到 phoneme 级；mix_ln_layer=[0,2]，layer_norm1/2 为动态 affine LN
  （affine 384→768，Split 成 betas/gammas，y = gamma*LN(x)+beta）。
- 待办：① flash-attn（+RoPE 融合命中检查）A/B 实测；② gsv 式 vocoder 全链路（subpixel+全融合）
  重写并对标 DML；③ Vulkan GRU shader 扩到 H=384（改造并重建 llama.cpp 后 A/B）。
### 第 23 轮：vocoder 全链路 gsv 化（subpixel + 全融合 direct conv）
- 转换器新增 sub-pixel 上采样权重打包（相位主序 [3, Cin, Cout*stride] + 平铺 bias）；
- vocoder 图重写：conv_pre（融合 leaky）、每级 upsub（融合输入 leaky/scale）、resblock 每对 conv 仅 2 op
  （输入/输出 leaky、bias、残差全融合）、conv_post（融合 leaky/scale/tanh epilogue）；
- 对拍 max 9.5e-07 PASS；CPU16 12.76 s → **6.61 s**；Vulkan 548 → **340–460 ms**（DML 273 ms，差距来自
  DML f16 tensor core vs 本 fork CONV_DIRECT_1D 仅 f32 shader）；含 vocoder e2e：VK ≈1.6–2.1 s、cache-dit ≈1.2–1.5 s。
- 后续：CONV_DIRECT_1D f16 shader（需重建 vendor）、flash-attn 实测、Vulkan GRU H=384。
