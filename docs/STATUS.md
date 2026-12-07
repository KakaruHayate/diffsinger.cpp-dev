# 实现状态 (STATUS)

> 更新: 2026-12-07 · 对应里程碑 M0 / M1(进行中)

## 已完成

### M0: 工程骨架
- `CMakeLists.txt` + `cmake/Dependencies.cmake`: C++17，MSVC(VS2019) 构建通过；
  链接本地已编译的 ggml（llama.cpp @ `f0c41e0` + gsv.cpp 334KB patch）：
  `ggml-base/cpu/vulkan/ggml` 的 Release 导入库，构建后自动拷贝 DLL。
- `include/diffsinger/diffsinger.h`: C ABI v0.1（engine create/destroy、duration 请求/结果、错误串），
  后续 variance/acoustic/vocoder 按同样风格追加。
- `src/common/log.*`: 线程局部最近错误 + 日志级别。
- `src/core/backend.*`: `ggml_backend_load_all()` 后按类型选择 CPU / Vulkan；
  CPU 侧自带 threadpool（microsoft STL, 默认 16/0=自动）。
- `src/core/module_file.*`: GGUF `no_alloc` 读取 → `ggml_backend_alloc_ctx_tensors` →
  `ggml_backend_tensor_set` 上传，张量按名字索引。
- `src/core/config.*`: 解析 `model_config.json`（arch / duration / flags / mel ...）。
- `src/api/cli_main.cpp`: `diffsinger-cli inspect | duration | bench`。
- `src/engine/engine.*`: 引擎装配 + C ABI 实现。
- `tools/convert_modules.py`: duration / variance / acoustic 三个 checkpoint → 模块化 GGUF
  （FFN Conv1d k3 拆成逐 tap 的 `mul_mat` 权重；默认 f32，可选 `--dtype f16w`）。

### M1 第一部分: duration 阶段 (S1 + S2)
- `src/models/duration.*`: 完整计算图
  - 词级 linguistic encoder：`txt/onset/word_dur/lang` embedding、4×Transformer 层
    （RoPE-NEOX θ=1000、KV mask、Conv1d-FFN 拆 tap + GELU-erf）、final LN。
  - attention duration predictor（`dur_type=rel`）：in_proj、word 位置正/反向 embedding、
    4×滑窗(±8) attention block（host 侧预生成每头 [T,T] 相对位置 bias，窗口外 -1e4）、
    out_norm + out_proj。
  - host 侧：从 `word_div` 生成 `ph2word`/onset/word_dur，词内 log-softmax × `word_budget`，
    cumsum → round-half-even → diff 得到整数帧。
- 对齐结果（ONNX 参考，`T=60, W=20`）：
  - `ph_dur`: max_abs **8.58e-06**，corr 1.000000
  - 整数帧: **60/60 完全一致**（总帧 386）
  - CPU 单次 duration 计算 ~25–30 ms（含 host 预处理；不含 0.7 s 模型加载/后端枚举）
- 复现：
  ```
  python tools/convert_modules.py --kind duration --ckpt <ckpt> --config <config.yaml> --out models/duration_ref
  python tools/make_duration_case.py --artifacts <artifacts/1115_duration> --out testdata/case0
  build/Release/diffsinger-cli.exe duration --model models/duration_ref --input testdata/case0/case.bin \
      --out testdata/case0/out.bin --backend cpu
  python tools/check_duration.py --ref testdata/case0 --out testdata/case0/out.bin
  ```
- 调试辅助：`DS_DUMP_ENCODER` / `DS_DUMP_STAGES` / `DS_DUMP_LOGITS` 环境变量可导出中间张量
  （布局约定：GGUF/ggml 张量按 `[ne0, ne1]` 存储，numpy 用 `reshape(T, C)`）。

### 模块化 GGUF 打包 (已验证可转换)
| 模型 | 文件 | 张量数 | 大小 (f32) |
|---|---|---|---|
| duration | linguistic.dur.gguf | 56 | 47.6 MB |
| duration | dur.gguf | 54 | 13.3 MB |
| variance | linguistic.var.gguf | 54 | 47.5 MB |
| variance | pitch.gguf | 131 | 46.9 MB |
| variance | variance.gguf | 81 | 23.7 MB |
| acoustic | acoustic.gguf | 205 | 276.8 MB |

### S5 基础块: LYNXNet2 去噪骨干 (完成)
- `src/models/lynxnet2.*`: 按 `modules/backbones/lynxnet2.py` 实现，参数化（in_dims/n_feats/
  num_channels/num_layers/kernel/expansion/hidden/glu/conditioner_cache），供 pitch、variance、
  acoustic 三处 diffusion 复用。
  - depthwise conv1d k=31：转换期把 `[K,1,C]` 核拆成 31 个 `[C]` tap（避免依赖
    `ggml_conv_2d_dw` 的 im2col 布局），图上用「零填充 + 平移视图 + 逐 tap 广播乘加」实现；
    **不要忘记 conv bias**（首次对拍失败即此）。
  - 其它：`SinusoidalPosEmb`(host 计算) + 2 层 MLP(GELU)、conditioner cache 的 Conv1d k1
    （`[1,H,C]` reshape 成 `[H,C]` 后 `mul_mat`）、SoftSignGLU/SwiGLU、LN(eps=1e-5)、
    final norm + output_projection。
- 对拍（纯 torch 参考，直接从 ckpt 权重构建，见 `tools/make_lynxnet2_case.py`）：

| 配置 | 张量 | max_abs_diff | 结果 |
|---|---|---|---|
| acoustic `diffusion.velocity_fn` | 128→1024ch, 6 层, T=40 | **4.27e-05** | PASS |
| variance pitch `pitch_predictor.velocity_fn` | 64→512ch, 6 层, T=40 | **8.58e-06** | PASS |
| variance `variance_predictor.velocity_fn` | 3×24→384ch, 6 层, T=40 | **5.25e-06** | PASS |

复现：
```
python tools/make_lynxnet2_case.py --kind acoustic --prefix diffusion.velocity_fn \
    --in-dims 128 --channels 1024 --out testdata/lynx2_acoustic
build/Release/test_lynxnet2.exe --gguf models/acoustic_ref/acoustic.gguf --prefix diffusion.velocity_fn \
    --in-dims 128 --channels 1024 --input testdata/lynx2_acoustic/in.bin --ref testdata/lynx2_acoustic/ref.bin
```

## 未完成 / 下一步

1. **M1 剩余**: variance 阶段 (S7) —— pitch 预处理（melody encoder(dwconv k3 编码器)、base_pitch
   smooth、delta_pitch_embed、retake、mel2ph gather）+ DDIM 5 步 `p_sample_ddim` 循环（timesteps=1000,
   k_step=1000, speedup=200）+ pitch postprocess；再 variance 预处理/3 特征 DDIM/后处理。
   对拍对象 `1115_variance.pitch.onnx` / `1115_variance.variance.onnx`（ONNX 里是 `Loop` 节点，
   `steps` 为动态输入，可用我们的步数循环等价替换）。
2. **M2**: acoustic 阶段 —— fs2(phoneme 模式 + stretch embed/GRU + pitch/variance/key_shift/speed
   embedding)、ConvNeXt aux decoder、20 步 reflow（timesteps=1000, k_step=300，shallow diffusion
   T_start=0.4）+ conditioner cache + LYNXNet2(1024ch，已就绪)；对照 `1115_acoustic.onnx`。
3. **精度切换**: f32 验证路径 → 默认 `f16w` 权重，重跑 duration/variance/acoustic 容差。
4. Vulkan 后端验证：`mul_mat` 非连续输入（GLU/attention 视图）、dwconv 广播乘加、pipeline cache。
5. cache-dit（默认关闭，参数需重扫）与 conditioner cache 复用、GRU Vulkan 回退策略。
6. M3 vocoder（mini-NSF, subpixel M=3, f32 红线）、M4 性能、M5 API/OpenUtau。

## 关键结论（来自调研，已在实现中验证）
- ggml 张量布局 `[ne0=通道, ne1=帧]` 与 PyTorch 的 `[T,C]` 互转：numpy `reshape(T,C)` 即得 `[T,C]`。
- RoPE 需用 3-D 张量 `[head_dim, 1, T]` + `pos[T]`，`GGML_ROPE_TYPE_NEOX`（对应 `interleaved=false`）；
  位置必须是绝对 token 下标，不能用词内位置。
- attention 的 value 转置用 `ggml_cont(ggml_transpose(v))`（已验证正确），再 `mul_mat(vt, scores)`。
- 导出的 `dur.onnx` 输出**已经**包含词级 softmax × word_budget，参考脚本不能再做一遍。
- `ggml_norm` 沿 `ne0` 归一化，等价 PyTorch LayerNorm(feature)；encoder LN eps=1e-12，
  duration predictor LN eps=1e-5。
