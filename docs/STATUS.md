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

## 未完成 / 下一步

1. **M1 剩余**: variance 阶段 (S7) —— 需要 melody encoder(dwconv k3)、pitch reflow 10 步、
   variance reflow 10 步、LynxNet2 块 + dwconv k31 图实现；语料为 `1115_variance` +
   ONNX artifacts `1115_variance`。
2. **M2**: acoustic 阶段 —— fs2(phoneme 模式 + stretch embed/GRU + pitch/variance/key_shift/speed
   embedding)、ConvNeXt aux decoder、20 步 reflow + conditioner cache + LynxNet2；对照
   `1115_acoustic` ONNX（acoustic 693 ms / e2e 1.32 s @RTX2070 DML 基线）。
3. **精度切换**: 将 f32 验证路径切到默认 `f16w` 权重（非 vocoder），重新跑 duration/variance/acoustic 容差。
4. Vulkan 后端逐算子验证：`conv_2d_dw`（k31）、GRU（H=384 时 Vulkan 限制 H≤128，需回退 CPU 或拆图）、
   `mul_mat` 非连续输入、pipeline cache 复用。
5. cache-dit（默认关闭，参数需重扫）与 conditioner cache 复用。
6. M3 vocoder（mini-NSF, subpixel M=3, f32 红线）、M4 性能、M5 API/OpenUtau。

## 关键结论（来自调研，已在实现中验证）
- ggml 张量布局 `[ne0=通道, ne1=帧]` 与 PyTorch 的 `[T,C]` 互转：numpy `reshape(T,C)` 即得 `[T,C]`。
- RoPE 需用 3-D 张量 `[head_dim, 1, T]` + `pos[T]`，`GGML_ROPE_TYPE_NEOX`（对应 `interleaved=false`）；
  位置必须是绝对 token 下标，不能用词内位置。
- attention 的 value 转置用 `ggml_cont(ggml_transpose(v))`（已验证正确），再 `mul_mat(vt, scores)`。
- 导出的 `dur.onnx` 输出**已经**包含词级 softmax × word_budget，参考脚本不能再做一遍。
- `ggml_norm` 沿 `ne0` 归一化，等价 PyTorch LayerNorm(feature)；encoder LN eps=1e-12，
  duration predictor LN eps=1e-5。
