# 实现状态 (STATUS)

> 更新: 2026-12-07 · 里程碑：**M0 骨架 / M1 duration / S5 LYNXNet2 / M2 acoustic 完成**

## 已完成

### M0: 工程骨架
- `CMakeLists.txt` + `cmake/Dependencies.cmake`：C++17，MSVC(VS2019) 构建通过；链接本地已编译的
  ggml（llama.cpp @ `f0c41e0` + gsv.cpp 334KB patch）的 `ggml-base/cpu/vulkan/ggml` Release 库，
  构建后自动拷贝 DLL。
- `include/diffsinger/diffsinger.h`：C ABI v0.1（engine create/destroy、duration、acoustic、
  错误串、版本）。
- `src/common/log.*`、`src/core/backend.*`（CPU threadpool / Vulkan 选择）、
  `src/core/module_file.*`（GGUF no_alloc 读取 → `ggml_backend_alloc_ctx_tensors` → `tensor_set`）、
  `src/core/config.*`（`model_config.json` 解析）。
- `src/api/cli_main.cpp`：`inspect | duration | acoustic | bench`。
- `src/engine/engine.*`：引擎装配（duration/acoustic 模块可选加载）+ C ABI 实现。
- `tools/convert_modules.py`：duration/variance/acoustic checkpoint → 模块化 GGUF（FFN Conv1d k3 与
  深度卷积核拆 tap；默认 f32，可选 `--dtype f16w`）。

### M1 duration 阶段 (S1+S2)
- `src/models/duration.*`：词级 fs2 encoder（RoPE-NEOX、KV mask、conv-tap FFN）+ attention
  duration predictor（±8 滑窗相对位置 bias）+ host 词级 log-softmax × word_budget + 整数化。
- 对拍（ONNX `1115_duration`）：`ph_dur` max_abs **8.58e-06**；整数帧 **60/60 完全一致**。
- CLI：`duration`；CPU ~25–30 ms（T=60）。

### S5 LYNXNet2 去噪骨干
- `src/models/lynxnet2.*`：conditioner cache Conv1d k1、SinusoidalPosEmb+MLP、SoftSignGLU/SwiGLU、
  dwconv k31（转换期拆 31 个 `[C]` tap，图上零填充+平移视图+广播乘加）、final LN + output_projection。
- 纯 torch 参考对拍：acoustic 1024ch **4.27e-05**、pitch 512ch **8.58e-06**、
  variance 384ch **5.25e-06**（均 PASS）。

### M2 acoustic 阶段（完成）
- `src/models/acoustic.*`：
  - **fs2 acoustic condition**：txt/lang/dur embedding、4×encoder（RoPE）、mel2ph gather、
    stretch-embed（host 正弦表 1001 项 + MLP + gather）、host GRU（stretch_embed_rnn）、
    pitch / variance(breathiness/voicing/tension) / key_shift / speed / speaker embedding。
  - **ConvNeXt aux decoder**：inconv(k7) → 6×ConvNeXt（dwconv k7 taps+bias、LN eps=1e-6、
    pwconv 512→2048→512、gamma）→ outconv(k7) → `*6-6`。
  - **rectified-flow 采样**：`t_start=max(1-depth, T_start)`、`x=t_start*aux_norm+(1-t_start)*noise`、
    `dt=(1-t_start)/steps`、20×Euler `x += velocity_fn(x, t*1000, cond)*dt`、反归一化。
  - dense conv1d 用逐 tap `mul_mat`（F32 精确，替代 im2col；同时修掉 F16 im2col 精度损失）。
- 对拍（ONNX 图手术导出确定性中间量；参考 mel 由 ONNX condition/aux + torch LYNXNet2 生成）：
  - condition **1.79e-06**、aux_mel **7.6e-06 / 8.6e-06**、最终 mel **8.44e-05 / 8.58e-05**
    （两个用例 T=120、T=200 均 PASS）。
- 引擎/CLI 已接入：`ds_run_acoustic()`（支持外部 noise 或 seed 确定性噪声）+
  `diffsinger-cli acoustic`；CLI 输出 mel 与参考一致（max 8.44e-05）。
- 性能（CPU，Ryzen 类 8/16 线程，120 帧 20 步）：**2.34–2.37 s @8t，1.79 s @16t**；
  固定开销（condition+aux）~280 ms，每步 ~96 ms。M4 需优化（缓存每步 graph/gallocr、
  conditioner cache、Vulkan）。

### 自动化测试
```
test_norm / test_transpose             # ggml 基本算子语义
test_duration                          # engine 冒烟
test_lynxnet2                          # 三套骨干对拍
test_acoustic --model models/acoustic_ref --case testdata/acoustic0   # M2 对拍
```
复现命令见 `docs/README.md` 与各 `tools/make_*_case.py` 头部说明。

## 未完成 / 下一步（均超出 M2）

1. **variance / pitch 阶段**（M1 剩余）：pitch 预处理（melody encoder、base_pitch smooth、
   delta_pitch_embed、retake、mel2ph gather）+ DDIM/reflow 循环 + 后处理；variance 预处理/3 特征/后处理。
   对拍 `1115_variance.pitch.onnx` / `variance.onnx`。
2. **精度切换**：f32 验证路径 → 默认 `f16w` 权重（非 vocoder），重跑 duration/variance/acoustic 容差。
3. **性能 (M4)**：acoustic 当前 CPU 20 步 2.35 s/120 帧，需针对 20 s 音频压到 ≤18 s 总预算；
   优先缓存 LYNXNet2 的 graph/gallocr、conditioner cache、dwconv 融合、Vulkan 后端。
4. **Vulkan 验证**：`mul_mat` 非连续输入、dwconv 广播乘加、GRU（H>128 限制需回退）、pipeline cache。
5. **cache-dit**（默认关闭，参数需重扫）、cache 分层（wav/tensor cache 键需含 backend id）。
6. **M3 vocoder**（mini-NSF、subpixel M=3、f32 红线）、**M5 API/OpenUtau**。

## 关键结论（已实现验证）
- ggml 张量 `[ne0=通道, ne1=帧]` 与 numpy 的换算：`reshape(T,C)` 即得 `[T,C]`；`[C,T]` 的 flat =
  `c + t*C`（与行主序 `[T,C]` 展平顺序相同，可直接 memcpy 对拍）。
- RoPE 需 3-D `[head_dim,1,T]` + 绝对 token 位置；`GGML_ROPE_TYPE_NEOX` 对应 `interleaved=false`。
- attention 的 value 转置用 `ggml_cont(ggml_transpose(v))`（已验证）。
- 导出的 `dur.onnx` 输出已含词级 softmax×budget；`acoustic.onnx` 内含 If/Loop（shallow reflow），
  可用 `depth`/`steps` 动态等价实现。
- `ggml_norm` 沿 ne0 归一化 = PyTorch LayerNorm(feature)；encoder LN eps=1e-12，
  duration predictor 1e-5，ConvNeXt aux 1e-6。
- 深度卷积/密集卷积用「逐 tap 平移视图」实现比 im2col 更精确（F32）且不依赖后端 im2col 支持。
