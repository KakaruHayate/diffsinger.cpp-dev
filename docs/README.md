# DiffSinger → ggml 推理引擎：文档索引

目标仓库：<https://github.com/KakaruHayate/diffsinger.cpp-dev>。调研轮产出见下；**实现进度见 [STATUS.md](STATUS.md)**（M0 骨架 + M1 duration 阶段已对拍通过）。

## 主文档

| 文档 | 内容 | 适合读者 |
|---|---|---|
| [STATUS.md](STATUS.md) | 实现状态：已完成模块、ONNX 对拍结果、GGUF 打包清单、未完成项与下一步 | 实现者 / 协作者 |
| [RESEARCH_REPORT.md](RESEARCH_REPORT.md) | 调研报告：定版、模型清单、逐阶段图/算力/ONNX 实测基线、精度合同、加速机制、声码器（gsv.cpp 蓝本）、ggml 栈与算子缺口、参考项目、风险、待确认问题 | 决策者 / 全体 |
| [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) | 实现方案：目标验收、工程结构、逐阶段图设计、权重转换、精度/加速/缓存、运行时、API/OpenUtau、测试、里程碑（M0–M6）、风险回退 | 实现者 |
| [GGUF_FORMAT.md](GGUF_FORMAT.md) | 模型封装规格 v2：模块化 GGUF（linguistic/dur/pitch/variance/acoustic/vocoder + manifest 1-to-many）、`model_config.json`（类 HF config，含 variance ranges/rope_theta/flags）、张量命名/布局、ConvTranspose→subpixel、dtype 与校验 | 实现者 / 模型转换 |

## 原始调研产物（`_research/`）

| 文件 | 说明 |
|---|---|
| `vocoder_lessons.md` | 前作 NSF-HiFiGAN ggml 的血泪教训（**历史参考**；声码器实现以 gsv.cpp 为准） |
| `prior_art.md` | 参考项目横向调研（gsv.cpp / audio.cpp / ggmlR / TTS.cpp / game.cpp 等，含许可证） |
| `openutau_integration.md` | OpenUtau DiffSinger renderer 契约、ONNX 调用路径、C ABI 草案、模型包映射 |
| `upstream_verify.md` | 上游定版核对：PR #333 mu-law、`dur_type: rel`、checkpoint↔代码状态、兼容矩阵 |
| `ggml_ops_matrix.md` | ggml 算子/后端覆盖矩阵（本轮并行调研，见文件） |
| `bench_ort3.py` / `ort_baseline.json` / `bench_acoustic_steps.py` | 本机 ONNX Runtime CPU/DML 分阶段基线（含 acoustic 10/20 步） |
| `rr_check.py` | 验证 `dur_type: rel` 下 RhythmRegulator 重归一化是否冗余（结论：只需整数化） |
| `flops_model.py` | 解析算力模型（GMAC/20 s） |
| `inspect_*.py` / `ckpt_shapes.json` / `inventory.py` | ONNX 图/权重结构核对脚本与数据 |

## 关键结论速览

1. 参考权重 = `merge/pr-333-mulaw @ 51ec5a4` + MODEL1116 checkpoints；官方 `artifacts/` 已给出 4 阶段 ONNX 拆分，引擎按此建模；配置用 **`model_config.json`（类 HF config）**，权重按 **linguistic/dur/pitch/variance/acoustic/vocoder 模块化 GGUF** 组织（支持 1-to-many）。
2. 本机 ONNX 基线（20 s 音频，acoustic 默认 20 步、其它 10 步）：DML ≈ 1.32 s（acoustic 693 / variance 326 / vocoder 272 / duration 30 ms），CPU ≈ 18.1 s。
3. ggml 栈跟随 **gsv.cpp**：llama.cpp @ `f0c41e0` + 334 KB 总补丁（含 GRU、CONV_DIRECT_1D、LAYERNORM_AFFINE 等）；声码器 = subpixel M=3 + `conv_direct_1d_fused`，gsv 实测 3.4 s 音频 **68 ms**（ONNX 114 ms）。
4. 精度：**仅声码器 f32 红线**；**非声码器默认 f16 权重 + f32 计算**（P1），f16 激活/q8/q4/coopmat2 只做实验（训练 16-mixed + Triton fp16 kernel）。
5. 加速：20 步单图展开、conditioner cache、GRU Vulkan、SoftSignGLU 融合、pipeline cache；**cache-dit 默认关，参数需针对 LynxNet2 重扫**；噪声由引擎 seed 管理。
6. 实现按大模块分步（fs2 encoder → duration → stretch/GRU → LYNXNet2 → ConvNeXt → reflow → variance → acoustic → vocoder），每步独立对拍。
7. 验收建议：Vulkan 端到端 ≤ 2.0 s（冲刺 1.5 s；cache-dit 可选开启后 ≤1.2 s）、CPU ≤ 18 s；声码器 Vulkan ≤ 450 ms。macOS 走 Vulkan(MoltenVK)，本期不做 Metal。
