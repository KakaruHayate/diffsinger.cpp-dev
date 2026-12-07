# 性能对照：diffsinger.cpp vs ONNX Runtime (DML / CPU)

所有数据在本机同一会话内测得（RTX 2070 / CPU 16 物理核），端到端 = duration → variance →
acoustic（pitch 不在 acoustic 链路上；vocoder 尚未实现，m3 之前不计入）。输入为
`tools/make_render_case.py` 生成的同一批 case，两条流水线使用同一份 tokens / 预算 / f0 曲线；
duration 输出的帧数由各自实现决定（两侧 integerise 规则一致，帧数相同）。

复现：
```powershell
# ONNX 参考（DML + CPU EP）
python tools\bench_onnx_dml.py --iters 5
# 本引擎（CPU / Vulkan / cache-dit）
.\build\Release\diffsinger-cli.exe render --model models\full --input testdata\e2e_1722\render_case.bin \
    --out testdata\e2e_1722\mel_vk.bin --backend vulkan --steps 20 --iters 3
```

## 端到端（ms，best of N；ONNX 参考取 5 次最小值，本引擎取 3 次最小值）

| case | 帧数(T) | ours CPU16 | ours Vulkan | ours VK + cache-dit fn=2 | ONNX DML | ONNX CPU |
|---|---|---|---|---|---|---|
| e2e_386 | 357 | 5233 | **336** | — | 394 | 2965 |
| e2e_600 | 600 | 8549 | **519** | — | 3000 | 4502 |
| e2e_1722 (≈20 s 音频) | 1554 | 21266 | **1213** | **846** | 4577 | 11083 |

## 观察
- **Vulkan vs ONNX DML**：小 case（357 帧）两者接近（336 vs 394 ms）；大 case 本引擎明显更快
  （1554 帧：1213 vs 4577 ms，≈3.8×；cache-dit fn=2 后 846 ms，≈5.4×）。
- **DML 存在形状断崖**：357→600 帧时 DML e2e 从 394→3000 ms（variance 128→993，acoustic 247→1859），
  而 ONNX CPU EP 基本线性（2965→4502）。推测 DML EP 在这些图上对较大 shape 发生 CPU fallback /
  分区重编译（待用 `session.get_providers()` 与 ORT profiling 确认）。DML 数字不能作为“最优参考”，
  表格中同时给出 CPU EP 便于判断。
- **CPU 路径是短板**：本引擎 CPU16 在 1554 帧为 21.3 s，而 ONNX CPU EP 为 11.1 s（MLAS GEMM 更快）。
  M4 的 CPU ≤18 s 目标（20 s 音频）当前未达；Vulkan 侧近似达标（1213 ms，cache-dit 846 ms，
  目标 2000 ms / 1200 ms），但还缺 vocoder 与真正含声码器的验收。
- 本引擎 Vulkan 数值与 f32 参考的偏差：acoustic mel max 0.0425（`GGML_VK_DISABLE_F16=1` 后 0.0109），
  pitch 0.0089，variance ≈0.148（量程 76 的 0.2%）。

## 已知问题
- `Engine::render_mel` 中 duration 预测的帧数与调用方预算不一致（e2e_386：357 vs 386；
  帧数为 duration 模型输出），当前对 f0 做线性重采样后继续。需要回到 duration 阶段核对
  word budget 约束（测试用例的 ONNX 对拍仍 PASS，说明是 render 输入构造/默认参数差异）。
