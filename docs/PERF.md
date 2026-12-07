# 性能对照：diffsinger.cpp vs ONNX Runtime (DML / CPU)

同一台机器、同一会话内测得（RTX 2070 / CPU 16 物理核）。端到端 = duration → variance →
acoustic（pitch 不在 acoustic 链路上；vocoder 属 M3，尚未实现，未计入）。输入为
`tools/make_render_case.py` 生成的同一批 case：两条流水线使用同一份 tokens / word 预算 / f0 曲线，
duration 帧数与 word 预算一致（386 / 600 / 1722 帧）。

复现：
```powershell
python tools\bench_onnx_dml.py --iters 5
.\build\Release\diffsinger-cli.exe render --model models\full --input testdata\e2e_1722\render_case.bin \
    --out testdata\e2e_1722\mel_vk.bin --backend vulkan --steps 20 --iters 3
```

## 端到端（ms，best of N；ONNX 取 5 次最小值，本引擎取 3 次最小值）

| case | 帧数(T) | ours CPU16 | ours Vulkan | ours VK + cache-dit fn=2 | ONNX DML | ONNX CPU |
|---|---|---|---|---|---|---|
| e2e_386 | 386 | 6205 | **363** | — | 416 | 3125 |
| e2e_600 | 600 | 8573 | **504** | — | 2985 | 4517 |
| e2e_1722（≈20 s 音频） | 1722 | 23649 | **1329** | **913** | 4671 | 12466 |

阶段拆分（ONNX DML，1722 帧）：duration 123 ms、variance 1159 ms、acoustic 3372 ms。

## 观察
- **Vulkan vs ONNX DML**：小 case 接近（363 vs 416 ms）；20 s 音频 1329 vs 4671 ms（**3.5×**），
  cache-dit fn=2 后 913 ms（**5.1×**）。
- **DML 存在形状断崖**：386→600 帧 e2e 从 416→2985 ms（variance 140→994、acoustic 251→1866），
  而 ONNX CPU EP 基本线性（3125→4517）。推测大 shape 下 DML EP 发生 CPU fallback 或分区重编译，
  待 ORT profiling 确认；因此表中同时给出 CPU EP 作为稳定参照。此前调研中 DML e2e 1.32 s@1722 帧
  来自另一份导出图（标准 1115 导出，可能带更多融合），与本仓自测口径不同。
- **CPU 路径是短板**：本引擎 CPU16 在 1722 帧 23.6 s，而 ONNX CPU EP（MLAS GEMM）12.5 s，约 1.9×；
  M4 的 CPU ≤18 s 目标未达（ONNX CPU 达标仅说明 CPU 模型侧可行）。
- Vulkan 数值与 f32 参考偏差：acoustic mel max 0.0425（`GGML_VK_DISABLE_F16=1` 后 0.0109）、
  pitch 0.0089、variance ≈0.148（量程 76 的 0.2%）；CPU 路径与参考一致（≈1e-4）。

## 已知问题 / 下一步
1. DML 断崖原因（ORT profiling / node placement 日志），必要时固定 session 与 shape 的配对口径；
2. CPU 路径提速（GEMM 库/并行策略、f16 权重在 CPU 的收益），目标 1722 帧 ≤18 s；
3. Vulkan 精度收敛策略（f16 激活 + F32 accumulate 或敏感算子回退）；
4. cache-dit 质量门槛扫描后决定默认档；补 M3 vocoder 后做含声码器的 20 s e2e 验收。
