# 模型封装格式（v2：模块化 GGUF + model_config.json）

> 本文定义 DiffSinger ggml 引擎的模型封装。目标：① 权重与配置分离（类 HF `config.json`）；② **模块化**：linguistic / dur / pitch / variance / acoustic / vocoder 各自独立 GGUF，manifest 描述 1-to-many 组合；③ 布局直接可被 ggml 图消费；④ 与 OpenUtau 的 `dsconfig.yaml` 共存（dsconfig 由配置生成的外皮）。
> 状态：M0 随转换器实现冻结；新增字段必须向后兼容。

---

## 1. 文件组织

```
model_dir/
├─ manifest.json           # 模块组合（管线）、dtype、版本、能力
├─ model_config.json       # 所有非权重设定（arch/flags/ranges/rope/mel/steps/cache-dit…）
├─ linguistic.dur.gguf     # duration 用的 linguistic（word 模式）
├─ dur.gguf
├─ linguistic.var.gguf     # variance 用的 linguistic（phoneme 模式；可与 dur 共用同一文件）
├─ pitch.gguf
├─ variance.gguf
├─ acoustic.gguf           # fs2 + aux_decoder + reflow backbone（自包含）
├─ vocoder.gguf
├─ dsconfig.yaml           # OpenUtau 兼容（生成物）
├─ phonemes.json / languages.json / dictionaries/*.txt
└─ speakers/*.emb          # [1,1,384] f32（speaker mix 结果）
```

`manifest.json` 示例（1-to-many：同一 linguistic 可被多个头引用）：

```json
{
  "format": "diffsinger-gguf",
  "format_version": 2,
  "ggml_stack": "llama.cpp@f0c41e0 + gsv-audio-patch v1 (+ diffsinger increment)",
  "dtype": "f16w",
  "modules": {
    "linguistic.dur": "linguistic.dur.gguf",
    "dur": "dur.gguf",
    "linguistic.var": "linguistic.var.gguf",
    "pitch": "pitch.gguf",
    "variance": "variance.gguf",
    "acoustic": "acoustic.gguf",
    "vocoder": "vocoder.gguf"
  },
  "pipelines": {
    "default": {
      "duration": {"linguistic": "linguistic.dur", "dur": "dur"},
      "variance": {"linguistic": "linguistic.var", "pitch": "pitch", "variance": "variance"},
      "acoustic": {"acoustic": "acoustic"},
      "vocoder": {"vocoder": "vocoder"}
    }
  }
}
```

### 1.1 `model_config.json`（新增，类 HF config；**配置真源**）

所有非权重设定集中在此；GGUF 里只存权重 + 最少元数据（模块类型/dtype）。**不设 `voicing_domain` 字段**——variance 的输入/输出值域与 clamp 直接按名字存原值（用户决定不正式化 domain 概念）。

```json
{
  "format": 1,
  "upstream_commit": "51ec5a4",
  "arch": {
    "hidden_size": 384, "enc_layers": 4, "enc_ffn_kernel": 3, "num_heads": 2,
    "rope_theta": 1000, "rope_interleaved": false, "use_pos_embed": true,
    "num_spk": 50, "num_lang": 4, "use_lang_id": true
  },
  "flags": {
    "use_mix_ln": false, "mix_ln_layer": [0, 2],
    "use_stretch_embed": true,
    "use_key_shift_embed": true, "use_speed_embed": true,
    "use_conditioner_cache": true, "use_shallow_diffusion": true,
    "use_dual_timestep": false
  },
  "duration": {"type": "rel", "attn_radius": 8, "attn_blocks": 4, "attn_heads": 4},
  "variance_ranges": {
    "breathiness": {"train": [-96, -20], "clamp": [-96, 0]},
    "voicing":     {"train": [-96, 0],   "clamp": [-96, 0]},
    "tension":     {"train": [-10, 10],  "clamp": [-10, 10]}
  },
  "pitch": {"repeat_bins": 64, "norm": [-8, 8], "clip": [-12, 12], "use_melody_encoder": true},
  "variance": {"total_repeat_bins": 72, "features": ["breathiness", "voicing", "tension"]},
  "acoustic": {
    "steps_default": 20, "t_start": 0.4, "max_depth": 0.6,
    "spec_min": [-12], "spec_max": [0],
    "cache_dit": {"enable": false, "fn": 8, "threshold": 0.02, "warmup": 8}
  },
  "variance_steps_default": 10,
  "mel": {"sample_rate": 44100, "hop_size": 512, "fft_size": 2048, "win_size": 2048,
          "num_mel_bins": 128, "fmin": 40, "fmax": 16000, "base": "e", "scale": "slaney"},
  "phonemes": "phonemes.json", "languages": "languages.json",
  "dictionaries": ["dictionary-zh.txt", "dictionary-en.txt", "dictionary-ja.txt", "dictionary-ko.txt"]
}
```

---

## 2. GGUF 基础约定

- GGUF **v3**，张量对齐 32 B。
- 张量名 = `<module>.<PyTorch key，去掉 'model.' 前缀>`，例如 `acoustic.diffusion.velocity_fn.residual_layers.0.net.2.weight`；**linguistic/dur/pitch/variance/acoustic/vocoder 前缀区分模块**（同一 GGUF 也可能包含多个模块的前缀，但 manifest 决定加载哪些）。
- **不编码 shape/dtype 到名字**；shape 由张量自身表达。
- 布局规则（**转换器不做 transpose，只依赖 gguf 的维度反序**）：

| PyTorch 参数 | PyTorch shape | 写入 numpy shape | 读取后的 ggml `ne` | 用途 |
|---|---|---|---|---|
| `nn.Linear.weight` | `[out, in]` | `[out, in]` | `[in, out]` | `ggml_mul_mat` |
| `nn.Embedding.weight` | `[num, dim]` | `[num, dim]` | `[dim, num]` | `ggml_get_rows` |
| `nn.Conv1d.weight` | `[out, in, k]` | `[out, in, k]` | `[k, in, out]` | `conv_1d` / `conv_direct_1d` |
| depthwise（NHWCConv1d） | `[C, 1, k]` | `[C, 1, k]` | `[k, 1, C]` | `CONV_2D_DW`（H=1） |
| `nn.ConvTranspose1d.weight` | `[in, out, k]` | 不直接存 | — | 转换期分解为 subpixel（§4.7） |
| `nn.GRU.weight_ih_l0` | `[3H, H]` | `[3H, H]` | `[H, 3H]` | `gi_all = x·W_ih^T + b_ih` |
| `nn.GRU.weight_hh_l0` | `[3H, H]` | `[3H, H]` | `[H, 3H]` | `ggml_gru(whh, …)`（PyTorch `reset_after=TRUE`） |
| bias / norm / γ | `[C]` | `[C]` | `[C]` | 逐元素 |

> ggml conv 权重是 `[K, IC, OC]`（IC 在 ne1），PyTorch 是 `[OC, IC, K]`，gguf-py 反序后恰好相等——**移植第一号翻车点**。

---

## 3. GGUF 元数据（最小化）

| key | 类型 | 内容 |
|---|---|---|
| `general.architecture` | str | `"diffsinger"` |
| `diffsinger.module` | str | `linguistic/dur/pitch/variance/acoustic/vocoder`（或 `"multi"`） |
| `diffsinger.format_version` | int32 | 2 |
| `diffsinger.dtype` | str | `f32/f16w/f16a/q8w/q4w` |
| `diffsinger.upstream_commit` | str | 训练代码 commit |
| `diffsinger.tensor_prefixes` | str(JSON) | 本文件包含的模块前缀列表 |

其余全部从 `model_config.json` 读。声码器 KV 沿用 gsv 的 `voc.*`（见 §4.7）。
> 编码坑：gguf-py 标量是 INT32/FLOAT32/BOOL，严苛 getter 只接受精确类型；读取器用 `gguf_get_val_data` + 类型分支或宽松读取。

---

## 4. 各模块张量清单

### 4.1 linguistic（word 模式 / phoneme 模式）

```
L.fs2.txt_embed.weight                  [vocab,384] → ne[384,vocab]
L.fs2.lang_embed.weight                 [5,384]
L.fs2.encoder.layers.{0..3}.op.{layer_norm1,layer_norm2}.{weight,bias}
L.fs2.encoder.layers.{0..3}.op.self_attn.{in_proj,out_proj}.weight
L.fs2.encoder.layers.{0..3}.op.ffn.{ffn_1.{weight,bias},ffn_2.bias/weight}
L.fs2.encoder.layer_norm.{weight,bias}
# word 模式额外：
L.fs2.onset_embed.weight [2,384]; L.fs2.word_dur_embed.{weight,bias}
# phoneme 模式额外：
L.fs2.ph_dur_embed.{weight,bias}
```
- RoPE 无权重（θ/interleaved 从 config 读）；`use_pos_embed=false` 时无位置权重。
- `use_mix_ln` 时 `layer_norm1/2` 换成 `Mixed_LayerNorm.affine.{weight,bias}`（`[2C, cond_C]`）。

### 4.2 dur（attention duration predictor）

```
dur.dur_predictor.in_proj.{weight,bias}          [256,384]
dur.dur_predictor.pos_embed.weight / reverse_pos_embed.weight   [9,256]
dur.dur_predictor.blocks.{0..3}.norm_attn.{weight,bias}
dur.dur_predictor.blocks.{0..3}.attn.{qkv,out_proj}.weight
dur.dur_predictor.blocks.{0..3}.attn.relative_bias  [4*17]（视作 [17,4] 或 [4,17]，转换器注明）
dur.dur_predictor.blocks.{0..3}.norm_ffn.{weight,bias}
dur.dur_predictor.blocks.{0..3}.ffn_{1,2}.{weight,bias}
dur.dur_predictor.out_norm.{weight,bias} / out_proj.{weight,bias}
dur.spk_embed.weight [50,384]; dur.midi_embed.weight [128,384]
```

### 4.3 pitch（pitch reflow，10 步）

```
pitch.pitch_predictor.velocity_fn.{input_projection,output_projection,conditioner_projection}.{weight,bias}
pitch.pitch_predictor.velocity_fn.diffusion_embedding.{1,3}.{weight,bias}
pitch.pitch_predictor.velocity_fn.residual_layers.{0..5}.net.{0,2,4,6,8}.*   # LYNXNet2 512ch
pitch.pitch_predictor.velocity_fn.norm.{weight,bias}
pitch.melody_encoder.{note_midi_embed,note_dur_embed,out_proj}.{weight,bias}
pitch.melody_encoder.encoder.*（4 层 128-d，同 linguistic 结构）
pitch.delta_pitch_embed.{weight,bias}; pitch.pitch_retake_embed.weight [2,384]
pitch.spk_embed.weight
# 可选（use_stretch_embed=true 时）：
pitch.stretch_embed.{1,3}.{weight,bias}; pitch.stretch_embed_rnn.{weight_ih_l0,weight_hh_l0,bias_ih_l0,bias_hh_l0}
pitch.const.stretch_table [1001,384]（预烘）
```

### 4.4 variance（multi-variance reflow，10 步，3 特征）

结构同 pitch，但 `LYNXNet2_384`、`input_projection` 维度 72（3×24 bins）、输出 3 通道；额外 `variance.pitch_embed`、`variance.variance_embeds.{name}`、`variance.spk_embed`；值域/clamp 来自 `model_config.json`。

### 4.5 acoustic（fs2 + aux + reflow，默认 20 步）

```
acoustic.fs2.*                       # 与 linguistic 同构，但含 stretch_embed/GRU/pitch/variance/key_shift/speed/dur embed
acoustic.aux_decoder.decoder.*       # ConvNeXt：inconv/conv.{0..5}.{dwconv,norm,pwconv1,pwconv2,gamma}/outconv
acoustic.diffusion.velocity_fn.*     # LYNXNet2 1024ch：input/conditioner/output projection、diffusion_embedding、residual_layers、norm
acoustic.const.stretch_table [1001,384]
```
- duration 的 **variance/pitch 陪练头不导出**（用户确认可忽略，省 23.7 MB）。

### 4.6 ac 的 20 步展开不改变权重（权重只存单步 backbone）；步数/时间表/缓存策略运行时决定。

### 4.7 vocoder（gsv 范式）

```
voc.conv_pre.{weight,bias}       torch [512,128,7]
voc.conv_post.{weight,bias}      torch [1,16,7]
voc.source_conv.{weight,bias}    torch [128,1,1]（DiffSinger mini-NSF 谐波注入）
voc.upsub.{0..4}.weight          subpixel 分解，**固定 M=3**：numpy [Cout*s, Cin, 3] → ggml [3, Cin, Cout*s]
voc.upsub.{0..4}.bias            np.tile(bias, stride) → [Cout*s]
voc.resblocks.{0..14}.convs1.{0..2}.{weight,bias}   k=3/7/11
voc.resblocks.{0..14}.convs2.{0..2}.{weight,bias}   k=3（dilation=1）
```

**ConvTranspose1d → subpixel（gsv 导出器公式）**：
```python
M = 3
W = np.zeros((M, Cin, Cout*s), dtype=np.float32)
pad = (K - s) // 2
for m in range(M):
    for r in range(s):
        kk = (1 - m) * s + r + pad     # 翻核
        if 0 <= kk < K:
            W[m, :, r*Cout:(r+1)*Cout] = wt[:, :, kk]
# 写出时转置为 gguf 读取序：[Cout*s, Cin, M]
```
- **权重代价（用户已接受 M=3）**：M=3 比 M=2 多 50% 上采样权重；DiffSinger 声码器 M=2 ≈2.66M 参数（10.7 MB f32），M=3 ≈4.00M（16.0 MB），**+5.3 MB**。M=2 方案不再采用。
- bias 恒 f32；weight_norm 先 materialize（`g*v/||v||`，axis=1..，+1e-12）。
- KV：`voc.mel=128, voc.sr=44100, voc.hop=512, voc.ups=[8,8,2,2,2], voc.ups_k=[16,16,4,4,4], voc.res_k=[3,7,11], voc.res_dil=[1,3,5], voc.res_blocks=3, voc.f32=true, voc.mini_nsf=true, voc.source_sr=5512.5, voc.upp=64, voc.source_level=1, voc.lrelu_slope=0.1, voc.lrelu_slope_post=0.01, voc.noise_sigma=0.0`。

---

## 5. dtype 策略

| 张量类别 | f32(P0) | **f16w(P1，默认)** | f16a | q8w/q4w |
|---|---|---|---|---|
| norm/bias/γ/embedding | f32 | f32 | f32 | f32 |
| Linear 权重（≥32×32） | f32 | **f16** | f16 | q8_0（q4_K 仅 ne0%256=0） |
| conv1d / dwconv / subpixel / GRU 权重 | f32 | f32 | f32 | f32 |
| **声码器全部** | **f32** | **f32** | **f32** | **禁止** |
| 预烘常量 | f32 | f32 | f32 | f32 |

默认转换产出 `f16w`：非声码器仅 Linear 权重 f16、其余 f32、声码器全 f32；另产出 f32（P0）对拍包。f16a/q8/q4 仅实验。

转换器按白名单降精度，写盘后打印每类张量数量/字节；声码器模块强制 f32。

---

## 6. 转换校验（M0 验收）

1. **逐 key 对比**：读回 GGUF 与 PyTorch `state_dict`（f32 档要求数值完全相等）。
2. **覆盖检查**：state_dict 每个 key 必须映射或列入“故意丢弃”（optimizer、frozen buffer、duration 陪练头、weight_g/v）。
3. **模型级反加载**：转换后张量在 PyTorch 里重新加载并跑参考前向，与原始 ckpt 输出一致。
4. **配置校验**：`model_config.json` 与 ckpt config.yaml 的 arch/flags/ranges 逐项比对（脚本化）。
5. **duration 整数化验证**：`dur.onnx` 输出经“cumsum round diff”与 RhythmRegulator 路径逐帧一致（`_research/rr_check.py`）。
6. **运行时**：`diffsinger-cli inspect` 打印模块表 + 配置 + “loaded N tensors / X MB into <backend>”。

---

## 7. 版本兼容

- `format_version` 递增：新增可选字段 → +0；改变张量语义/布局 → +1（引擎拒绝旧文件）。
- dtype 档同目录并存（`*.f32.gguf` / `*.f16w.gguf`，manifest 指默认）。
- 上游模型演进：由 `model_config.json` + `manifest.json` 的能力位表达；未知必选能力 → 明确报错。
