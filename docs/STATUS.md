# 瀹炵幇鐘舵€?(STATUS)

> 鏇存柊: 2026-12-07 路 瀵瑰簲閲岀▼纰?M0 / M1(杩涜涓?

## 宸插畬鎴?
### M0: 宸ョ▼楠ㄦ灦
- `CMakeLists.txt` + `cmake/Dependencies.cmake`: C++17锛孧SVC(VS2019) 鏋勫缓閫氳繃锛?  閾炬帴鏈湴宸茬紪璇戠殑 ggml锛坙lama.cpp @ `f0c41e0` + gsv.cpp 334KB patch锛夛細
  `ggml-base/cpu/vulkan/ggml` 鐨?Release 瀵煎叆搴擄紝鏋勫缓鍚庤嚜鍔ㄦ嫹璐?DLL銆?- `include/diffsinger/diffsinger.h`: C ABI v0.1锛坋ngine create/destroy銆乨uration 璇锋眰/缁撴灉銆侀敊璇覆锛夛紝
  鍚庣画 variance/acoustic/vocoder 鎸夊悓鏍烽鏍艰拷鍔犮€?- `src/common/log.*`: 绾跨▼灞€閮ㄦ渶杩戦敊璇?+ 鏃ュ織绾у埆銆?- `src/core/backend.*`: `ggml_backend_load_all()` 鍚庢寜绫诲瀷閫夋嫨 CPU / Vulkan锛?  CPU 渚ц嚜甯?threadpool锛坢icrosoft STL, 榛樿 16/0=鑷姩锛夈€?- `src/core/module_file.*`: GGUF `no_alloc` 璇诲彇 鈫?`ggml_backend_alloc_ctx_tensors` 鈫?  `ggml_backend_tensor_set` 涓婁紶锛屽紶閲忔寜鍚嶅瓧绱㈠紩銆?- `src/core/config.*`: 瑙ｆ瀽 `model_config.json`锛坅rch / duration / flags / mel ...锛夈€?- `src/api/cli_main.cpp`: `diffsinger-cli inspect | duration | bench`銆?- `src/engine/engine.*`: 寮曟搸瑁呴厤 + C ABI 瀹炵幇銆?- `tools/convert_modules.py`: duration / variance / acoustic 涓変釜 checkpoint 鈫?妯″潡鍖?GGUF
  锛團FN Conv1d k3 鎷嗘垚閫?tap 鐨?`mul_mat` 鏉冮噸锛涢粯璁?f32锛屽彲閫?`--dtype f16w`锛夈€?
### M1 绗竴閮ㄥ垎: duration 闃舵 (S1 + S2)
- `src/models/duration.*`: 瀹屾暣璁＄畻鍥?  - 璇嶇骇 linguistic encoder锛歚txt/onset/word_dur/lang` embedding銆?脳Transformer 灞?    锛圧oPE-NEOX 胃=1000銆並V mask銆丆onv1d-FFN 鎷?tap + GELU-erf锛夈€乫inal LN銆?  - attention duration predictor锛坄dur_type=rel`锛夛細in_proj銆亀ord 浣嶇疆姝?鍙嶅悜 embedding銆?    4脳婊戠獥(卤8) attention block锛坔ost 渚ч鐢熸垚姣忓ご [T,T] 鐩稿浣嶇疆 bias锛岀獥鍙ｅ -1e4锛夈€?    out_norm + out_proj銆?  - host 渚э細浠?`word_div` 鐢熸垚 `ph2word`/onset/word_dur锛岃瘝鍐?log-softmax 脳 `word_budget`锛?    cumsum 鈫?round-half-even 鈫?diff 寰楀埌鏁存暟甯с€?- 瀵归綈缁撴灉锛圤NNX 鍙傝€冿紝`T=60, W=20`锛夛細
  - `ph_dur`: max_abs **8.58e-06**锛宑orr 1.000000
  - 鏁存暟甯? **60/60 瀹屽叏涓€鑷?*锛堟€诲抚 386锛?  - CPU 鍗曟 duration 璁＄畻 ~25鈥?0 ms锛堝惈 host 棰勫鐞嗭紱涓嶅惈 0.7 s 妯″瀷鍔犺浇/鍚庣鏋氫妇锛?- 澶嶇幇锛?  ```
  python tools/convert_modules.py --kind duration --ckpt <ckpt> --config <config.yaml> --out models/duration_ref
  python tools/make_duration_case.py --artifacts <artifacts/1115_duration> --out testdata/case0
  build/Release/diffsinger-cli.exe duration --model models/duration_ref --input testdata/case0/case.bin \
      --out testdata/case0/out.bin --backend cpu
  python tools/check_duration.py --ref testdata/case0 --out testdata/case0/out.bin
  ```
- 璋冭瘯杈呭姪锛歚DS_DUMP_ENCODER` / `DS_DUMP_STAGES` / `DS_DUMP_LOGITS` 鐜鍙橀噺鍙鍑轰腑闂村紶閲?  锛堝竷灞€绾﹀畾锛欸GUF/ggml 寮犻噺鎸?`[ne0, ne1]` 瀛樺偍锛宯umpy 鐢?`reshape(T, C)`锛夈€?
### 妯″潡鍖?GGUF 鎵撳寘 (宸查獙璇佸彲杞崲)
| 妯″瀷 | 鏂囦欢 | 寮犻噺鏁?| 澶у皬 (f32) |
|---|---|---|---|
| duration | linguistic.dur.gguf | 56 | 47.6 MB |
| duration | dur.gguf | 54 | 13.3 MB |
| variance | linguistic.var.gguf | 54 | 47.5 MB |
| variance | pitch.gguf | 131 | 46.9 MB |
| variance | variance.gguf | 81 | 23.7 MB |
| acoustic | acoustic.gguf | 205 | 276.8 MB |

### S5 鍩虹鍧? LYNXNet2 鍘诲櫔楠ㄥ共 (瀹屾垚)
- `src/models/lynxnet2.*`: 鎸?`modules/backbones/lynxnet2.py` 瀹炵幇锛屽弬鏁板寲锛坕n_dims/n_feats/
  num_channels/num_layers/kernel/expansion/hidden/glu/conditioner_cache锛夛紝渚?pitch銆乿ariance銆?  acoustic 涓夊 diffusion 澶嶇敤銆?  - depthwise conv1d k=31锛氳浆鎹㈡湡鎶?`[K,1,C]` 鏍告媶鎴?31 涓?`[C]` tap锛堥伩鍏嶄緷璧?    `ggml_conv_2d_dw` 鐨?im2col 甯冨眬锛夛紝鍥句笂鐢ㄣ€岄浂濉厖 + 骞崇Щ瑙嗗浘 + 閫?tap 骞挎挱涔樺姞銆嶅疄鐜帮紱
    **涓嶈蹇樿 conv bias**锛堥娆″鎷嶅け璐ュ嵆姝わ級銆?  - 鍏跺畠锛歚SinusoidalPosEmb`(host 璁＄畻) + 2 灞?MLP(GELU)銆乧onditioner cache 鐨?Conv1d k1
    锛坄[1,H,C]` reshape 鎴?`[H,C]` 鍚?`mul_mat`锛夈€丼oftSignGLU/SwiGLU銆丩N(eps=1e-5)銆?    final norm + output_projection銆?- 瀵规媿锛堢函 torch 鍙傝€冿紝鐩存帴浠?ckpt 鏉冮噸鏋勫缓锛岃 `tools/make_lynxnet2_case.py`锛夛細

| 閰嶇疆 | 寮犻噺 | max_abs_diff | 缁撴灉 |
|---|---|---|---|
| acoustic `diffusion.velocity_fn` | 128鈫?024ch, 6 灞? T=40 | **4.27e-05** | PASS |
| variance pitch `pitch_predictor.velocity_fn` | 64鈫?12ch, 6 灞? T=40 | **8.58e-06** | PASS |
| variance `variance_predictor.velocity_fn` | 3脳24鈫?84ch, 6 灞? T=40 | **5.25e-06** | PASS |

澶嶇幇锛?```
python tools/make_lynxnet2_case.py --kind acoustic --prefix diffusion.velocity_fn \
    --in-dims 128 --channels 1024 --out testdata/lynx2_acoustic
build/Release/test_lynxnet2.exe --gguf models/acoustic_ref/acoustic.gguf --prefix diffusion.velocity_fn \
    --in-dims 128 --channels 1024 --input testdata/lynx2_acoustic/in.bin --ref testdata/lynx2_acoustic/ref.bin
```

## 鏈畬鎴?/ 涓嬩竴姝?
1. **M1 鍓╀綑**: variance 闃舵 (S7) 鈥斺€?pitch 棰勫鐞嗭紙melody encoder(dwconv k3 缂栫爜鍣?銆乥ase_pitch
   smooth銆乨elta_pitch_embed銆乺etake銆乵el2ph gather锛? DDIM 5 姝?`p_sample_ddim` 寰幆锛坱imesteps=1000,
   k_step=1000, speedup=200锛? pitch postprocess锛涘啀 variance 棰勫鐞?3 鐗瑰緛 DDIM/鍚庡鐞嗐€?   瀵规媿瀵硅薄 `1115_variance.pitch.onnx` / `1115_variance.variance.onnx`锛圤NNX 閲屾槸 `Loop` 鑺傜偣锛?   `steps` 涓哄姩鎬佽緭鍏ワ紝鍙敤鎴戜滑鐨勬鏁板惊鐜瓑浠锋浛鎹級銆?2. **M2**: acoustic 闃舵 鈥斺€?fs2(phoneme 妯″紡 + stretch embed/GRU + pitch/variance/key_shift/speed
   embedding)銆丆onvNeXt aux decoder銆?0 姝?reflow锛坱imesteps=1000, k_step=300锛宻hallow diffusion
   T_start=0.4锛? conditioner cache + LYNXNet2(1024ch锛屽凡灏辩华)锛涘鐓?`1115_acoustic.onnx`銆?3. **绮惧害鍒囨崲**: f32 楠岃瘉璺緞 鈫?榛樿 `f16w` 鏉冮噸锛岄噸璺?duration/variance/acoustic 瀹瑰樊銆?4. Vulkan 鍚庣楠岃瘉锛歚mul_mat` 闈炶繛缁緭鍏ワ紙GLU/attention 瑙嗗浘锛夈€乨wconv 骞挎挱涔樺姞銆乸ipeline cache銆?5. cache-dit锛堥粯璁ゅ叧闂紝鍙傛暟闇€閲嶆壂锛変笌 conditioner cache 澶嶇敤銆丟RU Vulkan 鍥為€€绛栫暐銆?6. M3 vocoder锛坢ini-NSF, subpixel M=3, f32 绾㈢嚎锛夈€丮4 鎬ц兘銆丮5 API/OpenUtau銆?
## 鍏抽敭缁撹锛堟潵鑷皟鐮旓紝宸插湪瀹炵幇涓獙璇侊級
- ggml 寮犻噺甯冨眬 `[ne0=閫氶亾, ne1=甯` 涓?PyTorch 鐨?`[T,C]` 浜掕浆锛歯umpy `reshape(T,C)` 鍗冲緱 `[T,C]`銆?- RoPE 闇€鐢?3-D 寮犻噺 `[head_dim, 1, T]` + `pos[T]`锛宍GGML_ROPE_TYPE_NEOX`锛堝搴?`interleaved=false`锛夛紱
  浣嶇疆蹇呴』鏄粷瀵?token 涓嬫爣锛屼笉鑳界敤璇嶅唴浣嶇疆銆?- attention 鐨?value 杞疆鐢?`ggml_cont(ggml_transpose(v))`锛堝凡楠岃瘉姝ｇ‘锛夛紝鍐?`mul_mat(vt, scores)`銆?- 瀵煎嚭鐨?`dur.onnx` 杈撳嚭**宸茬粡**鍖呭惈璇嶇骇 softmax 脳 word_budget锛屽弬鑰冭剼鏈笉鑳藉啀鍋氫竴閬嶃€?- `ggml_norm` 娌?`ne0` 褰掍竴鍖栵紝绛変环 PyTorch LayerNorm(feature)锛沞ncoder LN eps=1e-12锛?  duration predictor LN eps=1e-5銆?

### M2 acoustic 阶段（进行中）
- `src/models/acoustic.*` 已搭好 fs2 acoustic condition + ConvNeXt aux decoder 的计算图：
  - condition：dur/lang embedding、4×encoder（RoPE）、mel2ph gather、stretch-embed（host 正弦表 +
    MLP + gather）、host GRU、pitch/variance(breathiness/voicing/tension)/key_shift/speed/spk embedding。
  - aux：inconv(k7) → 6×ConvNeXt（dwconv k7 taps + bias、LN eps1e-6、pwconv 512→2048→512、gamma）
    → outconv(k7) → `*6-6` 得到 aux_mel。
- 转换器：aux dwconv 拆 tap；model_config 增加 acoustic flags / augmentation ranges / aux 参数 /
  spec range / diffusion 参数。
- 对拍（ONNX 图手术暴露确定性中间量）：encoder_out **2.9e-6**、mel2ph gather **2.9e-6**、
  stretch_embed **9.5e-7**、stretch 索引**完全一致**；**condition 仍有 max 1.94 偏差**，
  待定位（剩余嫌疑：host GRU 公式/门顺序、variance/key/speed embedding）。
- 下一步：修正 condition → 验证 aux_mel → 实现 reflow 采样循环（depth=0.6, steps=20，
  Euler `x += v(x, t*1000, cond)*dt`，LYNXNet2 已就绪）→ 与 ONNX/ torch 参考对比最终 mel。
