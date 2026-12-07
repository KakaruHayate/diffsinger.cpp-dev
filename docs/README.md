# DiffSinger 鈫?ggml 鎺ㄧ悊寮曟搸锛氭枃妗ｇ储寮?
鐩爣浠撳簱锛?https://github.com/KakaruHayate/diffsinger.cpp-dev>銆傝皟鐮旇疆浜у嚭瑙佷笅锛?*瀹炵幇杩涘害瑙?[STATUS.md](STATUS.md)**锛圡0 楠ㄦ灦 + M1 duration 闃舵宸插鎷嶉€氳繃锛夈€?
## 涓绘枃妗?
| 鏂囨。 | 鍐呭 | 閫傚悎璇昏€?|
|---|---|---|
| [STATUS.md](STATUS.md) | 瀹炵幇鐘舵€侊細宸插畬鎴愭ā鍧椼€丱NNX 瀵规媿缁撴灉銆丟GUF 鎵撳寘娓呭崟銆佹湭瀹屾垚椤逛笌涓嬩竴姝?| 瀹炵幇鑰?/ 鍗忎綔鑰?|
| [RESEARCH_REPORT.md](RESEARCH_REPORT.md) | 璋冪爺鎶ュ憡锛氬畾鐗堛€佹ā鍨嬫竻鍗曘€侀€愰樁娈靛浘/绠楀姏/ONNX 瀹炴祴鍩虹嚎銆佺簿搴﹀悎鍚屻€佸姞閫熸満鍒躲€佸０鐮佸櫒锛坓sv.cpp 钃濇湰锛夈€乬gml 鏍堜笌绠楀瓙缂哄彛銆佸弬鑰冮」鐩€侀闄┿€佸緟纭闂 | 鍐崇瓥鑰?/ 鍏ㄤ綋 |
| [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) | 瀹炵幇鏂规锛氱洰鏍囬獙鏀躲€佸伐绋嬬粨鏋勩€侀€愰樁娈靛浘璁捐銆佹潈閲嶈浆鎹€佺簿搴?鍔犻€?缂撳瓨銆佽繍琛屾椂銆丄PI/OpenUtau銆佹祴璇曘€侀噷绋嬬锛圡0鈥揗6锛夈€侀闄╁洖閫€ | 瀹炵幇鑰?|
| [GGUF_FORMAT.md](GGUF_FORMAT.md) | 妯″瀷灏佽瑙勬牸 v2锛氭ā鍧楀寲 GGUF锛坙inguistic/dur/pitch/variance/acoustic/vocoder + manifest 1-to-many锛夈€乣model_config.json`锛堢被 HF config锛屽惈 variance ranges/rope_theta/flags锛夈€佸紶閲忓懡鍚?甯冨眬銆丆onvTranspose鈫抯ubpixel銆乨type 涓庢牎楠?| 瀹炵幇鑰?/ 妯″瀷杞崲 |

## 鍘熷璋冪爺浜х墿锛坄_research/`锛?
| 鏂囦欢 | 璇存槑 |
|---|---|
| `vocoder_lessons.md` | 鍓嶄綔 NSF-HiFiGAN ggml 鐨勮娉暀璁紙**鍘嗗彶鍙傝€?*锛涘０鐮佸櫒瀹炵幇浠?gsv.cpp 涓哄噯锛?|
| `prior_art.md` | 鍙傝€冮」鐩í鍚戣皟鐮旓紙gsv.cpp / audio.cpp / ggmlR / TTS.cpp / game.cpp 绛夛紝鍚鍙瘉锛?|
| `openutau_integration.md` | OpenUtau DiffSinger renderer 濂戠害銆丱NNX 璋冪敤璺緞銆丆 ABI 鑽夋銆佹ā鍨嬪寘鏄犲皠 |
| `upstream_verify.md` | 涓婃父瀹氱増鏍稿锛歅R #333 mu-law銆乣dur_type: rel`銆乧heckpoint鈫斾唬鐮佺姸鎬併€佸吋瀹圭煩闃?|
| `ggml_ops_matrix.md` | ggml 绠楀瓙/鍚庣瑕嗙洊鐭╅樀锛堟湰杞苟琛岃皟鐮旓紝瑙佹枃浠讹級 |
| `bench_ort3.py` / `ort_baseline.json` / `bench_acoustic_steps.py` | 鏈満 ONNX Runtime CPU/DML 鍒嗛樁娈靛熀绾匡紙鍚?acoustic 10/20 姝ワ級 |
| `rr_check.py` | 楠岃瘉 `dur_type: rel` 涓?RhythmRegulator 閲嶅綊涓€鍖栨槸鍚﹀啑浣欙紙缁撹锛氬彧闇€鏁存暟鍖栵級 |
| `flops_model.py` | 瑙ｆ瀽绠楀姏妯″瀷锛圙MAC/20 s锛?|
| `inspect_*.py` / `ckpt_shapes.json` / `inventory.py` | ONNX 鍥?鏉冮噸缁撴瀯鏍稿鑴氭湰涓庢暟鎹?|

## 鍏抽敭缁撹閫熻

1. 鍙傝€冩潈閲?= `merge/pr-333-mulaw @ 51ec5a4` + MODEL1116 checkpoints锛涘畼鏂?`artifacts/` 宸茬粰鍑?4 闃舵 ONNX 鎷嗗垎锛屽紩鎿庢寜姝ゅ缓妯★紱閰嶇疆鐢?**`model_config.json`锛堢被 HF config锛?*锛屾潈閲嶆寜 **linguistic/dur/pitch/variance/acoustic/vocoder 妯″潡鍖?GGUF** 缁勭粐锛堟敮鎸?1-to-many锛夈€?2. 鏈満 ONNX 鍩虹嚎锛?0 s 闊抽锛宎coustic 榛樿 20 姝ャ€佸叾瀹?10 姝ワ級锛欴ML 鈮?1.32 s锛坅coustic 693 / variance 326 / vocoder 272 / duration 30 ms锛夛紝CPU 鈮?18.1 s銆?3. ggml 鏍堣窡闅?**gsv.cpp**锛歭lama.cpp @ `f0c41e0` + 334 KB 鎬昏ˉ涓侊紙鍚?GRU銆丆ONV_DIRECT_1D銆丩AYERNORM_AFFINE 绛夛級锛涘０鐮佸櫒 = subpixel M=3 + `conv_direct_1d_fused`锛実sv 瀹炴祴 3.4 s 闊抽 **68 ms**锛圤NNX 114 ms锛夈€?4. 绮惧害锛?*浠呭０鐮佸櫒 f32 绾㈢嚎**锛?*闈炲０鐮佸櫒榛樿 f16 鏉冮噸 + f32 璁＄畻**锛圥1锛夛紝f16 婵€娲?q8/q4/coopmat2 鍙仛瀹為獙锛堣缁?16-mixed + Triton fp16 kernel锛夈€?5. 鍔犻€燂細20 姝ュ崟鍥惧睍寮€銆乧onditioner cache銆丟RU Vulkan銆丼oftSignGLU 铻嶅悎銆乸ipeline cache锛?*cache-dit 榛樿鍏筹紝鍙傛暟闇€閽堝 LynxNet2 閲嶆壂**锛涘櫔澹扮敱寮曟搸 seed 绠＄悊銆?6. 瀹炵幇鎸夊ぇ妯″潡鍒嗘锛坒s2 encoder 鈫?duration 鈫?stretch/GRU 鈫?LYNXNet2 鈫?ConvNeXt 鈫?reflow 鈫?variance 鈫?acoustic 鈫?vocoder锛夛紝姣忔鐙珛瀵规媿銆?7. 楠屾敹寤鸿锛歏ulkan 绔埌绔?鈮?2.0 s锛堝啿鍒?1.5 s锛沜ache-dit 鍙€夊紑鍚悗 鈮?.2 s锛夈€丆PU 鈮?18 s锛涘０鐮佸櫒 Vulkan 鈮?450 ms銆俶acOS 璧?Vulkan(MoltenVK)锛屾湰鏈熶笉鍋?Metal銆?

## 本地依赖配置（仓库不含权重与本地路径）

仓库只提交源码；参考权重、llama.cpp 源码树和测试数据都通过环境变量/CMake 变量指定：

```powershell
# 1) 打补丁的 llama.cpp + ggml 源码树（configure 前设置，或用 -DDIFFSINGER_LLAMA_DIR=...）
$env:DS_LLAMA_DIR = "<path-to-llama.cpp-with-ggml-audio-patch>"

# 2) 参考权重包根目录（含 checkpoints/ 与 artifacts/），Python 工具链使用
$env:DS_WEIGHTS_DIR = "<path-to-reference-weights>"

# 3) 可选：外部 mix-ln ONNX（仅结构分析脚本用）
$env:DS_MIXLN_ONNX = "<path-to-mixln-onnx>"
```

`tools/ds_paths.py` 统一解析这些位置；全部 Python 工具（`convert_*.py`、`make_*_case.py`、
`bench_*.py`、`ref_*.py`）在缺少 `DS_WEIGHTS_DIR` 时会给出明确报错，不再内置本机绝对路径。
