# heemang-models

희망(Heemang) 사진 프로그램이 받아 쓰는 AI 모델 파일을 두는 곳입니다. 코드나 사진은 없습니다.
파일은 폴더 안에 그대로 있고, 프로그램은 커밋까지 정해 둔 주소에서 받은 뒤 sha256 이 맞을 때만 씁니다. 그래서 파일을 바꾸면 새 이름의 폴더로 더합니다(있는 파일은 고치지 않음).

## scunet-fp16 (AI 노이즈 제거, 반정밀 판)

| 파일 | 바이트 | sha256 |
| --- | --- | --- |
| `scunet-fp16/scunet_color_real_psnr_fp16.onnx` | 3835503 | `a99ff0c34882cb02f4364740d19c23eafc77b55752145caf7cf21893af850229` |
| `scunet-fp16/scunet_color_real_psnr_fp16.onnx.data` | 36508416 | `4906cd25f9aeb1210795c008b226d31ce430e9d7d6b866c43142cd8dd029775a` |

- 출처: SCUNet (Kai Zhang 외, https://github.com/cszn/SCUNet) 의 `real_psnr` 가중치를 ONNX 로 내보낸 [Heliosoph/scunet-onnx](https://huggingface.co/Heliosoph/scunet-onnx) (리비전 `6d11417`) 의 `scunet_color_real_psnr.onnx`.
- 바꾼 것: `onnxconverter-common` 의 `convert_float_to_float16(keep_io_types=True)` 로 가중치와 계산을 반정밀(fp16)로 바꿈. 입력·출력은 그대로 float32 `[1,3,H,W]`, 0–1 RGB. 그 밖에는 바꾸지 않음.
- 허가: 원본 ONNX 저장소의 LICENSE(MIT, `LICENSE-SCUNet-onnx.txt`), 원저자 저장소의 LICENSE(Apache-2.0, `LICENSE-SCUNet-upstream.txt`) 를 함께 둡니다.


## subject (피사체 선택, 계산을 묶은 판)

| 파일 | 바이트 | sha256 |
| --- | --- | --- |
| `subject/subject-web768v-436da64.onnx` | 96854910 | `436da64dba3e86dbfd247b201bff071c104d3e385f19c2fa1a19a3d8b85a97c7` |

- 출처: BiRefNet_lite (ZhengPeng7, https://github.com/ZhengPeng7/BiRefNet) 를 브라우저용 ONNX 로 내보낸 [clevr-tools/birefnet-lite-web](https://huggingface.co/clevr-tools/birefnet-lite-web) (리비전 `f01535d`) 의 `birefnet_lite_768_fp16w.onnx` (sha256 `120ac2a3a0830a7156b5a3074d07000e0220def3b9ca68d55626b6c90a5e9b61`).
- 바꾼 것: 무게(가중치)는 그대로. 좌표 번호 Cast 1,200개를 32비트로, 이웃 픽셀을 읽는 같은 계산들을 묶어(노드 27,551 → 6,551) WebGPU 에서 빠르게. 합산 순서는 유지. 만드는 스크립트는 희망 저장소 `scripts/subject-model/convert.py` (같은 원본이면 같은 바이트). 사진 240장에서 원본과 마스크가 바이트까지 같음을 확인.
- 허가: 원저자 저장소의 LICENSE(MIT, `LICENSE-BiRefNet.txt`), 브라우저판 저장소의 LICENSE(MIT, `LICENSE-birefnet-lite-web.txt`) 를 함께 둡니다.

## coreml-mac (맥 전용 가속, 애플 CoreML 형식)

맥(macOS 14 이상)에서 그래픽 칩으로 바로 계산하려고 형식만 바꾼 것입니다. 모델마다 두 파일 — `.mlmodel`(= `.mlpackage` 의 `Data/com.apple.CoreML/model.mlmodel`)과 `.weights`(= `weights/weight.bin`). 프로그램이 받은 뒤 `.mlpackage` 로 맞춰 조립해 기기에서 컴파일합니다. 입력 `image`·출력 `out`, 둘 다 float32 NCHW, 계산은 반정밀(fp16).

| 파일 | 바이트 | sha256 |
| --- | --- | --- |
| `coreml-mac/denoise-scunet-c7c7ba0.mlmodel` | 22908827 | `c7c7ba0145ee2c23c4dfc6ccee3054f829055f2ecdd6286be14aef8828a661b4` |
| `coreml-mac/denoise-scunet-c7c7ba0.weights` | 35928384 | `87d97c134963b416a999d962b748f09cb86f07fa0f2d2df8e4af22ca7a7e478c` |
| `coreml-mac/denoise-scunet384-d7007c4.mlmodel` | 13162061 | `d7007c483f29c4a5d020e45004b1d31bc12dc4e19f0f1184f80cc7bba729fee2` |
| `coreml-mac/subject-768-15b0332.mlmodel` | 2503999 | `15b0332acefb724a03e771c8bf597156d9ec4151a55981239afd0120e776b84f` |
| `coreml-mac/subject-768-15b0332.weights` | 94384432 | `4ebc85e801c840271d27c908cf3ae610cd89a3a602df36ef0a4fc9aca827d477` |
| `coreml-mac/sky-320-382cdd2.mlmodel` | 248226 | `382cdd2c1878ae582bb06247dde580872e0620023600e63c512eff75bb14dc34` |
| `coreml-mac/sky-320-382cdd2.weights` | 87977280 | `432cc9d7de9c19b9c9ba8309af3f120cfa9df5d273263a6269233cc61f60c869` |

- 노이즈 제거: SCUNet `scunet_color_real_psnr.pth`(cszn/SCUNet, Apache-2.0) 를 PyTorch 2.7 → coremltools 9.0 으로 바로 변환, 512 고정. 밀린 창 마스크를 미리 계산한 상수로 둔 것 말고는 원본 그대로. 원본 ONNX 판과 24MP 한 장 차이 최대 0.18/255. `denoise-scunet384-d7007c4.mlmodel` 은 같은 변환을 384 고정으로 한 것(Dec 21, 맥 메모리 −36%·시간 같음 — 희망 `docs/perf/2026-12-21-mac-denoise-tiles.md`). 무게는 512 와 바이트까지 같아 `denoise-scunet-c7c7ba0.weights` 를 함께 쓴다.
- 피사체: 위 `subject/subject-web768v-436da64.onnx` 를 onnx2torch → coremltools 로, 첫 출력(로짓)만. 점검 사진 18장에서 마스크 겹침 0.986–0.9999.
- 하늘: skyseg(xiongzhu666/Sky-Segmentation-and-Post-processing, MIT — `LICENSE-skyseg.txt`; JianyuanWang/skyseg 에 올린 ONNX `3ba8c6d`) 를 같은 길로, 첫 출력(확률)만, 320 고정. 18장 겹침 0.98–1.0.
- 변환 스크립트: 희망 저장소 `scripts/coreml-models/`.

---

# heemang-models (English)

Model files downloaded by the Heemang photo app. FP16 conversion of SCUNet `real_psnr` (from Heliosoph/scunet-onnx rev 6d11417, originally cszn/SCUNet) made with onnxconverter-common `convert_float_to_float16(keep_io_types=True)`; no other changes. Licenses of the source repositories are included.

Subject model: `subject/subject-web768v-436da64.onnx` is clevr-tools/birefnet-lite-web rev f01535d (`birefnet_lite_768_fp16w.onnx`, BiRefNet_lite by ZhengPeng7) with weights untouched: 1,200 index Casts changed to int32 and repeated neighbour-sampling ops batched (27,551 → 6,551 nodes), summation order kept. Masks matched the source byte-for-byte on 240 photos. MIT licenses of both source repositories are included.

CoreML (macOS 14+) folder `coreml-mac/`: SCUNet real_psnr (converted from the original PyTorch weights), the subject model above and skyseg, converted with coremltools 9.0 to ML Program (fp16 compute, float32 `image`/`out`). Each model is split into the package's `model.mlmodel` and `weights/weight.bin`; the app reassembles and compiles on device. No retraining; licenses of the sources apply (Apache-2.0 / MIT, `LICENSE-skyseg.txt` added).
