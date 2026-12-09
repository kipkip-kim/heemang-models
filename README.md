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

---

# heemang-models (English)

Model files downloaded by the Heemang photo app. FP16 conversion of SCUNet `real_psnr` (from Heliosoph/scunet-onnx rev 6d11417, originally cszn/SCUNet) made with onnxconverter-common `convert_float_to_float16(keep_io_types=True)`; no other changes. Licenses of the source repositories are included.
