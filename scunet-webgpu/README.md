# 윈도우용 SCUNet 노이즈 제거

2026년 12월 23일에 희망이 이 저장소의 [반정밀 판](../README.md#scunet-fp16-ai-노이즈-제거-반정밀-판)을 WebGPU에 맞게 변환했습니다. 원본은 Kai Zhang 외의 [SCUNet](https://github.com/cszn/SCUNet) real_psnr를 [Heliosoph](https://huggingface.co/Heliosoph/scunet-onnx/tree/6d11417)가 ONNX로 옮긴 것입니다.

- 파일은 `denoise-scunet-5a0918a.onnx` 한 개이며 크기는 61,246,379바이트입니다.
- SHA-256은 `5a0918a8bbdd16f5f324849c65bfaa437e17c73ea21fcab5ceaf4a4f6f68e66b`입니다.
- 입력과 출력은 0–1 RGB, float32 [1,3,512,512]입니다. 학습 가중치는 유지하고 크기와 마스크를 미리 계산했습니다. Einsum 56개를 MatMul 56개와 Transpose 28개로 표현하고 가중치를 한 파일에 담았습니다.
- [ONNX 판 MIT 허가문](../LICENSE-SCUNet-onnx.txt)과 [원저자 Apache-2.0 허가문](../LICENSE-SCUNet-upstream.txt)을 함께 제공합니다.
