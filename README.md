# Vidu S3 Avatar Mini on one Ascend 910B2C

These files document an offline comparison with the official Avatar example. Each directory contains all four request records, output hashes, and whole-card memory samples. The original MP4 files are not included. The video and audio tracks start at 0 and end at 10.041667 s. Each file has 241 frames at 24 fps, 768 x 1376, H.264 and AAC.

| Run | Text encoder offload | Median seconds | Peak MB |
| --- | --- | ---: | ---: |
| [Base](base/requests.json) | Original implementation | 84.380 | 58253 |
| [Default](off/requests.json) | Option omitted | 84.402 | 58253 |
| [Enabled](on/requests.json) | Enabled | 84.415 | 51321 |

Base 04e65ff07d60d47724294460e8a8561fd7cfe96f. Both candidate runs used 5335d11ac6dd91cf23f4a99d94b452f850b96d51. The subsequent commit 38565c2db7f77f0eb6601a65b652952e3f5466a9 adds tests and removes a comment.

The model was Vidu-S3 Avatar Mini with backbone resolution 512, seed 42, eager execution, resident models, local NPU text and DAC encoders, conditioning cache size 0, and a single sequential client. vLLM 0.36.0, torch 2.13.0+cpu, torch_npu 2.13.0.post1+dev20261216.

Request 0 was warmup. Requests 1 through 3 were timed around omni.generate. The time origin is the first memory sample in each process. For each request, include samples ending between file_end_s minus elapsed_s and file_end_s. File completion approximates the request end. The table shows the largest observed reading across measured requests. Sampling can miss transient peaks.

## Official input SHA-256

- avatar_example_image.png — 7b6e392bfb24a58c0ba01ff1b79ec1a3d94dcb64692231e2cd4f268507319aad
- avatar_example_audio.wav — 4f9c8f416790de5070a9a4d1c0ae0c788445b097316099ad85d6c9ef56b1a81d
- avatar_example_prompt.json — e1a98c4f38e696d5028f910304debeceba843a10e69a41d5020bdf63eb37b226
