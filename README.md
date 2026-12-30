# Vidu S3 Avatar Mini on one Ascend A2

[Measurements](metrics.json) compare upstream (A) with the opt-in refiner (F). Each suffix identifies a paired single-device trial. Three 910B2C devices ran independently. Each process generated one warmup and one timed clip. The final code ran after the base and additional controls on each device. This order may affect timings. There is only one prompt and seed. Generated MP4 files were inspected locally. Network upload restrictions prevented attaching them.

## Reproduce

Use the [Vidu S3 snapshot layout](https://github.com/vllm-project/vllm-omni/blob/a32a4967021253f85baef260ae0c76f1ba8be149/recipes/GensPI/Vidu-S3-Ascend.md) with the INT8 Avatar Mini and refiner checkpoints. Mount the snapshot at `/models/Vidu-S3` and the [official example assets](https://github.com/shengshu-ai/Vidu-S3/tree/c03189aacaf4aed85d3cb26ef35ddae150c3086f/assets) at `/assets`. The driver uses the full ten-segment prompt timeline, image and audio. Set a different writable `/out` for each process. Use a single visible A2, BF16 eager execution, Ulysses degree 1, concurrency 1, seed 42, backbone preset 512 and 721 frames. No profiling.

- Base `a32a4967021253f85baef260ae0c76f1ba8be149`, candidate `2a5d623327b04357bb94edc87ec49adcef1be779`.
- Image `quay.io/ascend/vllm-omni:nightly-20261225-c32f2f5`, torch 2.13.0+cpu, torch-npu 2.13.0.post1, vLLM 0.35.0+empty, vLLM-Ascend 0.30.0.post2.dev232+ge1ee54b6c, MindIE-SD 3.3.4.
- Mount the selected checkout at `/src`. For this older vLLM image only, both copies delayed the unused paged-KV import of `plan_kv_cache` to its call site and omitted the deferred type-only `KVCacheLayerConfig` import in `diffusion/diffusion_kv/initialization.py`. This offline dense workload does not use paged KV. The compatibility changes are outside the PR.
- Set `ASCEND_RT_VISIBLE_DEVICES` to the assigned physical device, `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `HCCL_OP_EXPANSION_MODE=AIV`, `OMP_NUM_THREADS=8`, `HF_HUB_OFFLINE=1`, `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` and `ASCEND_CUSTOM_OPP_PATH` to the installed MindIE-SD aie_ascendc vendor directory. Leave `MINDIE_SD_FA_TYPE` unset.

Use a fresh process and output directory for each command. Copy the measured 1.mp4 to A.mp4 or F.mp4 before comparing. The optional third invocation checks the default with both the same input and the same seed.

```bash
export PYTHONPATH="/src:${PYTHONPATH}"
python3 -u bench.py A 2  # upstream
python3 -u bench.py R 2  # PR, refiner enabled
python3 -u bench.py A 1  # PR, switch omitted, produces 0.mp4
bash compare.sh A.mp4 F.mp4 comparison
```

Wall time covers Omni.generate through return of the encoded MP4, excluding saving to disk. Peak device memory was sampled with npu-smi about once a second during generation. The request boundary is estimated from completion time and measured duration. The output has 721 H.264 frames at 768 × 1376, 24 FPS and a 48 kHz AAC track. The comparison checks frame timestamps, decoded frame hashes, PSNR, SSIM and signed 16-bit PCM SHA-256. These metrics measure drift against the same-device baseline. No matched official GPU golden output was available.
