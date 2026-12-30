# Generated Vidu S3 Avatar Mini samples on Ascend A2

The measured MP4s are generated outputs. Their checksums and paired quality metrics are included in [metrics.json](metrics.json). Video files could not be uploaded. Recreate them with the commands below. Each pair uses one physical Ascend 910B2C (64 GiB) with a fresh process for each configuration. The three pairs ran concurrently.

| Pair | Base | Candidate | Execution order |
| --- | --- | --- | --- |
| Refiner | AR | R | AR then R |
| Backbone | AB | B | B then AB |
| Both | AD | D | AD then D |

Name the first measured output (`1.mp4`) from each process after its run ID before comparing the files. Each set of three measured outputs had identical hashes within its own arm. A separate head run with both options omitted matched the base MP4 byte for byte.

## Reproduce

Use the [Vidu S3 snapshot layout](https://github.com/vllm-project/vllm-omni/blob/a32a4967021253f85baef260ae0c76f1ba8be149/recipes/GensPI/Vidu-S3-Ascend.md) with the INT8 Avatar Mini and refiner checkpoints. Mount the snapshot at `/models/Vidu-S3` and the [official example assets](https://github.com/shengshu-ai/Vidu-S3/tree/c03189aacaf4aed85d3cb26ef35ddae150c3086f/assets) at `/assets`. The driver uses the first prompt entry, image and audio. Set a different writable `/out` for each process. Use a single visible A2, BF16 eager execution, Ulysses degree 1, concurrency 1, seed 42, backbone preset 512 and 121 frames. No profiling.

- Base `a32a4967021253f85baef260ae0c76f1ba8be149`, candidate `29b3d4bcdd769ca43d301c6bbf464cedf858dd85`.
- Image `quay.io/ascend/vllm-omni:nightly-20261225-c32f2f5`, torch 2.13.0+cpu, torch-npu 2.13.0.post1, vLLM 0.35.0+empty, vLLM-Ascend 0.30.0.post2.dev232+ge1ee54b6c, MindIE-SD 3.3.4.
- Mount the selected checkout at `/src`. For this older vLLM image only, both copies delayed the unused paged-KV import of `plan_kv_cache` to its call site and omitted the deferred type-only `KVCacheLayerConfig` import in `diffusion/diffusion_kv/initialization.py`. This offline dense workload does not use paged KV. The compatibility changes are outside the PR.
- Set `ASCEND_RT_VISIBLE_DEVICES` to the assigned physical device, `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `HCCL_OP_EXPANSION_MODE=AIV`, `OMP_NUM_THREADS=8`, `HF_HUB_OFFLINE=1`, `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` and `ASCEND_CUSTOM_OPP_PATH` to the installed MindIE-SD aie_ascendc vendor directory. Leave `MINDIE_SD_FA_TYPE` unset.

```bash
export PYTHONPATH="/src:${PYTHONPATH}"
python3 -u bench.py A 4  # base, one run per pair
python3 -u bench.py R 4  # candidate, refiner only
python3 -u bench.py B 4  # candidate, backbone only
python3 -u bench.py D 4  # candidate, both
bash compare.sh AR.mp4 R.mp4 refiner
bash compare.sh AB.mp4 B.mp4 backbone
bash compare.sh AD.mp4 D.mp4 both
```

Time covers `Omni.generate` through return of the encoded MP4, excluding saving to disk. The first call warms up each process. The remaining three calls are reported separately in [metrics.json](metrics.json). Peak HBM is sampled with npu-smi over the process lifetime, including startup and warmup. PSNR and SSIM use decoded video and paired PCM checks use signed 16-bit samples. These are same-device comparisons on one example. No official GPU Golden was available. Timing and sample quality may differ with other prompts, resolutions or history lengths.

## Dispatch check

A separate instrumented smoke run with both flags enabled and stage residency disabled recorded 768 backbone and 240 refiner calls. The measured runs omitted instrumentation. Backbone Q/KV counts included 1032/1654 and 3096/4767, 7863, 10959, 14055, 17151, 20247 and 23343. Refiner self-attention used 16537 and 16539 tokens.
