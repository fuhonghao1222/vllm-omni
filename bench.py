import os, sys, time, json
from pathlib import Path

if __name__ == "__main__":
    import torch, torch_npu

    assert torch.npu.device_count() == 1 and torch.npu.get_device_name(0).startswith("Ascend910B")
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    import vllm_omni

    print(vllm_omni.__file__, torch.__version__, torch.npu.get_device_name(0))
    assert vllm_omni.__file__.startswith("/src/")
    arm = sys.argv[1]
    cfg = dict(model_variant="avatar-mini", text_encoder_device="npu:0", dac_device="cpu", keep_models_resident=True)
    if arm == "R":
        cfg["enable_refiner_laser_attention"] = True

    prompt = Path("/assets/avatar_example_prompt.json").read_text()
    omni = Omni(
        model="/models/Vidu-S3",
        model_config=cfg,
        task_type="avatar",
        enforce_eager=True,
        init_timeout=600,
        ulysses_degree=1,
    )
    try:
        for i in range(int(sys.argv[2])):
            params = OmniDiffusionSamplingParams(num_frames=721, seed=42)
            params.extra_args = dict(
                backbone_resolution="512",
                image_path="/assets/avatar_example_image.png",
                audio_path="/assets/avatar_example_audio.wav",
            )
            t = time.perf_counter()
            result = omni.generate(prompt, params, use_tqdm=False)
            elapsed = time.perf_counter() - t
            Path(f"/out/{i}.mp4").write_bytes(result[0].images[0])
            print("LATENCY", arm, i, elapsed, flush=True)
    finally:
        omni.close()
