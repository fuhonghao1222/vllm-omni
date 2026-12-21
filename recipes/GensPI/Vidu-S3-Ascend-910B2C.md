# Vidu S3 Avatar Mini streaming on Ascend 910B2C and 910B4

> Experimental: this profile has not yet been validated end to end on the
> current branch. Treat its output and real-time factor as unverified until a
> clean 721-frame playable run is recorded.

## Hardware and operating mode

Use eight Ascend 910B2C or 910B4 devices for a single
721-frame Avatar Mini session. Ranks 0–3 run the Refiner and LightVAE.
Ranks 4–7 run the Backbone for the next window while the current
window is refined and decoded. The profile uses INT8 Backbone and Refiner
weights with BF16 activations in the accelerated Ascend projections.
The Refiner keeps its video projection weights contiguous and passes
transposed views to native matrix multiplication. The standard W8A8
path is unchanged. The Backbone leader applies the Refiner's
FP32 latent upscaler before handing each window to the Refiner.

The deployment uses an HCCL point-to-point transfer for the FP32 latent
buffers and reuses the Backbone's packed history within each window. It also
caches Refiner RoPE phases and selectors for repeated window shapes. The
Backbone leader applies noise with the Refiner's original per-frame seeds
and FP32 arithmetic before sending each window. Set
`experimental_avatar_device_latent_bridge`, `experimental_avatar_pack_history`
`experimental_avatar_precompute_refiner_noise`, or
`experimental_avatar_refiner_cache_positions` to `false` in
`model_config` to measure the corresponding change in isolation.

For a single-card Mini Avatar deployment, the existing Mini pipeline accepts
`experimental_avatar_pack_history` and
`experimental_avatar_refiner_cache_positions` in `model_config`. It keeps
the configured checkpoints, diffusion schedule, history length and Refiner.

## Serve

Prepare the Avatar Mini snapshot using the [Vidu S3 weight layout](Vidu-S3-Ascend.md#prepare-a-local-snapshot).
Use the [A2 runtime for the main branch](../../docs/getting_started/installation/npu/npu.inc.md)
and expose the selected eight devices. Point
`VIDU_MODEL` to the prepared local Avatar Mini snapshot and
`VIDU_ASSETS` to the official Vidu S3 samples' `assets` directory.

```bash
vllm serve "$VIDU_MODEL" --omni --host 127.0.0.1 --port 8000 \
  --model-class-name ViduS3AscendAvatarPipeline \
  --deploy-config vllm_omni/deploy/vidu_s3_avatar_a2.yaml \
  --allowed-local-media-path "$VIDU_ASSETS"
```

## Verify the WebSocket stream

Send the official portrait, prerecorded driving audio and prompt timeline
to `/v1/realtime/video`. The request streams H.264/AAC fMP4 as each
0.5-second output window finishes. Submit the whole prompt timeline with
`session.start` for this deployment.

```bash
export VIDU_ASSETS
VIDU_BACKBONE_PRESET=384
VIDU_SIZE=576x1024
params=$(python3 - "$VIDU_BACKBONE_PRESET" <<'PY'
import json
import os
import sys
from pathlib import Path

assets = Path(os.environ["VIDU_ASSETS"]).resolve()
print(json.dumps({
    "image_path": str(assets / "avatar_example_image.png"),
    "audio_path": str(assets / "avatar_example_audio.wav"),
    "backbone_resolution": sys.argv[1],
    "video_codec_options": {"preset": "ultrafast", "tune": "zerolatency", "threads": "4"},
}))
PY
)
python3 examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --host 127.0.0.1 --port 8000 --model "$VIDU_MODEL" \
  --prompt "$(cat "$VIDU_ASSETS/avatar_example_prompt.json")" \
  --size "$VIDU_SIZE" --num-frames 721 --fps 24 --seed 42 --extra-params "$params" \
  --output avatar.mp4
ffprobe -v error -count_frames -show_streams avatar.mp4
```

For the official portrait, backbone preset `384` produces a 576 × 1024
clip and `512` produces a 768 × 1376 clip. Set `VIDU_SIZE=768x1376` for preset
`512`. The first decoded window must fit
the request's output buffer. Send `session.stop` to stop an active request.
The workers check for cancellation before each window. For warm measurements,
send one request before counting subsequent requests. Divide the wall time
from `session.start` to `session.done` by `721 / 24` to compute the
real-time factor.
