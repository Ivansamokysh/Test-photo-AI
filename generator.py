import torch
from diffusers import StableDiffusionXLPipeline
from typing import Optional, Callable

def generate_image(
    prompt: str,
    negative_prompt: str = "blurry, low quality, worst quality",
    model_id: str = r"E:\AI Model\huggingface\hub\models--stabilityai--stable-diffusion-xl-base-1.0\snapshots\462165984030d82259a11f4367a4eed129e94a7b",
    lora_path: Optional[str] = None,
    lora_scale: float = 0.8,
    width: int = 1024,
    height: int = 1024,
    steps: int = 30,
    guidance_scale: float = 7.5,
    seed: Optional[int] = None,
    precision: str = "float32",
    output_path: str = "result.png",
    progress_callback: Optional[Callable[[int, int], None]] = None
):
    # ---------------- DEVICE ----------------
    device = "cpu"

    # ---------------- DTYPE ----------------
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16
    }
    dtype = dtype_map[precision]

    # ---------------- PIPELINE ----------------
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        variant="fp16" if precision != "float32" else None,
        use_safetensors=True
    )

    pipe = pipe.to(device)
    pipe.enable_attention_slicing()

    # ---------------- LoRA ----------------
    if lora_path:
        pipe.load_lora_weights(lora_path)
        pipe.fuse_lora(lora_scale)

    # ---------------- SEED ----------------
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    # ---------------- CALLBACK ----------------
    def callback(step: int, timestep: int, latents):
        if progress_callback:
            progress_callback(step + 1, steps)

    # ---------------- GENERATION ----------------
    with torch.autocast(device_type=device, dtype=dtype):
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
            callback=callback,
            callback_steps=1
        )

    image = result.images[0]
    image.save(output_path)
