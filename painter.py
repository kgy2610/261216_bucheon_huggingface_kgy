"""영어 프롬프트 → 그림 생성 (stabilityai/sd-turbo, Stability AI Community License).

Powered by Stability AI.
sd-turbo는 1~4 step, guidance_scale=0.0 으로 사용하도록 설계된 모델이다.
프롬프트 조립은 prompt_builder.py, 색감 보정은 mood_filter.py 담당.
"""
import torch
from diffusers import AutoPipelineForText2Image

MODEL_ID = "stabilityai/sd-turbo"


class Painter:
    def __init__(self, device: str = "cpu"):
        self.device = device
        if device == "cuda":
            self.pipe = AutoPipelineForText2Image.from_pretrained(
                MODEL_ID, torch_dtype=torch.float16, variant="fp16"
            )
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            if vram_gb < 6:
                # 저용량 GPU(예: 3GB): 필요한 부분만 GPU에 올려 메모리 부족 방지
                self.pipe.enable_model_cpu_offload()
            else:
                self.pipe.to("cuda")
            self.pipe.enable_attention_slicing()
        else:
            self.pipe = AutoPipelineForText2Image.from_pretrained(
                MODEL_ID, torch_dtype=torch.float32
            ).to("cpu")

    @property
    def tokenizer(self):
        return self.pipe.tokenizer

    def paint(self, prompt: str, seed: int, steps: int = 2):
        generator = torch.Generator("cpu").manual_seed(int(seed))
        return self.pipe(
            prompt=prompt,
            num_inference_steps=int(steps),
            guidance_scale=0.0,
            width=512,
            height=512,
            generator=generator,
        ).images[0]
