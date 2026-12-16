"""감정별 색감 후처리 (PIL). 프롬프트를 쓰지 않으므로 토큰 사용량 0.

모델이 분위기 문구를 약하게 반영하더라도, 생성 후 색감을 직접 보정해
감정이 그림에 반드시 드러나도록 한다. 효과 세기는 감정 점수(0~1)에 비례.
"""
from PIL import Image, ImageEnhance

# 감정: (채도, 밝기, 대비, 색조 RGB, 색조 섞는 비율)
GRADES = {
    "joy":      (1.30, 1.08, 1.05, (255, 196, 110), 0.12),
    "sadness":  (0.55, 0.92, 0.95, (80, 115, 200),  0.22),
    "anger":    (1.15, 0.97, 1.25, (215, 55, 35),   0.16),
    "fear":     (0.75, 0.72, 1.15, (35, 35, 85),    0.22),
    "surprise": (1.40, 1.05, 1.10, (255, 120, 220), 0.08),
    "disgust":  (0.80, 0.92, 1.00, (105, 140, 55),  0.20),
    "neutral":  (1.00, 1.00, 1.00, None,            0.00),
}


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def apply_mood(img: Image.Image, emotion: str, strength: float = 1.0) -> Image.Image:
    """strength: 0이면 원본, 1이면 최대 보정. 보통 감정 점수를 그대로 넣는다."""
    sat, bri, con, tint, alpha = GRADES.get(emotion, GRADES["neutral"])
    t = max(0.0, min(1.0, strength))
    out = img.convert("RGB")
    out = ImageEnhance.Color(out).enhance(_lerp(1.0, sat, t))
    out = ImageEnhance.Brightness(out).enhance(_lerp(1.0, bri, t))
    out = ImageEnhance.Contrast(out).enhance(_lerp(1.0, con, t))
    if tint and alpha > 0:
        overlay = Image.new("RGB", out.size, tint)
        out = Image.blend(out, overlay, alpha * t)
    return out
