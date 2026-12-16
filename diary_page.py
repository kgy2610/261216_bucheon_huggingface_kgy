"""생성된 그림 + 한국어 일기 본문을 '초등학생 그림일기' 한 장으로 합성한다."""
import os
from datetime import date

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "C:/Windows/Fonts/malgun.ttf",           # Windows 맑은 고딕
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
]

PAGE_W = 640
MARGIN = 40
LINE_H = 44
CHARS_PER_LINE = 20   # 원고지 느낌으로 한 줄 글자 수 고정


def _font(size: int):
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _wrap(text: str) -> list[str]:
    lines = []
    for para in text.splitlines() or [""]:
        para = para.strip()
        while len(para) > CHARS_PER_LINE:
            lines.append(para[:CHARS_PER_LINE])
            para = para[CHARS_PER_LINE:]
        lines.append(para)
    return lines


def compose(image: Image.Image, diary: str, mood_label: str, diary_date: str | None = None):
    diary_date = diary_date or date.today().strftime("%Y년 %m월 %d일")
    lines = _wrap(diary)
    img_size = PAGE_W - 2 * MARGIN
    header_h = 70
    text_h = max(len(lines), 4) * LINE_H + 30
    page_h = MARGIN + header_h + img_size + 20 + text_h + MARGIN

    page = Image.new("RGB", (PAGE_W, page_h), "#fffdf5")
    draw = ImageDraw.Draw(page)
    f_head, f_body = _font(24), _font(26)

    # 머리 칸: 날짜 / 기분
    y = MARGIN
    draw.rectangle([MARGIN, y, PAGE_W - MARGIN, y + header_h - 10], outline="#555", width=2)
    draw.text((MARGIN + 15, y + 18), f"날짜: {diary_date}", font=f_head, fill="#222")
    draw.text((PAGE_W // 2 + 40, y + 18), f"기분: {mood_label}", font=f_head, fill="#222")

    # 그림 칸
    y += header_h
    page.paste(image.resize((img_size, img_size)), (MARGIN, y))
    draw.rectangle([MARGIN, y, MARGIN + img_size, y + img_size], outline="#555", width=2)

    # 글 칸 (줄 공책)
    y += img_size + 20
    box_bottom = y + text_h
    draw.rectangle([MARGIN, y, PAGE_W - MARGIN, box_bottom], outline="#555", width=2)
    ty = y + 15
    for i in range(max(len(lines), 4)):
        if i < len(lines):
            draw.text((MARGIN + 15, ty + 6), lines[i], font=f_body, fill="#1a1a1a")
        ty += LINE_H
        if ty < box_bottom - 5:
            draw.line([MARGIN + 10, ty, PAGE_W - MARGIN - 10, ty], fill="#c9c2b0", width=1)
    return page
