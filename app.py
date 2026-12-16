"""AI 그림일기 — 한국어 일기를 쓰면 감정을 읽고 그림일기를 그려준다.

모델 3개:
  1) Helsinki-NLP/opus-mt-ko-en          번역 (Apache-2.0)
  2) SamLowe/roberta-base-go_emotions    감정 분류 (MIT)
  3) stabilityai/sd-turbo                이미지 생성 (Stability AI Community License)

Powered by Stability AI
"""
import gradio as gr
import torch

from diary_page import compose
from emotion import EMOTION_GROUPS, LABEL_FACES, EmotionClassifier, dominant, face_for, top_label
from mood_filter import apply_mood
from painter import Painter
from prompt_builder import MAX_CONTENT_TOKENS, STYLES, build_prompt, count_tokens
from translator import Translator, split_sentences

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[AI 그림일기] device = {DEVICE}")

# 텍스트 모델은 작으니 CPU에 두고, GPU 메모리는 그림 모델에 양보한다.
translator = Translator("cpu")
emotion_clf = EmotionClassifier("cpu")
painter = Painter(DEVICE)
print("[AI 그림일기] 모델 로딩 완료")


def chunk(items: list, n: int) -> list[list]:
    """문장 목록을 n개 장면으로 고르게 나눈다."""
    n = max(1, min(n, len(items)))
    size, rest = divmod(len(items), n)
    out, i = [], 0
    for k in range(n):
        j = i + size + (1 if k < rest else 0)
        out.append(items[i:j])
        i = j
    return out


def make_diary(diary: str, n_scenes: int, style: str, seed: int, steps: int, color_grade: bool = True):
    diary = (diary or "").strip()
    if not diary:
        raise gr.Error("일기를 먼저 써 주세요!")

    # 1) 문장 분리 + 번역
    ko_sents = split_sentences(diary)
    en_sents = translator.translate(ko_sents)

    tok_translate = translator.count_tokens(ko_sents)

    # 2) 감정 분류: 모든 문장을 AI 감정 모델로 분석 (28개 세부 라벨)
    res = emotion_clf.classify(en_sents)
    raw, per_sent, overall = res["raw"], res["per_sentence"], res["overall"]
    mood_key = dominant(overall)
    mood_name, mood_emoji, _, mood_style = EMOTION_GROUPS[mood_key]
    label_scores = {
        f"{EMOTION_GROUPS[k][1]} {EMOTION_GROUPS[k][0]}": round(v, 4) for k, v in overall.items()
    }

    table = []
    for i, (ko, en, sc) in enumerate(zip(ko_sents, en_sents, per_sent)):
        k = dominant(sc)
        lbl, lsc = top_label([raw[i]], k)
        table.append([
            ko, en,
            f"{EMOTION_GROUPS[k][1]} {EMOTION_GROUPS[k][0]} ({sc[k]:.0%})",
            f"{LABEL_FACES[lbl][0]} ({lbl}, {lsc:.0%})",
        ])

    # 3) 장면별 그림 생성 (각 장면은 해당 문장들의 감정으로 표정·분위기 결정)
    scenes = chunk(list(range(len(en_sents))), int(n_scenes))
    gallery, prompts = [], []
    tok_prompt = tok_prompt_full = 0
    for idx, scene in enumerate(scenes):
        scene_text = " ".join(en_sents[i] for i in scene)
        scene_scores = {
            k: sum(per_sent[i][k] for i in scene) / len(scene) for k in EMOTION_GROUPS
        }
        emo = dominant(scene_scores)
        emo_score = scene_scores[emo]
        # 표정: 장면 감정 그룹 안에서 AI가 가장 강하게 본 세부 라벨로 결정
        label, label_score = top_label([raw[i] for i in scene], emo)
        face = face_for(label, label_score)
        # 스타일+표정 앞배치 + 장면 키워드 추출: 75토큰 예산 안에서 조립
        prompt, n_tok, cut = build_prompt(
            painter.tokenizer, scene_text, style, face, EMOTION_GROUPS[emo][3],
        )
        tok_prompt += n_tok
        # 비교용: 키워드 추출 없이 번역문 전체를 넣었을 때의 토큰 수 (75를 넘으면 실제 생성 시에는 잘림)
        full = f"{STYLES[style]} of a {face}, {scene_text}, {EMOTION_GROUPS[emo][3]}, picture diary art"
        tok_prompt_full += count_tokens(painter.tokenizer, full)

        img = painter.paint(prompt, int(seed) + idx, int(steps))
        # 감정 점수에 비례한 색감 보정 (토큰 사용 0)
        if color_grade:
            img = apply_mood(img, emo, emo_score)
        gallery.append((img, f"장면 {idx + 1}: " + " ".join(ko_sents[i] for i in scene)))
        note = " ⚠️장면 일부 생략" if cut else ""
        prompts.append(f"[장면 {idx + 1}] ({n_tok}/{MAX_CONTENT_TOKENS} 토큰{note}) {prompt}")

    # 토큰 사용량 (현재 방식 vs 장면 키워드 추출 미사용 시)
    tok_emotion = emotion_clf.count_tokens(en_sents)
    usage = [
        ["① 번역 입력", tok_translate, tok_translate, "문장 전체 필요 (오역 방지)"],
        ["② 감정 모델 입력", tok_emotion, tok_emotion, "모든 문장을 AI가 분석"],
        ["③ 그림 프롬프트", tok_prompt, tok_prompt_full, "번역문 대신 장면 키워드만 사용"],
    ]
    total_now = sum(r[1] for r in usage)
    total_full = sum(r[2] for r in usage)
    saved = (1 - total_now / total_full) * 100 if total_full else 0
    usage.append(["합계", total_now, total_full, f"{saved:.0f}% 절감"])

    # 4) 첫 장면으로 그림일기 한 장 합성
    # (맑은 고딕에는 컬러 이모지가 없어 그림일기 이미지에는 글자만 넣는다)
    page = compose(gallery[0][0], diary, mood_name)

    summary = (
        f"## 오늘의 기분: {mood_emoji} {mood_name}\n"
        f"분위기: `{mood_style}`" + (" · 색감 보정 ON" if color_grade else "")
        + f"\n\n토큰 사용량 **{total_now}** (기존 방식 {total_full}, **{saved:.0f}% 절감**)"
    )
    return page, gallery, summary, label_scores, table, "\n".join(prompts), usage


EXAMPLES = [
    ["오늘은 친구들이랑 놀이공원에 갔다. 롤러코스터를 탔는데 정말 재밌었다! 저녁에는 불꽃놀이를 봤다.", 2, "크레용 그림일기", 42, 2, True],
    ["감기에 걸렸는데 목이 너무 아파서 힘들었다. 엄마가 끓여준 죽을 먹고 푹 잤다.", 2, "수채화", 11, 2, True],
    ["비가 와서 소풍이 취소됐다. 너무 슬펐다. 창밖만 바라보며 하루를 보냈다.", 1, "수채화", 7, 2, True],
    ["동생이 내 장난감을 망가뜨려서 화가 났다. 엄마한테 혼나서 더 속상했다. 그래도 밤에 같이 레고를 만들며 화해했다.", 3, "색연필", 123, 2, True],
]

with gr.Blocks(title="AI 그림일기") as demo:
    gr.Markdown(
        "# 📔 AI 그림일기\n"
        "한국어로 일기를 쓰면 **번역 → 감정 분석 → 그림 생성**을 거쳐 나만의 그림일기를 만들어 줍니다."
    )
    with gr.Row():
        with gr.Column(scale=1):
            diary_in = gr.Textbox(label="오늘의 일기", lines=8, placeholder="오늘 있었던 일과 기분을 적어 보세요.")
            with gr.Row():
                n_in = gr.Slider(1, 4, value=2, step=1, label="장면 수")
                steps_in = gr.Slider(1, 4, value=2, step=1, label="생성 단계 (높을수록 정교, 느림)")
            with gr.Row():
                style_in = gr.Dropdown(list(STYLES), value="크레용 그림일기", label="그림 스타일")
                seed_in = gr.Number(value=42, precision=0, label="시드")
            grade_in = gr.Checkbox(value=True, label="감정 색감 보정 (감정에 맞게 그림 색조 조절)")
            btn = gr.Button("그림일기 만들기 ✏️", variant="primary")
            gr.Examples(EXAMPLES, [diary_in, n_in, style_in, seed_in, steps_in, grade_in])
        with gr.Column(scale=1):
            page_out = gr.Image(label="완성된 그림일기", type="pil")
    with gr.Row():
        with gr.Column():
            summary_out = gr.Markdown()
            label_out = gr.Label(label="감정 분석 (일기 전체)", num_top_classes=7)
        gallery_out = gr.Gallery(label="장면별 그림", columns=2, height="auto")
    with gr.Accordion("토큰 사용량", open=False):
        usage_out = gr.Dataframe(headers=["단계", "현재 방식", "기존 방식", "비고"], wrap=True)
    with gr.Accordion("분석 상세 (번역 · 문장별 감정 · 프롬프트)", open=False):
        table_out = gr.Dataframe(headers=["원문", "번역", "감정 그룹", "세부 감정 (AI)"], wrap=True)
        prompt_out = gr.Textbox(label="이미지 생성 프롬프트", lines=4)

    gr.Markdown(
        "---\n**Powered by Stability AI** · 모델: "
        "[Helsinki-NLP/opus-mt-ko-en](https://huggingface.co/Helsinki-NLP/opus-mt-ko-en) (Apache-2.0) · "
        "[SamLowe/roberta-base-go_emotions](https://huggingface.co/SamLowe/roberta-base-go_emotions) (MIT) · "
        "[stabilityai/sd-turbo](https://huggingface.co/stabilityai/sd-turbo) (Stability AI Community License)"
    )

    btn.click(
        make_diary,
        [diary_in, n_in, style_in, seed_in, steps_in, grade_in],
        [page_out, gallery_out, summary_out, label_out, table_out, prompt_out, usage_out],
    )

if __name__ == "__main__":
    # server_port를 지정하지 않으면 7860부터 비어 있는 포트를 자동으로 찾는다.
    # 특정 포트를 쓰려면 환경변수 GRADIO_SERVER_PORT 로 지정.
    demo.launch(server_name="127.0.0.1", theme=gr.themes.Soft())
