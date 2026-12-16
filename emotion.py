"""감정 분류 (SamLowe/roberta-base-go_emotions, MIT / 데이터 go_emotions Apache-2.0).

모델은 28개 라벨(27 감정 + neutral)을 다중 라벨(sigmoid)로 출력한다.
- 7개 그룹으로 묶어 그림의 분위기·색감을 정하고 (그룹 점수 = 소속 라벨 중 최댓값)
- 28개 세부 라벨로 인물의 표정을 정한다.
  예) 같은 '슬픔'이라도 grief → 우는 아이, disappointment → 실망한 아이
"""
from transformers import pipeline

MODEL_ID = "SamLowe/roberta-base-go_emotions"

# 그룹: (한국어 이름, 이모지, 소속 go_emotions 라벨, 분위기 색감 문구)
# 분위기 문구는 토큰 절약을 위해 짧게 유지 (색감은 mood_filter 후처리가 보강)
EMOTION_GROUPS = {
    "joy": ("기쁨", "😊", [
        "joy", "amusement", "excitement", "gratitude", "love", "optimism",
        "pride", "relief", "admiration", "approval", "caring", "desire",
    ], "bright warm sunny colors"),
    "sadness": ("슬픔", "😢", [
        "sadness", "grief", "disappointment", "remorse", "embarrassment",
    ], "gloomy blue rainy tones"),
    "anger": ("화남", "😠", [
        "anger", "annoyance", "disapproval",
    ], "red stormy dramatic tones"),
    "fear": ("두려움", "😨", [
        "fear", "nervousness",
    ], "dark shadowy dim light"),
    "surprise": ("놀람", "😲", [
        "surprise", "realization", "confusion", "curiosity",
    ], "vivid sparkling colors"),
    "disgust": ("혐오", "🤢", [
        "disgust",
    ], "murky green tones"),
    "neutral": ("평온", "😐", [
        "neutral",
    ], "calm pastel colors"),
}

# 세부 라벨 → (한국어 이름, 그림 표정 문구). 프롬프트 맨 앞에 배치한다.
LABEL_FACES = {
    "admiration":     ("감탄", "admiring child, sparkling eyes"),
    "amusement":      ("재미", "laughing child having fun"),
    "anger":          ("분노", "furious angry child, clenched fists"),
    "annoyance":      ("짜증", "annoyed frowning child"),
    "approval":       ("인정", "child nodding with a smile"),
    "caring":         ("배려", "caring gentle child"),
    "confusion":      ("혼란", "confused child scratching head"),
    "curiosity":      ("호기심", "curious child, wide eyes"),
    "desire":         ("바람", "child longing for something"),
    "disappointment": ("실망", "disappointed child, downcast eyes"),
    "disapproval":    ("못마땅", "child frowning in disapproval"),
    "disgust":        ("혐오", "disgusted child grimacing"),
    "embarrassment":  ("창피", "embarrassed blushing child"),
    "excitement":     ("신남", "excited cheering child"),
    "fear":           ("두려움", "terrified scared child"),
    "gratitude":      ("감사", "grateful smiling child"),
    "grief":          ("비탄", "crying child, tears"),
    "joy":            ("기쁨", "happy smiling child"),
    "love":           ("사랑", "loving child hugging"),
    "nervousness":    ("긴장", "nervous trembling child"),
    "optimism":       ("기대", "hopeful smiling child"),
    "pride":          ("뿌듯", "proud smiling child"),
    "realization":    ("깨달음", "child with sudden realization"),
    "relief":         ("안도", "relieved smiling child"),
    "remorse":        ("후회", "sorry regretful child"),
    "sadness":        ("슬픔", "sad child, teary eyes"),
    "surprise":       ("놀람", "surprised child, mouth open"),
    "neutral":        ("중립", "calm child"),
}
STRONG_SADNESS = 0.6   # sadness 라벨이 이 점수 이상이면 '우는 아이'로 강하게 표현

# 이 값 미만이면 감정이 뚜렷하지 않다고 보고 neutral 처리
MIN_EMOTION_SCORE = 0.25


def top_label(raw_list: list[dict], group: str) -> tuple[str, float]:
    """여러 문장의 세부 라벨 점수를 평균내어, 해당 그룹 안에서 가장 강한 라벨을 고른다."""
    labels = EMOTION_GROUPS[group][2]
    avg = {lbl: sum(r.get(lbl, 0.0) for r in raw_list) / len(raw_list) for lbl in labels}
    best = max(avg, key=avg.get)
    return best, avg[best]


def face_for(label: str, score: float) -> str:
    if label == "sadness" and score >= STRONG_SADNESS:
        return "crying child, tears"
    return LABEL_FACES[label][1]


class EmotionClassifier:
    def __init__(self, device: str = "cpu"):
        self.pipe = pipeline(
            "text-classification",
            model=MODEL_ID,
            top_k=None,  # 28개 라벨 점수 전부 반환 (return_all_scores 대체)
            device=0 if device == "cuda" else -1,
        )

    @staticmethod
    def _group_scores(raw: dict[str, float]) -> dict[str, float]:
        return {
            key: max(raw.get(lbl, 0.0) for lbl in labels)
            for key, (_, _, labels, _) in EMOTION_GROUPS.items()
        }

    def count_tokens(self, sentences: list[str]) -> int:
        tok = self.pipe.tokenizer
        return sum(len(tok(s).input_ids) for s in sentences)

    def classify(self, sentences: list[str]) -> dict:
        """모든 문장을 감정 모델로 분석한다.

        반환: raw(문장별 28개 라벨 점수), per_sentence(문장별 7개 그룹 점수),
              overall(그룹 점수의 문장 평균)
        """
        if not sentences:
            return dict(raw=[], per_sentence=[], overall={k: 0.0 for k in EMOTION_GROUPS})
        results = self.pipe(sentences, truncation=True)
        raw = [{d["label"]: d["score"] for d in r} for r in results]
        per = [self._group_scores(r) for r in raw]
        overall = {k: sum(s[k] for s in per) / len(per) for k in EMOTION_GROUPS}
        return dict(raw=raw, per_sentence=per, overall=overall)


def dominant(scores: dict[str, float]) -> str:
    """중립을 제외한 최고 감정. 점수가 낮으면 neutral."""
    best = max((k for k in scores if k != "neutral"), key=lambda k: scores[k])
    return best if scores[best] >= MIN_EMOTION_SCORE else "neutral"
