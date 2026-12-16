"""sd-turbo용 프롬프트 조립 (스타일+감정 표정 앞배치 + 토큰 절약).

sd-turbo 텍스트 인코더(CLIP)는 최대 77토큰(시작/끝 특수토큰 포함)만 읽는다.
→ 내용 토큰 예산은 75개. 초과분은 '장면 키워드'의 뒤쪽에서만 잘라
   스타일 · 감정 표정 · 분위기 문구는 항상 살아남게 한다.

형식: [스타일] of a [감정 표정], [장면 키워드], [분위기 색감], picture diary art
  - 표정 문구만 맨 앞에 두면 그림이 실사 사진처럼 바뀌는 현상이 있어
    스타일과 표정을 한 덩어리("crayon drawing of a laughing child")로 묶었다.
  - 장면은 번역문 전체 대신 불용어를 뺀 핵심 단어만 쓴다.
    예) "I had a cold, and it was hard because my throat was sore."
        → "cold, throat, sore"
"""
import re

MAX_CONTENT_TOKENS = 75
SUFFIX = "picture diary art"

STYLES = {
    "크레용 그림일기": "children's crayon drawing",
    "수채화": "watercolor picture book illustration",
    "색연필": "colored pencil sketch",
    "동화책": "storybook illustration",
}

# 그림에 정보가 없는 영어 단어 (대명사·조동사·접속사·관사·시간 부사·감정 형용사 등)
# 감정 형용사는 앞쪽 표정 문구가 이미 표현하므로 장면에서 뺀다.
STOPWORDS = set("""
i me my mine myself we us our ours you your he him his she her they them their it its
a an the this that these those there here
am is are was were be been being do does did done have has had having get got gets
will would shall should can could may might must
and but or so because as if then than though although while when whenever since until
to of in on at by for with about from into onto over under after before during through
very really so too just also even still quite much many more most some any all
today yesterday tonight morning afternoon evening day time later again
not no never what which who whom whose how why
went go goes going came come
it's i'm i've i'd that's there's what's
happy sad angry upset glad scared afraid hard fun funny tired good great bad nice
""".split())


def extract_keywords(text: str) -> str:
    """영어 문장에서 불용어를 지우고, 이어진 단어끼리 묶어 쉼표로 연결한다."""
    words = re.findall(r"[A-Za-z']+|[,.!?;]", text)
    groups, cur = [], []
    for w in words:
        lw = w.lower()
        if lw in STOPWORDS or not lw[0].isalpha():
            if cur:
                groups.append(" ".join(cur))
                cur = []
        else:
            cur.append(lw)
    if cur:
        groups.append(" ".join(cur))
    return ", ".join(dict.fromkeys(groups))   # 순서 유지 + 중복 제거


def count_tokens(tokenizer, text: str) -> int:
    """특수토큰을 제외한 실제 내용 토큰 수."""
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def build_prompt(tokenizer, scene: str, style: str, face: str, mood: str):
    """프롬프트와 (내용 토큰 수, 장면이 잘렸는지) 를 반환. scene은 영어 원문."""
    keywords = extract_keywords(scene)
    style_text = STYLES.get(style, style)
    head = f"{style_text} of a {face}, " if face else f"{style_text}, "
    tail = f", {mood}, {SUFFIX}"
    budget = MAX_CONTENT_TOKENS - count_tokens(tokenizer, head + tail)

    kw_ids = tokenizer(keywords, add_special_tokens=False).input_ids
    truncated = len(kw_ids) > budget
    if truncated:
        keywords = tokenizer.decode(kw_ids[: max(budget, 0)]).strip(" ,")

    prompt = f"{head}{keywords}{tail}"
    return prompt, count_tokens(tokenizer, prompt), truncated
