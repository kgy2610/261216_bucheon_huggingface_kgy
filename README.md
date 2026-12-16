# 261216_bucheon_huggingface_kgy

**📔 AI 그림일기**: 한국어로 일기를 쓰면 **번역 → 감정 분석 → 그림 생성**을 거쳐, 날짜·기분·그림·글 칸이 있는 **초등학생 그림일기 한 장**을 만들어 주는 Gradio 웹앱입니다.
Hugging Face 모델 3개를 연결해 사용하며, 별도 학습(파인튜닝) 없이 바로 동작합니다.

**Powered by Stability AI**

---

## 기능

- **한국어 일기 입력**: 자유롭게 쓴 한국어 일기를 문장 단위(`.` `!` `?` 줄바꿈 기준)로 나눠 처리합니다.
- **한국어 → 영어 번역**: 이미지 생성·감정 분류 모델이 영어 기반이므로, 각 문장을 영어로 번역합니다.
- **AI 감정 분석**
  - 모든 문장을 감정 모델(go_emotions)이 분석해 **28가지 세부 감정** 점수를 냅니다.
  - 일기에 맞게 **7개 그룹**(😊기쁨 · 😢슬픔 · 😠화남 · 😨두려움 · 😲놀람 · 🤢혐오 · 😐평온)으로 묶어 막대 그래프로 보여주고, 문장별 감정 그룹과 세부 감정도 표로 보여줍니다.
  - 모델 점수가 0.25 미만이면 뚜렷한 감정이 없다고 보고 '평온'으로 처리합니다.
- **감정이 드러나는 그림**
  - **세부 감정 → 표정**: 감정 그룹은 그림의 분위기·색감을 정하고, AI가 가장 강하게 본 **세부 감정**은 인물의 표정을 정합니다.
    - 예) 같은 슬픔이라도 grief(비탄) → `crying child, tears` / disappointment(실망) → `disappointed child, downcast eyes`
    - sadness 점수가 0.6 이상이면 `crying child, tears`로 강하게 표현합니다.
  - **표정 + 스타일 앞배치**: `watercolor picture book illustration of a crying child, ...`처럼 스타일과 표정을 프롬프트 맨 앞에 한 덩어리로 넣습니다. 표정만 앞에 두면 그림이 실사 사진처럼 바뀌는 현상이 있어 이렇게 묶었습니다.
  - **감정별 색감 보정**: 그림을 만든 뒤 감정 점수에 비례해 채도·밝기·대비·색조를 조절합니다(PIL). 예) 슬픔 → 채도↓ + 푸른 톤, 화남 → 대비↑ + 붉은 톤. 화면에서 켜고 끌 수 있고, 토큰을 쓰지 않습니다.
- **토큰 절약 + 사용량 표시**
  - 그림 프롬프트에는 번역문 전체 대신 불용어(I, was, because…)를 뺀 **장면 키워드만** 넣습니다.
    - 예) "I had a cold, and it was hard because my throat was sore." → `cold, throat, sore`
  - 프롬프트가 75토큰을 넘으면 장면 키워드 끝부분만 줄여서, 감정·스타일 문구는 항상 들어가게 합니다.
  - 화면의 **토큰 사용량** 표에서 단계별(번역 / 감정 모델 / 그림 프롬프트) 토큰 수와 기존 방식 대비 절감률을 확인할 수 있습니다.
- **장면별 그림 생성 (1~4장)**: 일기 문장을 장면 수만큼 고르게 나누고, 장면마다 그 문장들의 감정에 맞는 그림을 그립니다.
- **그림 스타일 선택**: 크레용 그림일기 / 수채화 / 색연필 / 동화책
- **시드(seed) 고정**: 같은 일기·시드면 같은 그림이 나옵니다. 숫자를 바꾸면 다른 그림이 나옵니다.
- **그림일기 한 장 합성**: 첫 장면 그림 + 날짜 + 기분 + 일기 본문(줄 공책)을 한 장의 이미지로 합성합니다. 우클릭으로 저장할 수 있습니다.
- **분석 상세 보기**: 원문 / 번역 / 감정 그룹 / 세부 감정(AI) 표와, 실제로 사용된 이미지 생성 프롬프트(토큰 수 포함)를 확인할 수 있습니다.
- **저사양 GPU 대응**: VRAM이 6GB 미만이면 모델 일부만 GPU에 올리는 CPU offload를 자동으로 켭니다(GTX 1060 3GB에서 동작 확인). GPU가 없으면 CPU로 실행합니다.

## 파일 구성

```
261216_bucheon_huggingface_kgy/
├── app.py            Gradio 화면 구성 + 전체 흐름(번역 → 감정 → 그림 → 합성)
├── translator.py     ① 번역: 문장 분리 + Helsinki-NLP/opus-mt-ko-en (MarianMTModel 직접 사용)
├── emotion.py        ② 감정 분류: SamLowe/roberta-base-go_emotions
│                        28개 라벨 → 7개 그룹(분위기 문구) / 세부 라벨 → 표정 문구
├── prompt_builder.py 프롬프트 조립: 장면 키워드 추출(불용어 제거), 75토큰 예산 관리, 스타일 목록
├── painter.py        ③ 그림 생성: stabilityai/sd-turbo (GPU/CPU 자동 설정)
├── mood_filter.py    감정별 색감 보정 (PIL, 토큰 사용 0)
├── diary_page.py     그림일기 한 장 합성 (PIL, 맑은 고딕 폰트)
├── requirements.txt  필요한 패키지 목록
├── NOTICE            sd-turbo 라이선스 고지문 (Stability AI Community License 의무 사항)
├── docs/             README용 실행 화면 이미지
└── README.md
```

## 설치

**1. conda 가상환경 만들기 / 활성화**

```bash
conda create -n HF python=3.11 -y   # 이미 있으면 생략
conda activate HF
```

**2. PyTorch 설치**

```bash
# NVIDIA GPU (CUDA 12.6 드라이버 기준)
pip install torch --index-url https://download.pytorch.org/whl/cu126

# GPU가 없으면
pip install torch
```

> 내 드라이버가 지원하는 CUDA 버전은 `nvidia-smi` 오른쪽 위 `CUDA Version`에서 확인할 수 있습니다.

**3. 나머지 패키지 설치**

```bash
pip install -r requirements.txt
```

| 패키지 | 코드에서 import | 용도 |
|---|---|---|
| `torch` | ✅ | 모델 실행 (GPU/CPU) |
| `transformers<5` | ✅ | 번역·감정 모델 실행 (v5에서는 opus-mt의 translation pipeline 미지원 → 4.x로 고정) |
| `diffusers` | ✅ | sd-turbo 이미지 생성 |
| `pillow` | ✅ (`PIL`) | 그림일기 합성, 감정 색감 보정 |
| `gradio` | ✅ | 웹 화면 |
| `accelerate` | ❌ (간접 사용) | diffusers의 CPU offload(저사양 GPU)에 필요. 없으면 ImportError |
| `sentencepiece` | ❌ (간접 사용) | transformers의 MarianTokenizer(번역)에 필요. 없으면 ImportError |

> ⚠️ Windows에서 `conda run -n HF pip install "transformers<5"`처럼 실행하면 `<`가 리디렉션 기호로 해석되어 실패합니다. `conda activate HF` 후 `pip`을 직접 실행하세요.

**4. 설치 확인**

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`True`가 나오면 GPU를 사용합니다.

## HF 토큰 설정 (HF_TOKEN)

이 프로젝트의 모델 3개는 모두 **공개 모델이고 접근 승인(gated)이 필요 없어서, 토큰 없이도 실행됩니다.**
다만 토큰을 설정하면 다운로드 속도 제한이 완화되고, 실행할 때 나오는 "unauthenticated requests" 경고가 사라집니다.

**1. 토큰 발급**
1. https://huggingface.co 로그인
2. 오른쪽 위 프로필 → **Settings → Access Tokens**
3. **Create new token** → Token type: **Read** → 생성 후 `hf_...` 값 복사

**2. 토큰 등록 (셋 중 하나)**

```bash
# 방법 A) CLI 로그인 (PC에 저장, 한 번만 하면 됨) — 권장
hf auth login          # 구버전: huggingface-cli login
```

```powershell
# 방법 B) 현재 PowerShell 창에서만 적용
$env:HF_TOKEN = "hf_xxxxxxxxxxxxxxxxx"
```

```bash
# 방법 C) Windows 사용자 환경변수로 영구 등록 (새 터미널부터 적용)
setx HF_TOKEN "hf_xxxxxxxxxxxxxxxxx"
```

`huggingface_hub` 라이브러리가 저장된 로그인 정보나 `HF_TOKEN` 환경변수를 자동으로 읽기 때문에 코드 수정은 필요 없습니다.

> 🔒 토큰은 비밀번호와 같습니다. 코드나 README에 직접 적거나 GitHub에 올리지 마세요.

## 실행

```bash
conda activate HF
cd 261216_bucheon_huggingface_kgy
python app.py
```

1. 터미널에 `[AI 그림일기] 모델 로딩 완료`가 나오고, 이어서 `Running on local URL: http://127.0.0.1:7860`이 나오면 준비가 끝난 것입니다.
2. 브라우저에서 **http://127.0.0.1:7860** 에 접속합니다.
3. 일기를 쓰거나 아래 **Examples**를 클릭합니다.
4. 장면 수 / 생성 단계 / 그림 스타일 / 시드를 정하고 **그림일기 만들기 ✏️**를 누릅니다.

- 7860 포트가 이미 사용 중이면 7861, 7862…처럼 비어 있는 포트를 자동으로 사용합니다. 터미널에 출력된 주소로 접속하세요. 특정 포트를 쓰려면 `$env:GRADIO_SERVER_PORT = "8000"`처럼 지정합니다.
- 첫 실행 때는 모델 약 3.5GB를 내려받습니다(`C:\Users\<사용자>\.cache\huggingface`). 두 번째부터는 바로 실행됩니다.
- 종료하려면 터미널에서 `Ctrl + C`를 누릅니다.

| 옵션 | 설명 |
|---|---|
| 장면 수 (1~4) | 일기를 몇 장면으로 나눠 그릴지. 문장 수보다 많으면 문장 수만큼만 그립니다. |
| 생성 단계 (1~4) | sd-turbo 추론 단계 수. 1~4단계용 모델이라 2 정도면 충분합니다. |
| 그림 스타일 | 크레용 그림일기 / 수채화 / 색연필 / 동화책 |
| 시드 | 같은 값이면 같은 그림. 장면마다 시드+0, +1, +2…를 씁니다. |
| 감정 색감 보정 | 켜면 감정에 맞게 그림 색조를 조절합니다(기본 ON). |

## 동작 흐름도 (Flowchart)

```mermaid
flowchart TD
    A[/"한국어 일기 입력"/] --> B["문장 분리<br/>(. ! ? 줄바꿈)"]
    B --> C["① 번역<br/>Helsinki-NLP/opus-mt-ko-en<br/>(문장 전체 → 오역 방지)"]
    C --> D["영어 문장들"]
    D --> E["② 감정 분류<br/>SamLowe/roberta-base-go_emotions<br/>(28개 세부 감정, 모든 문장)"]
    E --> F["7개 감정 그룹으로 묶기<br/>그룹 점수 = 소속 라벨 최댓값<br/>(0.25 미만 → 평온)"]
    E --> X["세부 감정 → 표정 문구<br/>(grief → crying child, tears)"]
    F --> H["장면별 대표 감정<br/>→ 분위기 문구"]
    D --> K["장면 나누기 (1~4개)<br/>+ 장면 키워드 추출 (불용어 제거)"]
    H --> L["장면별 프롬프트 (75토큰 예산)<br/>= 스타일 of a 표정, 장면 키워드, 분위기"]
    X --> L
    K --> L
    L --> M["③ 그림 생성<br/>stabilityai/sd-turbo"]
    M --> G["감정별 색감 보정 (PIL)<br/>점수에 비례"]
    G --> N["장면별 그림 갤러리"]
    G --> O["그림일기 한 장 합성<br/>(날짜 · 기분 · 그림 · 일기 본문)"]
    F --> P["감정 막대 그래프 · 문장별 감정 표<br/>· 토큰 사용량 표"]
    N --> Q[/"Gradio 화면 출력"/]
    O --> Q
    P --> Q
```

## 실행 화면

> 아래 이미지는 `docs/` 폴더에 있습니다.

**완성된 그림일기** (감기 예시: "감기에 걸렸는데 목이 너무 아파서 힘들었다…", 수채화 스타일)

![그림일기 결과](docs/page.png)

**장면 그림**: 같은 일기를 2장면으로 그린 결과입니다.

![장면 그림](docs/scenes.png)

**토큰 사용량 (예시 4개, 실측)**

| 예시 | 현재 방식 | 기존 방식 (번역문 전체를 프롬프트로) | 절감 |
|---|---|---|---|
| 놀이공원 (3문장) | 110 | 127 | 13% |
| 감기 (2문장) | 106 | 119 | 11% |
| 소풍 취소 (3문장) | 86 | 93 | 8% |
| 동생과 다툼 (3문장) | 150 | 169 | 11% |

> 토큰 수는 각 모델의 토크나이저로 센 입력 토큰 수입니다(번역 + 감정 모델 + 그림 프롬프트). 이 앱은 모델을 로컬에서 실행하므로 토큰당 요금은 없습니다. 다만 나중에 유료 API로 바꾸는 경우를 대비해 사용량을 줄이고 화면에 보여주도록 설계했습니다.

## 사용 모델

| # | 역할 | 모델 | 크기 | 라이선스 |
|---|---|---|---|---|
| ① | 한국어 → 영어 번역 | [Helsinki-NLP/opus-mt-ko-en](https://huggingface.co/Helsinki-NLP/opus-mt-ko-en) | MarianMT | Apache-2.0 |
| ② | 감정 분류 (28개 라벨) | [SamLowe/roberta-base-go_emotions](https://huggingface.co/SamLowe/roberta-base-go_emotions) | roberta-base | MIT |
| ③ | 텍스트 → 이미지 생성 | [stabilityai/sd-turbo](https://huggingface.co/stabilityai/sd-turbo) | 약 0.9B | Stability AI Community License |

**① Helsinki-NLP/opus-mt-ko-en**
- OPUS 데이터로 학습한 한국어→영어 번역 모델(MarianMT 구조)입니다.
- transformers v5에서는 `translation` pipeline이 지원되지 않는다는 안내가 모델 페이지에 있습니다. 그래서 `MarianMTModel` / `MarianTokenizer`를 직접 불러와 쓰고, transformers도 4.x로 고정했습니다.

**② SamLowe/roberta-base-go_emotions**
- roberta-base(MIT)를 Google의 go_emotions 데이터셋(Apache-2.0)으로 파인튜닝한 모델입니다.
- 27개 감정 + neutral을 다중 라벨(sigmoid)로 출력합니다.
- 모델 카드 기준 test 성능: F1 0.450(기준값 0.5), 감정별 기준값을 최적화하면 F1 0.541입니다.
- 감정마다 성능 차이가 큽니다(gratitude F1 0.92 ↔ grief 0.0). 그래서 7개 그룹으로 묶어 결과를 안정화했습니다.
- 처음 후보였던 `j-hartmann/emotion-english-distilroberta-base`는 모델 정보·README·파일 어디에도 라이선스가 없어서 제외했습니다.

**③ stabilityai/sd-turbo**
- SD 2.1을 Adversarial Diffusion Distillation으로 증류해 **1~4단계** 만에 이미지를 만드는 모델입니다. `guidance_scale=0.0`으로 사용합니다.
- 텍스트 인코더(CLIP)의 입력 한도가 77토큰이라 긴 일기는 장면 단위로 나눠 그립니다.
- 그림 속 글자는 제대로 그리지 못하기 때문에 일기 본문은 PIL로 따로 합성합니다.

### 라이선스 준수 사항
- **sd-turbo (Stability AI Community License)**
  - 연구·비상업·개인 용도는 무료입니다.
  - 상업적으로 쓸 때는 Stability AI에 등록해야 하고, 연 매출이 USD 100만 달러를 넘으면 별도 엔터프라이즈 라이선스가 필요합니다.
  - "Powered by Stability AI" 표시 의무가 있어 앱 하단과 이 README에 표기했습니다.
  - 저작권 고지문은 [NOTICE](NOTICE) 파일에 넣었습니다.
  - 생성된 결과물을 다른 기초 생성 AI 모델의 학습·개선에 쓰는 것은 금지되어 있습니다.
  - 원문: https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md
- **opus-mt-ko-en**(Apache-2.0), **roberta-base-go_emotions**(MIT): 저작권·라이선스 고지를 유지하면 자유롭게 사용할 수 있습니다.

## 한계

- 번역 모델이 감정이나 주어를 잘못 옮기면 감정 분석과 그림도 함께 틀어집니다. 예) "엄마한테 혼나서 속상했다"가 "angry"로 번역되어 슬픔 대신 화남으로 분석됩니다.
