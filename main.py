from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware  # [수정됨] CORS 추가
import yt_dlp
import whisper
import os
from contextlib import asynccontextmanager
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
import json
import re
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch
from keybert import KeyBERT
from konlpy.tag import Okt

# API 키 설정
client = genai.Client(api_key="API_KEY")

# 전역 모델 저장소
ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 AI 모델 로딩 시작 (시간이 걸릴 수 있습니다)...")

    # 1. KeyBERT 모델 로딩
    ml_models["sentence_transformer"] = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    ml_models["kw_model"] = KeyBERT(ml_models["sentence_transformer"])

    # 2. NLI 팩트체크 모델 로딩
    # [주의] 로컬 경로에 'my_final_fact_checker' 폴더가 있어야 합니다.
    ml_models["nli_pipeline"] = pipeline("text-classification", model="my_final_fact_checker")

    # 3. Whisper 모델 로딩 (Mac MPS 가속 활용)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"🎙️ Whisper Device: {device}")
    ml_models["whisper_model"] = whisper.load_model("base", device=device)

    print("✅ 모든 모델 로딩 완료!")
    yield
    ml_models.clear()


app = FastAPI(lifespan=lifespan)

# [수정됨] CORS 설정 (앱 통신 필수)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/v1/get_conf")
async def endpoint_url(request: Request):
    input_data = await request.json()
    url = input_data["url"]

    # 1. 오디오 다운로드
    ydl_opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'outtmpl': 'temp_audio.%(ext)s',
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        # 2. [수정됨] Whisper 변환 (미리 로딩된 모델 사용)
        # load_model을 또 호출하지 않고 ml_models에서 꺼내 씁니다.
        print("📝 텍스트 변환 중...")
        result = ml_models["whisper_model"].transcribe("temp_audio.mp3", language="ko", fp16=False)
        full_text = result["text"]
        print(f"추출된 텍스트: {full_text[:50]}...")

        # 3. [수정됨] 키워드 추출 (모델 전달)
        keywords = extract_korean_keywords(full_text, ml_models["kw_model"])

        # 4. 팩트 데이터 검색 (Gemini)
        fact_data = get_summarized_fact(keywords)

        # 5. [수정됨] NLI 추론 (파이프라인 전달)
        # fact_data가 None일 경우 예외처리
        if fact_data:
            assertion = fact_data["assertion"]
            evidence_list = fact_data["evidence"]
            label, conf = get_nli_inference(assertion, full_text, ml_models["nli_pipeline"])
        else:
            assertion = "정보를 찾을 수 없음"
            evidence_list = []
            label, conf = "모호", 0

        score_map = {"사실": 0, "모호": 1, "거짓": 2}
        current_score = score_map.get(label, 2)

        return {
            "score": current_score,
            "confidencePercent": conf,
            "summary": assertion,
            "report": f"검색된 근거:\n" + "\n".join(evidence_list)
        }

    except Exception as e:
        print(f"에러 발생: {e}")
        return {"score": 1, "confidencePercent": 0, "summary": "에러 발생", "report": str(e)}

    finally:
        # 임시 파일 삭제
        if os.path.exists("temp_audio.mp3"):
            os.remove("temp_audio.mp3")


# [수정됨] 모델을 인자로 받도록 수정 (전역 변수 의존 제거)
def extract_korean_keywords(text, kw_model_instance, top_n=3):
    okt = Okt()
    nouns = " ".join(okt.nouns(text))

    keywords = kw_model_instance.extract_keywords(
        nouns,
        keyphrase_ngram_range=(1, 1),
        stop_words=None,
        top_n=top_n,
        use_mmr=True,
        diversity=0.2
    )
    return [kw[0] for kw in keywords]  # 예: "이순신, 조선, 왕"


# [수정됨] 파이프라인을 인자로 받도록 수정 (속도 향상 핵심)
def get_nli_inference(premise, hypothesis, nli_pipe):
    # 매번 모델을 로드하던 코드 삭제 -> nli_pipe 재사용
    inputs = f"{premise} [SEP] {hypothesis}"

    # 파이프라인 실행 (GPU/MPS 자동 사용)
    result = nli_pipe(inputs)[0]

    label_map = {
        "LABEL_0": "사실",
        "LABEL_1": "모호",
        "LABEL_2": "거짓"
    }
    label_name = label_map.get(result['label'], result['label'])
    confidence = round(result['score'] * 100, 2)

    return label_name, confidence


def get_summarized_fact(keyword_list):
    # 리스트를 문자열로 변환
    if isinstance(keyword_list, list):
        keyword_str = ", ".join(keyword_list)
    else:
        keyword_str = str(keyword_list)

    prompt = f"""
        주제: "{keyword_str}"

        위 주제와 관련하여 참/거짓을 판별할 수 있는 핵심적인 독립 주장(Assertion) 한 문장을 추출해. 
        그리고 그 문장이 참인지 거짓인지 판별할 수 있는 근거가 되는 실시간 기사 내용이나 객관적 사실(Evidence)을 2~3개 조사해서 포함해줘.

        반드시 아래 JSON 형식으로 대답해:
        ```json
        {{
            "assertion": "추출된 핵심 주장 문장",
            "evidence": [
                "근거 사실 1",
                "근거 사실 2"
            ],
            "metadata": {{
                "topic": "{keyword_str}"
            }}
        }}
        ```
        """

    grounding_tool = types.Tool(google_search=types.GoogleSearch())

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",  # 최신 모델 사용 권장
            contents=prompt,
            config=types.GenerateContentConfig(tools=[grounding_tool])
        )

        content = response.text
        json_match = re.search(r'```json\s+(.*?)\s+```', content, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(1))
        else:
            return json.loads(content)

    except Exception as e:
        print(f"Gemini 파싱 실패: {e}")
        return None