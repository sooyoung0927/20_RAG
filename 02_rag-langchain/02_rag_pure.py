import os
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# 임베딩 모델, Chroma 컬렉션, AI Model 
MODEL_NAME = "jhgan/ko-sroberta-multitask"
CHROMA_PATH = "./chroma_db"
DOC_COLLECTION = "lms_regulation"
GEMINI_MODEL = "gemini-3.5-flash"

# 검색 결과가 0.35 미만의 유사도이면 규정에 없는 질문으로 판단하기 위한 기준점 설정
SIMILARITY_THRESHOLD=0.35

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

#===============================================
# Rag 란 검색, 증강, 생성을 의미한다 
# 검색 함수, 증강 함수, 생성 함수

# 응답을 내보낼 함수 
def rag_answer(question: str) -> str:
    
    # 1. 검색 
    # Vector DB에 저장해둔 pdf 관련 정보를 검색한다.
    chunks = retrieve(question) # 해당 함수 호출 시 list[{ 본문, 메타, 거리},{ 본문, 메타, 거리}] 
    
    if not chunks:
        return(
            "규정에서 관련된 내용을 찾지 못했습니다."
            "운영지원팀에 문의 해주세요"
        )

    # 2. 증강
    # 검색된 내용을 바탕으로 프롬프트를 입혀서 답변을 증강시킴
    prompt = build_prompt(question,chunks)
    
    # 3. 생성
    # 검색 및 증강 된 내용을 바탕으로 ai에게 답변을 요구한다
    return generate(prompt)
        
#===============================================


#===============================================
# RAG의 3단계 중 1단계인 검색 !
# 사용자의 질문과 관련된 규정 청크를 찾는다 
# 벡터 db에서 질문과 가장 관련있는 청크 top_k개를 가져온다 
def retrieve(question:str, top_k: int=3) -> list[dict]:
    
    # 로컬 chromadb 사용 준비   
    chroma = chromadb.PersistentClient(path=CHROMA_PATH)      
    
    # 사용할 테이블을 가져오고 없으면 만든다 
    collection = chroma.get_or_create_collection(
        # 사내 규정 pdf 를 벡터화 시킨 테이블
        name=DOC_COLLECTION,
        # 사용자의 질문을 임베딩하는 Model
        embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=MODEL_NAME
        ),
        # 코사인 유사도로 벡터간의 유사도를 판단
        metadata={"hnsw:space":"cosine"}
    )
    
    # 백터 db 테이블에서 사용자 질문을 바탕으로 검색을 할 것이며
    # 결과는 코사인 유사도가 가장 높은 3개를 선택하겠다
    results = collection.query(query_texts=[question], n_results=top_k)

    chunks=[]
    # 백터db가 각각 반환한 본문, 메타데이터, 거리를 zip으로 묶어서 넣을 준비
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        # for 변수 세 개는 zip이 만든 3개짜리 튜플을 즉시 풀어 받는다(언패킹).
        similarity = 1 - dist
        if similarity >= SIMILARITY_THRESHOLD:   # 관련 없는 청크는 버린다
            # 중괄호의 `키: 값` 쌍은 딕셔너리다. 서로 다른 정보를 이름으로 묶는다.
            chunks.append({"content": doc, "page": meta["page"], "similarity": similarity})
    return chunks

#===============================================

#===============================================
# RAG의 3단계 중 2번째 단계인 증강 !
# 1단계에서 전달받은 Vectore DB 조회 값인 chunks와 사용자의 질문인 Question을 프롬프트에 끼워넣기

def build_prompt(question:str, chunks:list[dict])-> str:
    
    # RAG의 완성도를 프롬프트 80%를 차지한다
    # 나머지는 > 벡터db에 어떤 식으로 값을 저장해서 값을 조회해오고 있는 지가 중요
    
    # 청크들을[자료1](p.3) 답변의 형태의 불럭을 이어 붙일 준비 
    context = "\n\n".join(
        # 대괄호 없이 `표현식 for ...`만 전달하면 제너레이터 표현식이다.
        # 필요한 문자열을 하나씩 만들어 join에 넘기므로 중간 리스트가 필요 없다.
        f"[자료 {i+1}] (학사규정 {c['page']}페이지)\n{c['content']}"
        for i, c in enumerate(chunks)
    )
        
    return f"""당신은 학원의 LMS 학습 도우미입니다.
아래 '참고 자료'에 있는 내용만을 근거로 질문에 답하세요.

규칙:
- 참고 자료에 없는 내용은 절대 지어내지 말 것
- 참고 자료로 답할 수 없으면 "규정에서 관련 내용을 찾지 못했습니다"라고 답할 것
- 답변 끝에 근거로 사용한 자료의 페이지를 (출처: 학사규정 p.N) 형식으로 표기할 것

[참고 자료]
{context} 
    # 1단계에서 넘어온 값 


[질문]
{question}"""
    # main에서 넘어온 값

#===============================================

#===============================================
# RAG 3단계 중 마지막 단계 
def generate(prompt : str)-> str:
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2)
    )
    
    # 응답 중 생성한 text 만 리턴 
    return response.text
#===============================================


#===============================================
# main

if __name__ == "__main__":
    question = "동영상 강의 출석 인정 기준이 뭐야? 구체적인 진도율 퍼센트로 답해줘."
    print(f"질문: {question}")
    print("-" * 60)
    print(rag_answer(question))
    print()
    print("01번 파일의 답과 비교해보라")
    print("01번은 자기가 알아서 규정을 만들어내고 답변을 했다")
    print("RAG가 적용된 02번은 사내규정을 바탕으로 답변을 해주게 된다")
    
    for q in [
        # 리스트에 질문 문자열을 모아두면 같은 처리 코드를 반복 작성하지 않아도 된다.
        "과제를 마감 이후에 제출하면 점수가 어떻게 되나요?",
        "수료 조건을 알려주세요",
        "과제할 때 ChatGPT 같은 AI를 써도 되나요?",
    ]:
        print("\n" + "=" * 60)
        print(f"질문: {q}")
        print("-" * 60)
        print(rag_answer(q))



    print("\n" + "=" * 60)
    q = "오늘 점심 메뉴 추천해줘"
    print(f"질문: {q}")
    print("-" * 60)
    print(rag_answer(q))

#===============================================


