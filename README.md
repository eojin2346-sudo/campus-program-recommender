# 스노아이 SNowAI — 숙명여대 비교과 프로그램 추천 시스템

## 환경 설정
Python 3.10 ~ 3.13에서 실행합니다.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Mac/Linux에서는 `.venv\Scripts\activate` 대신 `source .venv/bin/activate`를 사용합니다.

## 데이터
`data/` 폴더에 다음 파일이 있어야 합니다.
- `program.csv`: 비교과 프로그램 정보
- `program_hits.csv`: 프로그램 조회수 (`src/crawling.py`로 수집)
- `student.csv`: 비교과 이수자 정보 (개인정보이므로 git에 올리지 않음)

## 실행
```
streamlit run app/ui_streamlit.py
```
Windows에서는 `run_app.bat`을 더블클릭해도 됩니다.

## 테스트 / 평가
```
pytest
python src/evaluation.py
```

## 선택 설치
앱 실행에는 필요 없고, 일부 기능에만 필요합니다.
- 비교용 SVD 모델 (`src/ranker_cf_latent.py`), 노트북: `pip install scikit-surprise matplotlib seaborn`
  - Windows에서 scikit-surprise 설치에는 Visual Studio Build Tools(C++ 컴파일러)가 필요합니다.
- 크롤링 (`src/crawling.py`): `pip install selenium beautifulsoup4 requests` 와 Chrome
