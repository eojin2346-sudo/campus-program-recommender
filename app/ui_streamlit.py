'''
ui_streamlit.py
    - 인터페이스 구현
'''


import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from preprocess import load_data, clean_program, clean_student
from features import build_program_features
from ranker_cf_implicit import train_implicit_model, recommend_with_implicit
from ranker_hybrid import hybrid_recommend
from dialogue import chatbot_recommend
import streamlit as st

# =========================================
# 페이지 설정
# =========================================
st.set_page_config(
    page_title="숙명여대 비교과 추천 시스템",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🎓 **스노아이 SNowAI**")
st.markdown("##### 숙명여대 학생을 위한 맞춤형 비교과 추천 서비스입니다.")
st.markdown("---")

# =========================================
# 데이터 로드 및 전처리
# =========================================
program, student = load_data()
program = clean_program(program)
student = clean_student(student)

# =========================================
# Feature 및 모델 캐싱
# =========================================
@st.cache_resource
def get_features(program_df):
    features, _ = build_program_features(program_df)
    features.index = program_df["프로그램ID"].astype(str)
    return features

@st.cache_resource
def get_cf_model(student_df):
    return train_implicit_model(student_df)

with st.spinner("🚀 모델 및 피처를 불러오는 중입니다..."):
    features = get_features(program)
    cf_model = get_cf_model(student)
st.success("✅ 모델 준비 완료!")

# =========================================
# 사이드바: 로그인
# =========================================
st.sidebar.header("🎓 사용자 로그인")
student_id = st.sidebar.text_input("이수자 ID를 입력하세요")
login_button = st.sidebar.button("로그인")

# 버튼 값은 다음 rerun에서 사라지므로 로그인한 ID를 세션에 저장
if login_button:
    st.session_state["login_id"] = student_id.strip()
login_id = st.session_state.get("login_id")

# =========================================
# 탭 구성
# =========================================
tab1, tab2 = st.tabs(["📊 기본 추천 (CF 기반)", "⚙️ 하이브리드 추천"])

# =========================================
# 탭 1: 이수 이력 기반 CF 추천
# =========================================
with tab1:
    if login_id:
        if login_id in student["이수자ID"].astype(str).values:
            st.success(f"✅ 학생 **{login_id}** 의 이수 이력이 확인되었습니다.")
            with st.spinner("이수 이력 기반 추천 생성 중..."):
                recs = recommend_with_implicit(cf_model, program, login_id, top_n=5)

            st.subheader("✨ 개인 맞춤 추천 결과 (이수 이력 기반)")
            st.dataframe(recs, use_container_width=True)

        else:
            st.warning("❌ 이수 이력이 없습니다. 대신 AI 챗봇 추천으로 이동합니다 👇")
            chatbot_recommend(program)

# =========================================
# 탭 2: 하이브리드 추천 (CF + CB)
# =========================================
with tab2:
    st.markdown("### 🧩 하이브리드 추천 설정")
    st.caption("협업 필터링과 콘텐츠 기반 추천을 결합한 맞춤형 추천입니다.")

    alpha = st.slider("협업 vs 콘텐츠 가중치 (α)", 0.0, 1.0, 0.9, 0.05)
    top_n = st.slider("추천 개수", 3, 10, 5)

    recommend_button = st.button("🚀 맞춤 추천 받기")

    if recommend_button:
        if not student_id:
            st.warning("⚠️ 학생 ID를 입력해주세요.")
        elif student_id not in student["이수자ID"].astype(str).values:
            st.warning("❌ 이수 이력이 없는 학생은 챗봇 추천을 이용해주세요.")
        else:
            with st.spinner("AI가 맞춤형 추천을 생성 중입니다..."):
                recs = hybrid_recommend(
                    student_id=student_id,
                    cf_model=cf_model,
                    student_df=student,
                    program_df=program,
                    cb_features=features,
                    alpha=alpha,
                    top_n=top_n
                )

            st.success(f"🎉 추천 완료! 학생 {student_id} 맞춤 프로그램 Top-{top_n}")
            st.dataframe(recs, use_container_width=True)

            with st.expander("📘 추천 결과 요약 보기"):
                for i, row in recs.iterrows():
                    st.markdown(
                        f"""
                        **{i+1}. {row['프로그램명']}**
                        - 🏫 주관부서: {row.get('주관부서(상위)', 'N/A')}
                        - 🗓️ 시작일: {row.get('시작일', 'N/A')}
                        - 💬 태그: {row.get('프로그램 태그', 'N/A')}
                        - 💡 추천점수: {row.get('Hybrid_score', 0):.3f}
                        ---
                        """
                    )

# =========================================
# 푸터
# =========================================
st.markdown("---")
st.caption("© 2025 SNowAI | 숙명여자대학교 비교과 추천 시스템 프로젝트")
