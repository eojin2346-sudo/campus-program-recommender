import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
import numpy as np

def chatbot_recommend(program_df):
    st.subheader("💬 숙명아이 챗봇")
    st.caption("예시: '데이터 분석 관련 단기 특강 알려줘' / '리더십 향상 프로그램 추천해줘'")
    
    user_input = st.text_input("👉 관심사를 입력하세요:")
    
    if st.button("추천 받기") and user_input.strip():
        # 같은 프로그램의 여러 세션이 중복 추천되지 않도록 제거
        program_df = program_df.drop_duplicates(subset=["프로그램ID"])

        # 텍스트 결합 (프로그램명 + 주제 + 소개 + 태그)
        text_data = (
            program_df['프로그램명'].fillna('') + ' ' +
            program_df['프로그램주제'].fillna('') + ' ' +
            program_df['프로그램 소개'].fillna('') + ' ' 
            # + program_df['프로그램 태그'].fillna('')
        )

        # TF-IDF 학습
        vectorizer = TfidfVectorizer(max_features=3000)
        program_vecs = vectorizer.fit_transform(text_data)
        user_vec = vectorizer.transform([user_input])

        # 코사인 유사도 계산
        sims = cosine_similarity(user_vec, program_vecs).flatten()
        top_idx = np.argsort(sims)[::-1][:5]
        recs = program_df.iloc[top_idx][["프로그램ID", "프로그램명", "프로그램주제", "프로그램유형1", "프로그램유형2"]].copy()
        recs["유사도"] = sims[top_idx]

        st.success("🎯 추천 결과")
        st.dataframe(recs)
