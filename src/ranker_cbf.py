"""
 recommender.py
    - 프로그램 콘텐츠 기반 추천 엔진
"""
# 이 함수는 프로그램 A와 프로그램 B 간의 유사도를 찾는다

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# --- recommender.py 또는 메인 스크립트의 초기 설정 부분 ---

# features.py의 build_numeric_features에서 사용된 최종 컬럼 목록 (HITS_log 등 포함)
NUMERIC_FEATURE_COLS = [
    '프로그램 시간', '마일리지', '참여자수', '이수자수', 
    '이수율', '핵심역량평균', 'HITS', 'log_HITS', 'HITS_rank', 
    '핵심역량점수1', '핵심역량점수2', '핵심역량점수3', '핵심역량점수4', 
    '핵심역량점수5', '핵심역량점수6', '핵심역량점수7', '핵심역량점수8' 
    # 실제 features.py의 최종 출력 순서와 이름이 일치해야 합니다.
]

# features.py의 build_categorical_features에서 생성되는 컬럼의 접두사
CAT_FEATURE_PREFIXES = ['프로그램유형1_', '프로그램유형2_', '교육방법_', '프로그램 구분_', '주관부서(상위)_']

# --- 수치형 조건 반영 scoring ---

def calculate_numeric_score(program_features, preference: dict):
    """
    수치형 피처에 사용자 선호도(높을수록/낮을수록)를 반영하여 점수를 계산합니다.
    Args:
        preference (dict): {피처명: 가중치} (가중치 1: 높을수록 좋음, -1: 낮을수록 좋음)
    """
    score = pd.Series(0.0, index=program_features.index)
    
    # numeric_features에서 사용된 컬럼들만 필터링 (MinMaxScaler 적용된 값)
    numeric_feature_subset = program_features.filter(items=NUMERIC_FEATURE_COLS)

    for feature, weight in preference.items():
        if feature in numeric_feature_subset.columns:
            # MinMax 스케일링된 값(0~1)을 사용
            feature_values = numeric_feature_subset[feature]
            
            # 💡 선호 방향에 따른 점수 계산
            if weight > 0: # 높을수록 좋은 경우 (예: 리더십, HITS)
                score += feature_values * abs(weight)
            elif weight < 0: # 낮을수록 좋은 경우 (예: 프로그램 시간)
                # 1 - 값: 값이 작을수록 1에 가까워짐
                score += (1 - feature_values) * abs(weight)
        
    # 최종적으로 점수를 다시 0-1 스케일로 정규화하여 다른 점수와 합산될 때 균형을 맞춥니다.
    if score.max() > score.min():
        score = (score - score.min()) / (score.max() - score.min())
        
    return score

# --- 범주형 조건 반영 scoring ---

def calculate_categorical_score(program_features, conditions: dict):
    """
    범주형 조건(예: '프로그램유형1'이 '학습'인 경우)에 매칭되는 점수를 계산합니다.
    Args:
        conditions (dict): {접두사: 원하는 값} (예: {'프로그램유형1': '학습'})
    """
    score = pd.Series(0.0, index=program_features.index)
    
    for prefix, value in conditions.items():
        # 원-핫 인코딩된 컬럼 이름 매칭 (예: '프로그램유형1_학습')
        target_col = f"{prefix}_{value}"
        
        if target_col in program_features.columns:
            # 💡 해당 원-핫 컬럼(0 또는 1 값)을 점수에 그대로 더합니다.
            score += program_features[target_col]
    
    # 단순 매칭 점수를 0-1 스케일로 정규화
    if score.max() > score.min():
        score = (score - score.min()) / (score.max() - score.min())
        
    return score





# =========================================
# 1. 유사도 행렬 계산
# =========================================

def compute_program_similarity(program_features):
    """프로그램 간 코사인 유사도 행렬 계산"""
    sim_matrix = cosine_similarity(program_features)
    np.fill_diagonal(sim_matrix, 1.0)
    similarity_df = pd.DataFrame(sim_matrix, index=program_features.index, columns=program_features.index)
    print(f"✅ 유사도 행렬 계산 완료 (Shape: {similarity_df.shape})")
    return similarity_df


# =========================================
# 2. 특정 프로그램 기준 추천
# =========================================

def recommend_similar_programs(program_name, program_df, program_features, top_n=5):
    """특정 프로그램명 기준 유사 프로그램 추천"""
    # 1️⃣ 유사도 계산
    sim_df = compute_program_similarity(program_features)

    # 2️⃣ 대상 프로그램 찾기
    target_idx = program_df.index[program_df['프로그램명'] == program_name]
    if len(target_idx) == 0:
        print("❌ 해당 프로그램명을 찾을 수 없습니다.")
        return None
    target_idx = target_idx[0]

    # 3️⃣ 유사도 정렬
    scores = sim_df.loc[target_idx].sort_values(ascending=False)
    top_indices = scores.index[1:top_n + 1]

    # 4️⃣ 결과 반환
    recs = program_df.loc[top_indices, ['프로그램ID', '프로그램명', '프로그램주제', '프로그램 태그', '주관부서(상위)', '프로그램유형1', '이수율']]
    recs['유사도'] = scores.iloc[1:top_n + 1].values
    print(f"🎯 '{program_name}'와 유사한 프로그램 Top-{top_n}")
    return recs.reset_index(drop=True)
