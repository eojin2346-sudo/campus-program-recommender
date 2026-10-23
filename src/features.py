"""
 features.py
    - 프로그램 콘텐츠 기반 특징(TF-IDF, 수치형)을 생성하여 벡터화
"""
import pandas as pd
import numpy as np
import re
from math import exp, log10
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter

# =========================================
# 0. 사용자 입력 문장 벡터 변환
# =========================================
def build_input_text_vector(user_input, tfidf_model, feature_columns):
    # 전처리 - 소문자화 및 특수문자 제거
    text = re.sub(r"[^가-힣-zA-Z0-9\s]", " ", user_input.lower())
    text = text.strip()

    # TF-IDF 변환
    vec = tfidf_model.transform([text]).toarray()

    # program features 크기에 맞춰 패딩
    aligned_vec = np.zeros((1, len(feature_columns)))
    common_idx = min(len(feature_columns), vec.shape[1])
    aligned_vec[:, :common_idx] = vec[:, :common_idx]

    return aligned_vec

# =========================================
# 1. 프로그램 태그 Feature
# =========================================

def compute_tag_idf(program_df, use_program_id=True):
    # 태그가 작성된 순서 별 가중치는 TfidVectorizer가 지원하지 않으므로 따로 처리
    """
    프로그램 태그에 대한 IDF 가중치 계산
    -------------------------------------
    Args:
        program_df : pd.DataFrame
            비교과 프로그램 데이터 (전처리 완료 상태)
        use_program_id : bool
            True면 프로그램ID 기준으로 중복 제거 (세션 중복 방지)
    Returns:
        dict : {tag명: idf값}
    """

    if use_program_id:
        program_unique = program_df.drop_duplicates(subset=['프로그램ID'])
    else:
        program_unique = program_df.copy()

    # 전체 프로그램(문서) 수
    N = len(program_unique)

    # 모든 태그 수집
    total_tag = set()
    for tags in program_unique['프로그램 태그'].dropna():
        total_tag.update([t.strip() for t in tags.split(',') if t.strip()])

    # 각 태그의 등장 문서 수 계산
    tag_count = dict.fromkeys(total_tag, 0)
    for tags in program_unique['프로그램 태그'].dropna():
        for t in [x.strip() for x in tags.split(',') if x.strip()]:
            tag_count[t] += 1

    # IDF 계산
    tag_idf = {t: log10(N / n) if n > 0 else 0 for t, n in tag_count.items()}

    print(f"✅ 태그 IDF 계산 완료: {len(tag_idf)}개 태그")
    return tag_idf

def build_tag_features(program_df, tag_idf, alpha=0.5):
    """
    프로그램별 태그 기반 벡터 생성 (순서 가중치 적용 TF-IDF)
    """
    total_tag = sorted(tag_idf.keys())
    tag_representation = pd.DataFrame(0.0, columns=total_tag, index=program_df.index)

    for idx, row in tqdm(program_df.iterrows(), total=len(program_df), desc="태그 벡터 생성 중"):
        
        # 1. 태그 리스트 추출 및 공백 제거
        tags = [t.strip() for t in str(row['프로그램 태그']).split(',') if t.strip()]
        
        # 2. TF (Term Frequency) 계산
        # Counter를 사용하여 프로그램 내에서 태그별 등장 횟수(TF)를 계산합니다.
        # (Counter를 사용하려면 from collections import Counter 필요)
        from collections import Counter
        tag_tf = Counter(tags)
        
        n = len(tags)

        # 3. 순서 가중치 및 TF-IDF 계산
        for i, t in enumerate(tags):
            if t in tag_idf:
                
                # 순서 기반 지수 감쇠 가중치
                position_weight = exp(-alpha * i)
                
                # TF(tag_tf[t])를 가져와 곱함
                final_weight = tag_idf[t] * position_weight * tag_tf[t]
                
                # at: 성능 최적화된 개별 셀 업데이트
                tag_representation.at[idx, t] = final_weight

    print("✅ 태그 기반 벡터 생성 완료")
    return tag_representation


# =========================================
# 1-2. 그 외 텍스트 Feature
# =========================================

def build_text_features(program_df, max_features): # 최대 max_features개 단어 --> 조정 가능
    """프로그램명 + 주제 + 소개문 기반 TF-IDF 벡터 생성"""
    text_data = (
        program_df['프로그램명'].fillna('') + ' ' +
        program_df['프로그램주제'].fillna('') + ' ' +
        program_df['프로그램 소개'].fillna('')
    )

    tfidf = TfidfVectorizer(max_features=max_features) 
    text_features = tfidf.fit_transform(text_data).toarray()

    print(f"텍스트 TF-IDF 벡터 shape: {text_features.shape}")
    return pd.DataFrame(text_features, index=program_df.index), tfidf


# =========================================
# 2. 수치형+범주형 Feature 
# =========================================

def build_numeric_features(program_df):
    """
    핵심역량 + 프로그램 특성 수치형 피처 스케일링
    ------------------------------------------------
    Args:
        program_df : pd.DataFrame
    Returns:
        numeric_features : pd.DataFrame
    """
    num_cols = [
        '프로그램 시간', '마일리지', '참여자수', '이수자수', 
        '이수율', '핵심역량평균', 'HITS', 'log_HITS', 'HITS_rank' # 조회수 관련 피처 추가
    ] + [c for c in program_df.columns if '핵심역량점수' in c]

    num_cols = [c for c in num_cols if c in program_df.columns]
    numeric_features = program_df[num_cols].fillna(0).copy()

    # 0~1 정규화
    scaler = MinMaxScaler()
    numeric_features[num_cols] = scaler.fit_transform(numeric_features[num_cols])

    print(f"✅ 수치형 피처 스케일링 완료 ({len(num_cols)}개 변수)")
    return numeric_features

def build_categorical_features(program_df):
    cat_cols = ['프로그램유형1', '프로그램유형2', '교육방법', '프로그램 구분', '주관부서(상위)']
    cat_cols = [c for c in cat_cols if c in program_df.columns]

    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    encoded = encoder.fit_transform(program_df[cat_cols].fillna('미정'))
    
    cat_df = pd.DataFrame(encoded, index=program_df.index)

    print(f"✅ 범주형 피처 인코딩 완료 ({len(cat_cols)}개 컬럼 → {cat_df.shape[1]}개)")
    return cat_df


# =========================================
# 3. 최종 Feature 통합
# =========================================

def build_program_features(program_df, use_program_id=True, alpha=0.5, text_dim=1000):
    """
    최종 피처 통합 (Tag + Text + Numeric + Categorical)
    """
    tag_idf = compute_tag_idf(program_df, use_program_id=use_program_id)
    tag_features = build_tag_features(program_df, tag_idf, alpha=alpha)
    
    text_features, tfidf_model = build_text_features(program_df, max_features=text_dim)
    
    numeric_features = build_numeric_features(program_df)
    
    categorical_features = build_categorical_features(program_df)

    # 피처 통합
    program_features = pd.concat(
        [tag_features, text_features, numeric_features, categorical_features],
        axis=1
    ).fillna(0)

    print(f"🎯 최종 프로그램 Feature Shape: {program_features.shape}")
    return program_features, tfidf_model