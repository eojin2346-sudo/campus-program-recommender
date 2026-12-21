"""
 ranker_cf_latent.py
    - 잠재요인 기반 협업 필터링 추천 모듈 (SVD / Matrix Factorization)
    - 만족도를 예측하는 비교용 모델. 앱은 ranker_cf_implicit.py를 사용한다.
"""

# =========================================
# 잠재요인 기반 협업 필터링 (SVD / Matrix Factorization)
# =========================================

import pandas as pd
from surprise import SVD, Dataset, Reader
from surprise.model_selection import train_test_split
from surprise import accuracy
from tqdm import tqdm

# =========================================
# 1️⃣ 데이터 변환
# =========================================
def build_surprise_dataset(student_df):
    """
    Surprise 라이브러리용 Dataset 생성
    - 이수자ID, 프로그램ID, 만족도평균
    """
    df = student_df[["이수자ID", "프로그램ID", "만족도평균"]].dropna(subset=["프로그램ID", "만족도평균"])
    # 예측할 때와 ID 타입이 다르면 모든 프로그램이 '처음 보는 항목'이 되므로 str로 통일
    df = df.astype({"이수자ID": str, "프로그램ID": str})

    reader = Reader(rating_scale=(0, 5))
    data = Dataset.load_from_df(df[["이수자ID", "프로그램ID", "만족도평균"]], reader)
    return data


# =========================================
# 2️⃣ 모델 학습 및 평가
# =========================================
def train_svd_model(student_df):
    """
    SVD 기반 협업 필터링 모델 학습 및 성능평가
    """
    print("🚀 SVD 모델 학습 시작...")
    data = build_surprise_dataset(student_df)

    # Train / Test Split
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

    # 모델 정의 (하이퍼파라미터 조정 가능)
    model = SVD(n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02, random_state=42)
    model.fit(trainset)

    # 예측 및 평가
    preds = model.test(testset)
    rmse = accuracy.rmse(preds)
    mae = accuracy.mae(preds)

    print(f"✅ 학습 완료 | RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    return model


# =========================================
# 3️⃣ 학생별 프로그램 추천
# =========================================
def recommend_with_svd(model, student_df, program_df, student_id, top_n=5):
    """
    SVD 기반 개인화 추천
    """
    taken = set(student_df.loc[student_df["이수자ID"].astype(str) == str(student_id), "프로그램ID"])

    preds = []
    for pid in program_df["프로그램ID"].unique():
        if pid in taken:
            continue
        est = model.predict(str(student_id), str(pid)).est
        preds.append((pid, est))

    preds = sorted(preds, key=lambda x: x[1], reverse=True)[:top_n]

    # 중복 프로그램 제거 (중요!)
    program_unique = program_df.drop_duplicates(subset=["프로그램ID"])

    # 추천 결과 매핑
    rec_df = program_unique[
        program_unique["프로그램ID"].isin([p[0] for p in preds])
    ][["프로그램ID", "프로그램명", "프로그램주제", "프로그램유형1", "프로그램유형2"]].copy()

    # 예상 만족도 추가 (정렬 순서 기준)
    rec_df = rec_df.merge(
        pd.DataFrame(preds, columns=["프로그램ID", "예상만족도"]),
        on="프로그램ID",
        how="left"
    ).sort_values("예상만족도", ascending=False)

    print(f"🎯 학생 {student_id}의 Top-{top_n} 추천 결과 (SVD 기반)")
    return rec_df.reset_index(drop=True)
