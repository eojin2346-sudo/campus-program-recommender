import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def hybrid_recommend(student_id, svd_model, student_df, program_df, cb_features, alpha=0.6, top_n=10):
    # -----------------------------------
    # 0️⃣ 인덱스 정렬 (중요)
    # -----------------------------------
    cb_features = cb_features.copy()
    cb_features.index = program_df["프로그램ID"].astype(str)   # ✅ 인덱스 통일!
    cb_features = cb_features.fillna(0)

    # -----------------------------------
    # 1️⃣ CF 예측 점수 계산 (Surprise SVD)
    # -----------------------------------
    preds_cf = []
    for pid in program_df["프로그램ID"].unique():
        est = svd_model.predict(str(student_id), str(pid)).est
        preds_cf.append((pid, est))
    preds_cf = pd.DataFrame(preds_cf, columns=["프로그램ID", "CF_score"])

    # -----------------------------------
    # 2️⃣ 문자열 변환 (타입 일관성 유지)
    # -----------------------------------
    student_df["이수자ID"] = student_df["이수자ID"].astype(str)
    program_df["프로그램ID"] = program_df["프로그램ID"].astype(str)

    # -----------------------------------
    # 3️⃣ 콘텐츠 기반 유사도 계산
    # -----------------------------------
    taken_ids = student_df.loc[student_df["이수자ID"] == str(student_id), "프로그램ID"]

    if len(taken_ids) == 0:
        # 이수 이력이 없는 학생 → CB 점수 0으로 초기화
        cb_mean = pd.DataFrame({
            "프로그램ID": program_df["프로그램ID"],
            "CB_score": 0
        })
    else:
        # 학생이 이수한 프로그램 벡터만 평균내기
        user_vec = cb_features.loc[cb_features.index.isin(taken_ids)]

        if user_vec.empty:
            user_vec = np.zeros((1, cb_features.shape[1]))
        else:
            user_vec = np.array(user_vec.mean(axis=0)).reshape(1, -1)

        sims = cosine_similarity(user_vec, cb_features)[0]
        cb_mean = pd.DataFrame({
            "프로그램ID": program_df["프로그램ID"],
            "CB_score": sims
        })

    # -----------------------------------
    # 4️⃣ CF + CB 점수 병합
    # -----------------------------------
    merged = (
        program_df.drop_duplicates(subset=["프로그램ID"])[
            ["프로그램ID", "프로그램명", "프로그램주제",
             "프로그램유형1", "프로그램유형2",
             "주관부서(상위)", "시작일", "프로그램 태그"]   # ✅ UI에서 쓰는 컬럼 추가
        ]
        .merge(preds_cf, on="프로그램ID", how="left")
        .merge(cb_mean, on="프로그램ID", how="left")
    )

    # -----------------------------------
    # 5️⃣ 하이브리드 점수 계산
    # -----------------------------------
    merged["Hybrid_score"] = (
        alpha * merged["CF_score"].fillna(0)
        + (1 - alpha) * merged["CB_score"].fillna(0)
    )

    # -----------------------------------
    # 6️⃣ 정렬 및 결과 반환
    # -----------------------------------
    return (
        merged.sort_values("Hybrid_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
