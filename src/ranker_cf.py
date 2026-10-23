'''
ranker_cf.py
    - 아이템 기반 협업 필터링 추천 모듈
    - 사용자 기반 협업 필터링 추천 모듈
'''

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# =========================================
# 1️⃣ 유사도 행렬 계산
# =========================================
def compute_item_similarity(user_item_matrix):
    """
    사용자-아이템 행렬(user_item_matrix)을 입력받아
    프로그램 간 코사인 유사도 행렬을 계산합니다.
    """
    print("📐 아이템 간 유사도 계산 중 ...")
    sim = cosine_similarity(user_item_matrix.T)
    sim_df = pd.DataFrame(sim,
                          index=user_item_matrix.columns,
                          columns=user_item_matrix.columns)
    print("✅ 유사도 행렬 shape:", sim_df.shape)
    return sim_df


# =========================================
# 2️⃣ 유사한 프로그램 Top-N 추천
# =========================================
def recommend_similar_programs(program_id, similarity_df, program_df, top_n=5):
    if program_id not in similarity_df.columns:
        print("⚠️ 해당 프로그램ID가 유사도 행렬에 없습니다.")
        return pd.DataFrame()

    scores = similarity_df[program_id].sort_values(ascending=False)
    scores = scores.drop(program_id)

    top_items = scores.head(top_n).index.tolist()
    top_scores = scores.head(top_n).values

    # 동일 프로그램 ID 중복 제거 (세부ID 여러 개일 수 있음)
    result = program_df.drop_duplicates(subset=["프로그램ID"])
    result = result[result["프로그램ID"].isin(top_items)][
        ["프로그램ID", "프로그램명", "프로그램주제", "프로그램유형1", "프로그램유형2"]
    ].copy()

    # 유사도 점수를 안전하게 매칭
    score_map = dict(zip(top_items, top_scores))
    result["유사도점수"] = result["프로그램ID"].map(score_map)

    print(f"🎯 프로그램 {program_id}와 유사한 프로그램 Top-{top_n}")
    return result.sort_values("유사도점수", ascending=False).reset_index(drop=True)



# =========================================
# 3️⃣ 전체 파이프라인
# =========================================
def item_based_cf_pipeline(user_item_path="../data/user_item_matrix.pkl",
                           program_path="../data/program.csv",
                           save_path="../data/item_similarity.pkl"):
    """
    전체 파이프라인: user-item 행렬 → 유사도 계산 → 저장
    """
    user_item_matrix = pd.read_pickle(user_item_path)
    program_df = pd.read_csv(program_path, encoding="utf-8-sig")

    sim_df = compute_item_similarity(user_item_matrix)
    sim_df.to_pickle(save_path)
    print(f"💾 유사도 행렬 저장 완료: {save_path}")

    return sim_df, program_df




# =========================================
# 4️⃣ 사용자 기반 협업 필터링 (User-based CF)
# =========================================
def compute_user_similarity(user_item_matrix):
    """
    학생(이수자ID) 간 코사인 유사도 행렬 계산
    """
    print("📐 학생 간 유사도 계산 중 ...")
    sim = cosine_similarity(user_item_matrix)
    sim_df = pd.DataFrame(sim,
                          index=user_item_matrix.index,
                          columns=user_item_matrix.index)
    print("✅ 학생 유사도 행렬 shape:", sim_df.shape)
    return sim_df


def recommend_for_student(student_id, user_item_matrix, user_sim_df, program_df, top_n=5):
    """
    특정 학생(student_id)에게 유사 학생의 평점을 기반으로 프로그램을 추천합니다.
    - 이미 이수한 프로그램은 제외합니다.
    """
    if student_id not in user_sim_df.index:
        print("⚠️ 해당 학생ID가 유사도 행렬에 없습니다.")
        return pd.DataFrame()

    sim_scores = user_sim_df.loc[student_id].drop(student_id)
    top_users = sim_scores.sort_values(ascending=False).head(50).index

    weighted_ratings = user_item_matrix.loc[top_users].T.dot(sim_scores[top_users])
    sim_sum = sim_scores[top_users].sum()

    pred_scores = weighted_ratings / sim_sum if sim_sum > 0 else weighted_ratings

    taken = user_item_matrix.loc[student_id]
    pred_scores = pred_scores[taken == 0]

    top_programs = pred_scores.sort_values(ascending=False).head(top_n)
    top_programs_df = pd.DataFrame({
        "프로그램ID": top_programs.index,
        "예상만족도": top_programs.values
    })

    # ✅ 중복된 프로그램ID 제거 (같은 프로그램 여러 세션 중 1개만)
    program_unique = program_df.drop_duplicates(subset=["프로그램ID"])

    # ✅ 병합으로 정확히 1:1 매칭
    result = pd.merge(top_programs_df, program_unique, on="프로그램ID", how="left")

    print(f"🎯 학생 {student_id}에게 추천된 프로그램 Top-{top_n}")
    return result.sort_values("예상만족도", ascending=False).reset_index(drop=True)
