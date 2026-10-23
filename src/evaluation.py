"""
 evaluation.py
    1. 성능 평가 함수 정의
"""
import numpy as np
from itertools import combinations
from sklearn.preprocessing import MinMaxScaler

#Precision@K / Recall@K 계산
def evaluate_precision_recall(sim_df, student_data, top_k=5):
    """
    콘텐츠 기반 추천 Precision@K / Recall@K 계산
    sim_df : 프로그램 유사도 행렬 (DataFrame)
    student_data : 학생-프로그램 이수 기록 (DataFrame)
    """
    results = []

    for sid, group in student_data.groupby('이수자ID'):
        programs = list(group['프로그램ID'].unique())
        if len(programs) < 2:
            continue  # 너무 적으면 skip

        # test set 하나 빼기
        test_item = programs[-1]
        train_items = programs[:-1]

        # train 기반 추천 리스트
        scores = sim_df.loc[train_items].mean(axis=0).sort_values(ascending=False)
        top_recs = list(scores.head(top_k).index)

        hit = int(test_item in top_recs)
        results.append(hit)

    precision = np.mean(results)
    print(f"🎯 Precision@{top_k}: {precision:.4f}")
    return precision

# Coverage 계산
def evaluate_coverage(sim_df, top_k=5):
    rec_items = set()
    for pid in sim_df.index:
        recs = list(sim_df.loc[pid].nlargest(top_k).index)
        rec_items.update(recs)
    coverage = len(rec_items) / len(sim_df)
    print(f"🌐 Coverage@{top_k}: {coverage:.4f}")
    return coverage

# Diversity 계산
def evaluate_diversity(sim_df, top_k=5):
    diversities = []
    for pid in sim_df.index:
        recs = list(sim_df.loc[pid].nlargest(top_k).index)
        pairs = list(combinations(recs, 2))
        if not pairs: continue
        sim_values = [sim_df.loc[a,b] for a,b in pairs]
        diversities.append(1 - np.mean(sim_values))  # 유사도 평균의 역수
    diversity = np.mean(diversities)
    print(f"🎨 Diversity@{top_k}: {diversity:.4f}")
    return diversity

# Novelty 계산
def evaluate_novelty(sim_df, program_popularity, top_k=5):
    avg_popularity = []
    for pid in sim_df.index:
        recs = list(sim_df.loc[pid].nlargest(top_k).index)
        avg_popularity.append(np.mean(program_popularity.loc[recs]))
    novelty = 1 - MinMaxScaler().fit_transform(np.array(avg_popularity).reshape(-1,1)).mean()
    print(f"🆕 Novelty@{top_k}: {novelty:.4f}")
    return novelty
