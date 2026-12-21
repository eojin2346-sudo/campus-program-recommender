"""
 evaluation.py
    1. 성능 평가 함수 정의
"""
import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.preprocessing import MinMaxScaler

from ranker_cf_implicit import INCOMPLETE_WEIGHT, REG, get_mandatory_ids, train_implicit_model
from ranker_hybrid import build_item_features, combine_scores, content_scores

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


# =========================================
# 개인화 추천 평가 (Leave-One-Out)
# =========================================
def evaluate_holdout(student_df, program_df, cb_features, top_k=10, alpha=0.9,
                     incomplete_weight=INCOMPLETE_WEIGHT, reg=REG, seed=42):
    """
    학생마다 이수한 프로그램 1개를 숨기고, 추천 Top-K에 다시 나오는지 평가합니다.
    - 대상: 법정필수 교육을 빼고 3개 이상 이수한 학생
    - Recall@K: 숨긴 프로그램이 Top-K에 든 학생 비율
    - NDCG@K: 순위가 높을수록 큰 점수
    - Coverage@K: 한 번이라도 추천된 프로그램 비율
    """
    data = pd.DataFrame({
        "이수자ID": student_df["이수자ID"].astype(str),
        "프로그램ID": student_df["프로그램ID"].astype(str),
        "이수여부": student_df["이수여부"],
    })
    mandatory = get_mandatory_ids(program_df)

    # 학생별로 이수 프로그램 1개를 무작위로 숨김
    done = data[(data["이수여부"] == "이수") & ~data["프로그램ID"].isin(mandatory)].drop_duplicates()
    done = done[done.groupby("이수자ID")["프로그램ID"].transform("size") >= 3]
    held = done.groupby("이수자ID").sample(1, random_state=seed).set_index("이수자ID")["프로그램ID"]
    train = data[data["이수자ID"].map(held) != data["프로그램ID"]]

    model = train_implicit_model(train, incomplete_weight, reg)
    item_features = build_item_features(program_df, cb_features)
    items = item_features.index
    completed = train[train["이수여부"] == "이수"].drop_duplicates()
    popularity = completed["프로그램ID"].value_counts().reindex(items, fill_value=0).astype(float)
    liked = completed.groupby("이수자ID")["프로그램ID"].agg(set)
    seen = train.groupby("이수자ID")["프로그램ID"].agg(set)

    ranks, shown = {}, {}
    for sid, target in held.items():
        cb = content_scores(item_features, liked[sid])
        scores = combine_scores(model.score(sid), cb, alpha)
        candidates = ~items.isin(seen[sid] | mandatory)
        for name, s in {
            "인기순": popularity,
            "콘텐츠": scores["CB_score"],
            "CF(이수 기반)": scores["CF_score"],
            "하이브리드": scores["Hybrid_score"],
        }.items():
            top = s[candidates].sort_values(ascending=False, kind="stable").index[:top_k]
            hit = np.flatnonzero(top == target)
            ranks.setdefault(name, []).append(hit[0] if len(hit) else np.inf)
            shown.setdefault(name, set()).update(top)

    result = pd.DataFrame({
        name: {
            f"Recall@{top_k}": np.mean(np.isfinite(r)),
            f"NDCG@{top_k}": np.mean(1 / np.log2(np.array(r) + 2)),
            f"Coverage@{top_k}": len(shown[name]) / len(items),
        } for name, r in ranks.items()
    }).T
    result.attrs["n_students"] = len(held)
    return result


if __name__ == "__main__":
    from features import build_program_features
    from preprocess import clean_program, clean_student, load_data

    program, student = load_data()
    program, student = clean_program(program), clean_student(student)
    features, _ = build_program_features(program)
    result = evaluate_holdout(student, program, features)
    print(f"\n📊 평가 대상 학생 {result.attrs['n_students']:,}명")
    print(result.round(4).to_string())
