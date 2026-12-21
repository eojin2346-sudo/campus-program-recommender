"""
 ranker_hybrid.py
    - 협업 필터링(이수 기반) + 콘텐츠 기반 점수를 결합한 추천
"""
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from ranker_cf_implicit import get_excluded_ids


def build_item_features(program_df, cb_features):
    """세션 단위 피처를 프로그램ID(str) 단위 평균으로 집계"""
    ids = program_df["프로그램ID"].astype(str).to_numpy()
    return cb_features.fillna(0).groupby(ids).mean()


def content_scores(item_features, liked_ids):
    """좋아한 프로그램들의 평균 벡터와 각 프로그램의 코사인 유사도"""
    liked = item_features.loc[item_features.index.isin(liked_ids)]
    if liked.empty:
        return pd.Series(0.0, index=item_features.index)
    profile = liked.to_numpy().mean(axis=0, keepdims=True)
    return pd.Series(cosine_similarity(profile, item_features.to_numpy())[0],
                     index=item_features.index)


def min_max(scores):
    """CF와 CB의 단위가 다르므로 0~1로 맞춘 뒤 결합"""
    span = scores.max() - scores.min()
    return (scores - scores.min()) / span if span > 0 else scores * 0.0


def combine_scores(cf, cb, alpha):
    cf = min_max(cf.reindex(cb.index, fill_value=0.0))
    cb = min_max(cb)
    return pd.DataFrame({
        "CF_score": cf,
        "CB_score": cb,
        "Hybrid_score": alpha * cf + (1 - alpha) * cb,
    })


def hybrid_recommend(student_id, cf_model, student_df, program_df, cb_features, alpha=0.9, top_n=10):
    """alpha: CF 비중 (1이면 CF만, 0이면 콘텐츠만)"""
    # 이수한 프로그램으로 취향 벡터 생성, 이수가 하나도 없으면 미이수 이력이라도 사용
    history = student_df[student_df["이수자ID"].astype(str) == str(student_id)]
    completed = history[history["이수여부"] == "이수"]
    liked_ids = (history if completed.empty else completed)["프로그램ID"].astype(str)

    cb = content_scores(build_item_features(program_df, cb_features), liked_ids)
    scores = combine_scores(cf_model.score(student_id), cb, alpha)

    recs = program_df.drop_duplicates(subset=["프로그램ID"])[
        ["프로그램ID", "프로그램명", "프로그램주제",
         "프로그램유형1", "프로그램유형2",
         "주관부서(상위)", "시작일", "프로그램 태그"]
    ].copy()
    ids = recs["프로그램ID"].astype(str)
    for col in scores:
        recs[col] = ids.map(scores[col])

    excluded = get_excluded_ids(student_df, program_df, student_id)
    return (
        recs[~ids.isin(excluded)]
        .sort_values("Hybrid_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
