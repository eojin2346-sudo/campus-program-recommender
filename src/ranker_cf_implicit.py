"""
 ranker_cf_implicit.py
    - 이수 여부 기반 협업 필터링 (암묵적 피드백)

 만족도는 59%가 결측이고 응답의 대부분이 5점이라 취향을 구분하지 못한다.
 그래서 만족도 대신 이수 여부를 선호 신호로 사용한다. (이수=1, 미이수=낮은 가중치)

 모델: EASE (Steck, 2019, "Embarrassingly Shallow Autoencoders for Sparse Data")
       https://arxiv.org/abs/1905.03375
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

# 2024학년도 데이터의 검증용 이수 기록으로 선택한 값
INCOMPLETE_WEIGHT = 0.3
REG = 100.0


def build_interactions(student_df, incomplete_weight=INCOMPLETE_WEIGHT):
    """학생 x 프로그램 행렬 (이수=1, 미이수=incomplete_weight, 이력 없음=0)"""
    # 세션이 여러 개면 하나라도 이수한 경우 이수로 본다
    weight = np.where(student_df["이수여부"] == "이수", 1.0, incomplete_weight)
    return (
        pd.Series(weight)
        .groupby([student_df["이수자ID"].astype(str).to_numpy(),
                  student_df["프로그램ID"].astype(str).to_numpy()])
        .max()
        .unstack(fill_value=0.0)
    )


@dataclass
class ImplicitCFModel:
    interactions: pd.DataFrame  # 학생 x 프로그램
    item_weights: np.ndarray    # 프로그램 x 프로그램

    def score(self, student_id):
        """프로그램ID(str)별 추천 점수. 이력이 없는 학생이면 KeyError"""
        row = self.interactions.loc[str(student_id)]
        return pd.Series(row.to_numpy() @ self.item_weights, index=row.index)


def train_implicit_model(student_df, incomplete_weight=INCOMPLETE_WEIGHT, reg=REG):
    """EASE 학습 (닫힌 해, 반복 학습 없음)"""
    interactions = build_interactions(student_df, incomplete_weight)
    X = interactions.to_numpy()
    P = np.linalg.inv(X.T @ X + reg * np.eye(X.shape[1]))
    B = -P / np.diag(P)
    np.fill_diagonal(B, 0.0)  # 자기 자신으로 자기를 예측하지 않도록
    return ImplicitCFModel(interactions, B)


def get_excluded_ids(student_df, program_df, student_id):
    """추천에서 뺄 프로그램ID(str): 이미 이력에 있는 것 + 법정필수 교육"""
    taken = student_df.loc[student_df["이수자ID"].astype(str) == str(student_id), "프로그램ID"]
    return set(taken.astype(str)) | get_mandatory_ids(program_df)


def get_mandatory_ids(program_df):
    """법정필수 교육은 취향과 무관하게 모두 들어야 하므로 추천 대상이 아니다"""
    mandatory = program_df["프로그램명"].str.contains("법정필수", na=False)
    return set(program_df.loc[mandatory, "프로그램ID"].astype(str))


def recommend_with_implicit(model, program_df, student_id, top_n=5):
    """이수 이력 기반 개인화 추천"""
    history = model.interactions.loc[str(student_id)]
    excluded = set(history.index[history > 0]) | get_mandatory_ids(program_df)

    recs = program_df.drop_duplicates(subset=["프로그램ID"])[
        ["프로그램ID", "프로그램명", "프로그램주제", "프로그램유형1", "프로그램유형2"]
    ].copy()
    ids = recs["프로그램ID"].astype(str)
    recs["추천점수"] = ids.map(model.score(student_id)).fillna(0.0)
    return (
        recs[~ids.isin(excluded)]
        .sort_values("추천점수", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
