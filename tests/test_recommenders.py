import numpy as np
import pandas as pd
import pytest

from features import build_program_features
from preprocess import clean_program, clean_student


def history(student, sid):
    return set(student.loc[student["이수자ID"] == sid, "프로그램ID"])


def test_missing_satisfaction_is_not_turned_into_zero(student):
    cleaned = clean_student(student)
    assert cleaned["만족도평균"].isna().sum() == student["만족도평균"].isna().sum()


# --- 이수 여부 기반 CF ---

def test_interactions_weight_completed_above_incomplete():
    from ranker_cf_implicit import build_interactions
    df = pd.DataFrame({
        "이수자ID": ["a", "a", "a"],
        "프로그램ID": [1, 2, 2],
        "이수여부": ["미이수", "미이수", "이수"],
    })
    m = build_interactions(df, incomplete_weight=0.3)
    assert m.loc["a", "1"] == pytest.approx(0.3)
    assert m.loc["a", "2"] == 1.0  # 세션 중 하나라도 이수하면 이수


def test_cf_recommends_by_taste(student, program):
    from ranker_cf_implicit import recommend_with_implicit, train_implicit_model
    model = train_implicit_model(student, reg=1.0)
    for sid, parity in (("d-0", 0), ("c-0", 1)):
        recs = recommend_with_implicit(model, program, sid, top_n=2)
        assert set(recs["프로그램ID"] % 2) == {parity}


def test_cf_result_is_sorted_unique_new_and_not_mandatory(student, program):
    from ranker_cf_implicit import recommend_with_implicit, train_implicit_model
    student = student[~((student["이수자ID"] == "d-0") & (student["프로그램ID"] == 999))]
    recs = recommend_with_implicit(train_implicit_model(student), program, "d-0", top_n=20)
    assert len(recs) == 8  # 12개 중 이력 4개 제외
    assert recs["프로그램ID"].is_unique
    assert not set(recs["프로그램ID"]) & history(student, "d-0")
    assert 999 not in set(recs["프로그램ID"])
    assert recs["추천점수"].is_monotonic_decreasing


def test_cf_unknown_student_raises(student):
    from ranker_cf_implicit import train_implicit_model
    with pytest.raises(KeyError):
        train_implicit_model(student).score("없는학생")


# --- 하이브리드 ---

@pytest.mark.parametrize("alpha", [0.0, 0.6, 1.0])
def test_hybrid_returns_unique_unseen_programs(student, program, alpha):
    from ranker_cf_implicit import train_implicit_model
    from ranker_hybrid import hybrid_recommend
    program = clean_program(program)
    features, _ = build_program_features(program)
    before = program.copy(), student.copy()
    recs = hybrid_recommend("d-0", train_implicit_model(student, reg=1.0), student,
                            program, features, alpha=alpha, top_n=2)
    assert len(recs) == 2
    assert recs["프로그램ID"].is_unique
    assert not set(recs["프로그램ID"]) & history(student, "d-0")
    assert set(recs["프로그램ID"] % 2) == {0}
    pd.testing.assert_frame_equal(program, before[0])  # 입력을 변경하지 않음
    pd.testing.assert_frame_equal(student, before[1])


# --- SVD (비교용 baseline) ---

def test_svd_scores_differ_between_programs(student, program):
    pytest.importorskip("surprise")
    from ranker_cf_latent import recommend_with_svd, train_svd_model
    rng = np.random.default_rng(1)
    student = student.assign(만족도평균=rng.integers(1, 6, len(student)).astype(float))
    recs = recommend_with_svd(train_svd_model(student), student, program, "d-0", top_n=5)
    assert recs["예상만족도"].nunique() > 1
    assert recs["예상만족도"].is_monotonic_decreasing
    assert not set(recs["프로그램ID"]) & history(student, "d-0")


# --- 오프라인 평가 ---

def test_holdout_evaluation_ranks_cf_above_popularity(student, program):
    from evaluation import evaluate_holdout
    program = clean_program(program)
    features, _ = build_program_features(program)
    result = evaluate_holdout(student, program, features, top_k=2, reg=1.0)
    assert list(result.index) == ["인기순", "콘텐츠", "CF(이수 기반)", "하이브리드"]
    assert result.loc["CF(이수 기반)", "Recall@2"] > result.loc["인기순", "Recall@2"]
    assert result["Recall@2"].between(0, 1).all()
