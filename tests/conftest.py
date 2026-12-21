"""합성 데이터 fixture (실제 학생 데이터는 사용하지 않음)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CORE = [f"핵심역량점수{i}" for i in range(1, 9)]


@pytest.fixture
def program():
    """프로그램 12개(짝수=데이터, 홀수=요리) x 세션 2개 + 법정필수 1개"""
    rows = []
    for pid in range(100, 112):
        topic = "데이터 분석" if pid % 2 == 0 else "요리 실습"
        for session in (1, 2):
            rows.append((pid, session, f"{topic} 프로그램 {pid}", topic))
    rows.append((999, 0, "폭력예방교육_★법정필수의무교육(연1회)★", "의무교육"))
    df = pd.DataFrame(rows, columns=["프로그램ID", "프로그램세부ID", "프로그램명", "프로그램주제"])
    df["프로그램 소개"] = df["프로그램주제"] + " 소개"
    df["프로그램 태그"] = df["프로그램주제"].str.replace(" ", ",")
    df["주관부서(상위)"] = "교육혁신원"
    df["시작일"] = "24-3-4 오전 9:00"
    df["종료일"] = "24-3-4 오후 1:00"
    df["프로그램 구분"] = "비교과"
    df["프로그램유형1"] = "학습"
    df["프로그램유형2"] = "특강"
    df["교육방법"] = "대면"
    for c in ["프로그램 시간", "마일리지", "참여자수", "이수자수"] + CORE:
        df[c] = 1.0
    return df


@pytest.fixture
def student():
    """d*: 짝수 프로그램, c*: 홀수 프로그램을 이수하는 두 취향 집단"""
    rng = np.random.default_rng(0)
    rows = []
    for prefix, start in (("d", 100), ("c", 101)):
        for n in range(30):
            for pid in rng.choice(np.arange(start, 112, 2), 4, replace=False):
                rows.append((f"{prefix}-{n}", int(pid), "이수"))
            rows.append((f"{prefix}-{n}", 999, "이수"))
    df = pd.DataFrame(rows, columns=["이수자ID", "프로그램ID", "이수여부"])
    df["프로그램세부ID"] = 1
    df["만족도평균"] = np.where(np.arange(len(df)) % 2 == 0, np.nan, 5.0)
    df["마일리지"] = 1
    for c in CORE:
        df[c] = 1.0
    return df
