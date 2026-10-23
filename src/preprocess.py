"""
 preprocess.py
    1. 데이터 로드 (crawling 포함)
    2. 전처리 함수 정의
    3. program, student 데이터 병합
"""
import pandas as pd
import numpy as np
import os

def load_data(program_path=None, student_path=None):
    """프로젝트 어디서 실행하든 data 폴더 자동 탐색"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, ".."))  # src → 프로젝트 루트
    
    if program_path is None:
        program_path = os.path.join(project_root, "data", "program.csv")
    if student_path is None:
        student_path = os.path.join(project_root, "data", "student.csv")

    program = pd.read_csv(program_path, encoding="utf-8-sig")
    student = pd.read_csv(student_path, encoding="utf-8-sig")

    # HITS 자동 병합
    hits_path = os.path.join(project_root, "data", "program_hits.csv")
    if os.path.exists(hits_path):
        try:
            hits = pd.read_csv(hits_path, encoding="utf-8-sig")
            hits = hits.drop_duplicates(subset=['프로그램ID'])

            program = pd.merge(program, hits[['프로그램ID', 'HITS']], on='프로그램ID', how='left')
            
            program['HITS'] = program['HITS'].fillna(0)
            program['log_HITS'] = np.log1p(program['HITS'])
            program['HITS_rank'] = program['HITS'].rank(ascending=False)
            print(f"🔥 HITS 데이터 병합 완료 — {hits.shape[0]}개 프로그램 조회수 추가됨.")
        except Exception as e:
            print(f"⚠️ HITS 병합 중 오류 발생: {e}")
    else:
        print("⚠️ 'program_hits.csv' 파일을 찾을 수 없어 조회수 병합을 건너뜁니다.")
    
    return program, student

def parse_k_time(s):
    s = str(s).strip()
    s = s.replace('오전','AM').replace('오후','PM')
    return pd.to_datetime(s, format='%y-%m-%d %p %I:%M', errors='coerce')

def clean_program(df):
    """비교과 프로그램 데이터 전처리"""
    df = df.copy()

    # 결측치 처리
    df['프로그램 구분'] = df['프로그램 구분'].fillna('미정')
    num_cols = ['프로그램 시간', '마일리지', '참여자수', '이수자수']
    for c in num_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0)

    core_cols = [c for c in df.columns if '핵심역량점수' in c]
    df[core_cols] = df[core_cols].fillna(0)

    # 날짜 포맷 통일
    df['시작일_dt'] = df['시작일'].apply(parse_k_time)
    df['종료일_dt'] = df['종료일'].apply(parse_k_time)

    # 파생변수 생성
    df['이수율'] = np.where(df['참여자수'] > 0, df['이수자수'] / df['참여자수'], 0)
    #df['기간(시간)'] = (((df['종료일_dt'] - df['시작일_dt']).dt.total_seconds())/3600).fillna(0)
    df['핵심역량평균'] = df[core_cols].mean(axis=1)

    return df

def clean_student(df):
    """이수자 데이터 전처리"""
    df = df.copy()

    # 결측치 처리
    df['만족도평균'] = df['만족도평균'].fillna(0)
    core_cols = [c for c in df.columns if '핵심역량점수' in c]
    df[core_cols] = df[core_cols].fillna(0)
    df['마일리지'] = df['마일리지'].fillna(0)

    # 파생변수 생성
    df['핵심역량평균'] = df[core_cols].mean(axis=1)

    return df

def merge_data(program, student):
    """프로그램 ID 기준으로 병합"""
    merged = pd.merge(student, program,
                      on=['프로그램ID', '프로그램세부ID'],
                      how='left',
                      suffixes=('_학생', '_프로그램'))
    return merged

def build_user_item_matrix(student_df, output_path='../data/user_item_matrix.pkl'):
    """
    학생-프로그램 만족도 매트릭스 생성 및 저장
        행: 학생의 특성 (선호 벡터)
        열: 프로그램의 특성 (평균 만족도)
    """
    use_cols = ["이수자ID", "프로그램ID", "만족도평균"]
    df = student_df[use_cols].dropna(subset=["프로그램ID"]).copy()

    # 만족도평균 결측치 처리 (평균대체)
    df['만족도평균'] = df['만족도평균'].fillna(df["만족도평균"].mean())

    # pivot -> matrix
    matrix = df.pivot_table(
        index='이수자ID', 
        columns='프로그램ID', 
        values='만족도평균', 
        aggfunc='mean'
        ).fillna(0)
    
    # 저장
    matrix.to_pickle(output_path)
    print(f"✅ User-Item Matrix 저장 완료: {output_path}")
    print(f"행(학생): {matrix.shape[0]}, 열(프로그램): {matrix.shape[1]}")
    return matrix
