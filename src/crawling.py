"""
 crawling.py
    1. 숙명.wise 웹 크롤링 후 program_hits 파일 생성
"""

from bs4 import BeautifulSoup
import requests
import urllib.request
import re
import os
import numpy as np
import pandas as pd
import time
from tqdm import tqdm
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

# ====================================================================
# 설정 변수
# ====================================================================
BASE_URL = "https://wise.sookmyung.ac.kr"
LIST_URL_FORMAT = BASE_URL + "/ko/program/all/list/0/{}?status=completed&keyword=2024&sort=applicant" 
START_PAGE = 1
END_PAGE = 44 
all_program_data = []

# CSS 선택자 (가장 확실한 프로그램 컨테이너)
ITEM_SELECTOR = 'div[data-role="item"]'
LIST_CONTAINER_SELECTOR = 'ul[data-role="list"]'

# ====================================================================
# WebDriver 설정 및 크롤링 시작
# ====================================================================

# 1. Chrome WebDriver 초기화
# ⚠️ Chrome 드라이버가 시스템 PATH에 있거나, 지정된 경로에 있어야 합니다.
options = webdriver.ChromeOptions()
options.add_argument('headless') # 브라우저 창을 띄우지 않고 실행 (선택 사항)
options.add_argument("window-size=1920,1080")
options.add_argument("disable-gpu")
driver = webdriver.Chrome(options=options)

print(f"🔗 {START_PAGE}페이지부터 {END_PAGE}페이지까지 Selenium 크롤링을 시작합니다.")

for page_num in range(START_PAGE, END_PAGE + 1):
    url = LIST_URL_FORMAT.format(page_num)
    
    try:
        driver.get(url)
        
        # 2. JavaScript 렌더링 대기 (가장 중요한 부분)
        # 프로그램 목록 UL 태그가 화면에 나타날 때까지 최대 20초 대기
        WebDriverWait(driver, 20).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, LIST_CONTAINER_SELECTOR))
        )
        
        # 3. 렌더링된 HTML 가져오기 및 BeautifulSoup 파싱
        soup = BeautifulSoup(driver.page_source, 'html.parser')
        
        # 프로그램 목록 아이템 선택
        program_items = soup.select(ITEM_SELECTOR)
        
        if not program_items:
            print(f"⚠️ {page_num}페이지에서 프로그램을 찾지 못했습니다. 목록이 끝났거나 오류입니다.")
            if page_num > 1: # 1페이지가 아닌데 데이터가 없으면 중단
                 break
            else: # 1페이지인데 데이터가 없으면 오류이므로 다음 페이지 시도
                 continue

        # --- (이후 데이터 추출 로직은 동일합니다) ---
        for item in program_items:
            a_tag = item.select_one('a')
            if not a_tag:
                continue
                
            program_id = a_tag.get('data-idx', 'N/A')
            #detail_link = BASE_URL + a_tag.get('href', 'N/A')
            
            title_tag = a_tag.select_one('b.title')
            program_title = title_tag.text.strip() if title_tag else "N/A"
            
            hit_tag = a_tag.select_one('div.hit span.hit')
            hits = hit_tag.text.strip().replace('HITS', '').strip() if hit_tag else "N/A"

            #status_label = a_tag.select_one('label b.lh_38')
            #status = status_label.text.strip() if status_label else "N/A"
            
            #institution = a_tag.select_one('span.institution')
            #institution_name = institution.text.strip() if institution else "N/A"

            #progress_label = a_tag.select_one('div.content div.info_signin span.progress')
            #progress = progress_label.text.strip().replace('\n', ' ') if progress_label else "N/A"


            all_program_data.append({
                '페이지': page_num,
                '프로그램명': program_title,
                '프로그램ID': program_id,
                #'기관': institution_name,
                #'인원현황': progress,
                #'신청상태': status,
                '조회수(HITS)': hits,
                #'세부링크': detail_link
            })

        print(f"✅ {page_num}페이지에서 {len(program_items)}개 프로그램 수집 완료.")

    except Exception as e:
        print(f"❌ {page_num}페이지 처리 중 오류 발생: {e}")
        break # 오류 발생 시 크롤링 중단


# 4. 드라이버 종료 및 최종 결과 정리
driver.quit()
df_programs = pd.DataFrame(all_program_data)

# ====================================================================
# 크롤링 데이터 타입 obj -> int 변환
# ====================================================================
# 1. '조회수(HITS)'
df_programs['HITS'] = pd.to_numeric(
    df_programs['조회수(HITS)'], 
    errors='coerce'  # 숫자 변환 불가능한 값(만약 있다면)은 NaN으로 만듦
)

# 2. 프로그램ID
df_programs['프로그램ID'] = pd.to_numeric(
    df_programs['프로그램ID'], 
    errors='coerce'
).fillna(0).astype(int)

# 4. 최종 결과 컬럼만 선택
df_final_hits = df_programs[['프로그램ID', '프로그램명', 'HITS']].copy()

print("✅ 조회수 피처 정제 완료 (단순화 버전).")
print(df_final_hits.head())
print(df_final_hits.info())

# ====================================================================
# CSV 파일 저장 
# ====================================================================
# 현재 작업 디렉토리 (C:\SM_Project\SM_Data_Project)를 기준으로 경로를 생성합니다.
data_dir = os.path.join(os.getcwd(), 'data')
output_path = os.path.join(data_dir, 'program_hits.csv')

# ⚠️ 폴더가 존재하지 않는다는 오류를 대비하여 다시 한번 생성 명령어를 추가합니다.
# (폴더가 이미 있다면 무시되므로 안전합니다.)
try:
    os.makedirs(data_dir, exist_ok=True) 
    print(f"✅ 데이터 저장 디렉토리 확인/생성 완료: {data_dir}")
except Exception as e:
    # 이 단계에서 오류가 난다면 심각한 OS 권한 문제입니다.
    print(f"❌ 데이터 디렉토리 생성 오류: {e}")


# 3. CSV 파일로 저장
try:
    df_final_hits.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n💾 성공적으로 'program_hits.csv' 파일을 저장했습니다.")
    print(f"저장 경로: {output_path}")
    
except Exception as e:
    print(f"\n❌ 파일 저장 최종 오류 발생: {e}")# ✅ 중복 제거 (프로그램 단위)