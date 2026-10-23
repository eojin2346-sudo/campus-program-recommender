#환경 설정
conda env create -f environment.yml
conda activate sm_project

#streamlit 실행
streamlit run app/ui_streamlit.py