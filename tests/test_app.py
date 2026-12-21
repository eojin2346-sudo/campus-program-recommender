from pathlib import Path

import pytest

pytest.importorskip("streamlit")
import streamlit as st
from streamlit.testing.v1 import AppTest

import preprocess

APP = str(Path(__file__).resolve().parents[1] / "app" / "ui_streamlit.py")


@pytest.fixture
def app(monkeypatch, program, student):
    monkeypatch.setattr(preprocess, "load_data", lambda: (program.copy(), student.copy()))
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    return at


def button(at, text):
    return next(b for b in at.button if text in b.label)


def login(at, sid):
    at.sidebar.text_input[0].input(sid)
    return button(at, "로그인").click().run()


def test_login_shows_recommendations_that_survive_rerun(app):
    login(app, "d-0")
    assert len(app.dataframe) == 1
    app.run()
    assert len(app.dataframe) == 1


def test_hybrid_button_shows_recommendations(app):
    login(app, "d-0")
    button(app, "맞춤 추천").click().run()
    assert not app.exception
    assert len(app.dataframe) == 2


def test_cold_start_student_can_use_chatbot(app):
    login(app, "신입생")
    next(t for t in app.text_input if "관심사" in t.label).input("데이터 분석")
    next(b for b in app.button if b.label == "추천 받기").click().run()
    assert not app.exception
    recs = app.dataframe[0].value
    assert recs["프로그램ID"].is_unique
    assert recs["프로그램명"].iloc[0].startswith("데이터")
