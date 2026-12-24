import pytest

from app.config import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(
        database_url="mssql+pyodbc://user:SECRET-PW@host/db?driver=ODBC+Driver+18+for+SQL+Server",
        openai_api_key="sk-SECRET-KEY",
        openai_model="test-model",
    )


@pytest.fixture
def good_env() -> dict:
    return {
        "DATABASE_URL": "mssql+pyodbc://user:SECRET-PW@host/db?driver=ODBC+Driver+18+for+SQL+Server",
        "OPENAI_API_KEY": "sk-SECRET-KEY",
        "OPENAI_MODEL": "test-model",
    }