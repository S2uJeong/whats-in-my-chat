from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    model_analysis: str = "claude-opus-5-5"
    model_verify: str = "claude-sonnet-5-5"
    model_input: str = "claude-haiku-5-5"
    db_path: str = "data/app.db"
    chunk_gap_minutes: int = 60
    chunk_max_messages: int = 80
    input_concurrency: int = 8
    user_id: str = "local"
