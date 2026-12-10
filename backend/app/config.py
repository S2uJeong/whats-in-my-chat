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
    ollama_url: str = "http://localhost:11434"
    ollama_num_ctx: int = 8192
    claude_code_bin: str = "claude"
    embedder: str = "local:BAAI/bge-m3"  # or "ollama:bge-m3"
