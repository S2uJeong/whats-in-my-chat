from app.api.routes import create_app
from app.config import Settings
from app.llm.embedder import BgeM3Embedder
from app.llm.provider import AnthropicLLM
from app.store.db import connect

settings = Settings()
app = create_app(connect(settings.db_path), AnthropicLLM(settings), BgeM3Embedder(), settings, warmup=True)
