from app.api.routes import create_app
from app.config import Settings
from app.llm.embedder import build_embedder
from app.llm.router import build_llm
from app.store.db import connect

settings = Settings()
app = create_app(connect(settings.db_path), build_llm(settings), build_embedder(settings), settings, warmup=True)
