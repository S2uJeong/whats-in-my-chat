from __future__ import annotations

import asyncio
import json
import secrets
from contextlib import asynccontextmanager
import time
from dataclasses import asdict
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from app.agents.input.enrichers.base import run_enrichers
from app.agents.input.input_agent import process_conversation
from app.domain import RawMessage, Role
from app.graph import ask
from app.ingest.merge import MergeStatus, merge
from app.llm.provider import LLMOutputError
from app.ingest.speakers import suggest_roles
from app.parsers.archive import parse_upload
from app.parsers.base import UnsupportedFormat
from app.prompting.format import format_message
from app.store import repo
from app.tools.conversation_tools import ConversationTools

TOKEN_TTL = 30 * 60
DEFAULT_FEEDBACK = Path(__file__).resolve().parents[3] / "eval" / "private" / "feedback.jsonl"


class ConfirmBody(BaseModel):
    roles: dict[str, Role] = {}


class QuestionBody(BaseModel):
    question: str


class FeedbackBody(BaseModel):
    correct_answer: str


def _err(status: int, error: str, **extra) -> JSONResponse:
    return JSONResponse({"error": error, **extra}, status_code=status)


def create_app(conn, llm, embedder, settings, feedback_path: Path | None = None, warmup: bool = False) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app):
        if warmup:  # load the embedding model before the first request instead of during it
            await asyncio.to_thread(embedder.embed, ["warmup"])
        yield

    app = FastAPI(title="chat-qa", lifespan=lifespan)
    staged: dict[str, dict] = {}
    feedback_path = Path(feedback_path or DEFAULT_FEEDBACK)

    # A server restart interrupts background processing; let the user retry via /reprocess.
    conn.execute("update conversations set status='failed' where status='processing'")
    conn.commit()

    def exists(cid: int) -> bool:
        return repo.get_status(conn, cid) is not None

    def existing_raw(cid: int) -> list[RawMessage]:
        return [RawMessage(m.sent_at, m.speaker_name, m.content, m.kind) for m in repo.messages(conn, cid)]

    async def process(cid: int) -> None:
        try:
            run_enrichers(conn, cid)
            await process_conversation(conn, cid, llm, embedder, settings)
            repo.set_status(conn, cid, "ready")
        except Exception:
            repo.set_status(conn, cid, "failed")
            raise

    @app.post("/api/uploads")
    async def upload(file: UploadFile = File(...), conversation_id: int | None = Form(None)):
        data = await file.read()
        try:
            pf = parse_upload(file.filename or "upload", data)
        except UnsupportedFormat as e:
            return _err(422, "unsupported_format", line_no=e.line_no, line=e.line)
        except UnicodeDecodeError:
            return _err(422, "unsupported_format", line_no=0, line="not utf-8")
        if conversation_id is not None and not exists(conversation_id):
            return _err(404, "not_found")
        existing = []
        previous: dict[str, Role] = {}
        if conversation_id is not None:
            existing = existing_raw(conversation_id)
            previous = repo.speaker_roles(conn, conversation_id)
        result = merge(existing, pf.messages)
        counts: dict[str, int] = {}
        for m in pf.messages:
            if m.speaker:
                counts[m.speaker] = counts.get(m.speaker, 0) + 1
        roles = suggest_roles(list(counts), repo.me_names(conn), previous)
        now = time.time()
        for k in [k for k, v in staged.items() if v["expires"] < now]:
            del staged[k]
        token = secrets.token_urlsafe(16)
        staged[token] = {"pf": pf, "cid": conversation_id, "result": result, "filename": file.filename,
                         "roles": roles, "expires": now + TOKEN_TTL}
        return {"token": token, "room_name": pf.room_name,
                "speakers": [{"name": n, "count": c, "suggested_role": roles[n].value} for n, c in counts.items()],
                "merge_status": result.status.value, "new_count": len(result.new),
                "suspect_other_room": result.suspect_other_room}

    @app.post("/api/uploads/{token}/confirm")
    async def confirm(token: str, body: ConfirmBody, background: BackgroundTasks):
        st = staged.pop(token, None)
        if st is None or st["expires"] < time.time():
            return _err(404, "token_expired")
        cid = st["cid"]
        if cid is not None:
            status_now = repo.get_status(conn, cid)
            if status_now is None:
                return _err(404, "not_found")
            if status_now == "processing":
                return _err(409, "processing")
            result = merge(existing_raw(cid), st["pf"].messages)   # DB may have changed since preview
        else:
            result = st["result"]
        if result.status == MergeStatus.CONFLICT:
            return _err(409, "conflict")
        if cid is None:
            cid = repo.create_conversation(conn, st["pf"].room_name, st["pf"].source_type)
        roles = {**st["roles"], **body.roles}
        repo.upsert_speakers(conn, cid, roles)
        upload_id = repo.create_upload(conn, cid, st["filename"] or "upload")
        ids = repo.append_messages(conn, cid, upload_id, result.new)
        repo.finish_upload(conn, upload_id, len(ids))
        if ids:
            repo.set_status(conn, cid, "processing")
            background.add_task(process, cid)
        return {"conversation_id": cid, "added_count": len(ids), "merge_status": result.status.value}

    @app.get("/api/conversations")
    async def list_conversations():
        return repo.list_conversations(conn)

    @app.delete("/api/conversations/{cid}")
    async def delete(cid: int):
        if not exists(cid):
            return _err(404, "not_found")
        repo.delete_conversation(conn, cid)
        return Response(status_code=204)

    @app.get("/api/conversations/{cid}/status")
    async def status(cid: int):
        s = repo.get_status(conn, cid)
        return _err(404, "not_found") if s is None else {"status": s}

    @app.post("/api/conversations/{cid}/questions")
    async def question(cid: int, body: QuestionBody):
        s = repo.get_status(conn, cid)
        if s is None:
            return _err(404, "not_found")
        if s != "ready":
            return _err(409, s)
        try:
            r = await ask(conn, cid, body.question, llm, embedder, settings)
        except LLMOutputError as e:
            return _err(502, "llm_error", detail=str(e)[:200])
        except Exception as e:  # upstream API errors (rate limit, overload, network)
            if type(e).__module__.startswith("anthropic"):
                return _err(502, "llm_error", detail=type(e).__name__)
            raise
        seqs = sorted({c.seq for cl in r.answer.claims for c in cl.citations})
        msgs = [m for s_ in seqs for m in repo.messages(conn, cid, s_, s_)]
        anns = repo.annotations_for(conn, [m.id for m in msgs])
        return {"qa_id": r.qa_id, "answer": asdict(r.answer), "verdict": asdict(r.verdict),
                "retries": r.retries, "usage": asdict(r.usage),
                "citations": {str(m.seq): format_message(m, anns.get(m.id, [])) for m in msgs}}

    @app.post("/api/conversations/{cid}/reprocess", status_code=202)
    async def reprocess(cid: int, background: BackgroundTasks):
        s_ = repo.get_status(conn, cid)
        if s_ is None:
            return _err(404, "not_found")
        if s_ == "processing":
            return _err(409, "processing")
        repo.set_status(conn, cid, "processing")
        background.add_task(process, cid)
        return {"status": "processing"}

    @app.get("/api/conversations/{cid}/messages")
    async def around(cid: int, around: int, radius: int = 5):
        if not exists(cid):
            return _err(404, "not_found")
        return ConversationTools(conn, cid, embedder).get_messages(max(1, around - radius), around + radius)

    @app.post("/api/qa/{qa_id}/feedback")
    async def feedback(qa_id: int, body: FeedbackBody):
        row = conn.execute("select conversation_id, question, answer_json from qa_logs where id=?", (qa_id,)).fetchone()
        if row is None:
            return _err(404, "not_found")
        feedback_path.parent.mkdir(parents=True, exist_ok=True)
        with feedback_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"qa_id": qa_id, "conversation_id": row[0], "question": row[1],
                                "answer": json.loads(row[2]), "correct_answer": body.correct_answer},
                               ensure_ascii=False) + "\n")
        return {"ok": True}

    return app
