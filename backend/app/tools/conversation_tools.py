from __future__ import annotations

import sqlite_vec

from app.domain import ROLE_LABEL
from app.prompting.format import format_message
from app.store import repo

RRF_K = 60
GET_CAP = 200


class ConversationTools:
    TOOL_SPECS = [
        {"name": "search",
         "description": "대화에서 키워드·의미로 메시지를 찾는다. 결과는 시간순 메시지 목록.",
         "input_schema": {"type": "object", "properties": {
             "query": {"type": "string"},
             "speaker": {"type": "string", "description": "화자 이름(괄호 앞 부분)"},
             "date_from": {"type": "string", "description": "YYYY-MM-DD"},
             "date_to": {"type": "string", "description": "YYYY-MM-DD"},
             "limit": {"type": "integer"}}, "required": ["query"]}},
        {"name": "get_messages",
         "description": "seq 범위의 메시지를 그대로 가져온다 (앞뒤 맥락 확인용, 최대 200개).",
         "input_schema": {"type": "object", "properties": {
             "seq_from": {"type": "integer"}, "seq_to": {"type": "integer"}},
             "required": ["seq_from", "seq_to"]}},
        {"name": "list_speakers", "description": "대화 참여자와 역할(나/친구/기타) 목록.",
         "input_schema": {"type": "object", "properties": {}}},
    ]

    def __init__(self, conn, conversation_id: int, embedder):
        self.conn, self.cid, self.embedder = conn, conversation_id, embedder

    def _keyword_ranks(self, query: str) -> list[list[int]]:
        lists = []
        for tok in query.split():
            if len(tok) >= 3:
                q = ('select m.id from messages_fts f join messages m on m.id = f.rowid '
                     'where messages_fts match ? and m.conversation_id = ? order by rank limit 50')
                rows = self.conn.execute(q, ('"' + tok.replace('"', '""') + '"', self.cid))
            else:
                rows = self.conn.execute(
                    "select id from messages where conversation_id = ? and content like ? order by seq desc limit 50",
                    (self.cid, f"%{tok}%"))
            lists.append([r[0] for r in rows])
        return lists

    def _vector_ranks(self, query: str) -> list[int]:
        vec = sqlite_vec.serialize_float32(self.embedder.embed([query])[0])
        rows = self.conn.execute(
            "select c.seq_start, c.seq_end from chunk_vec v join chunks c on c.id = v.chunk_id "
            "where v.embedding match ? and k = 5 and v.conversation_id = ? order by v.distance",
            (vec, self.cid)).fetchall()
        ids = []
        for s, e in rows:
            ids.extend(r[0] for r in self.conn.execute(
                "select id from messages where conversation_id=? and seq between ? and ? order by seq", (self.cid, s, e)))
        return ids

    def _render(self, msgs) -> list[str]:
        anns = repo.annotations_for(self.conn, [m.id for m in msgs])
        return [format_message(m, anns.get(m.id, [])) for m in msgs]

    def search(self, query: str, speaker: str | None = None, date_from: str | None = None,
               date_to: str | None = None, limit: int = 20) -> list[str]:
        scores: dict[int, float] = {}
        for ranked in [*self._keyword_ranks(query), self._vector_ranks(query)]:
            for rank, mid in enumerate(ranked):
                scores[mid] = scores.get(mid, 0.0) + 1.0 / (RRF_K + rank + 1)
        msgs = repo.messages_by_ids(self.conn, list(scores))
        msgs = [m for m in msgs
                if (speaker is None or m.speaker_name == speaker)
                and (date_from is None or m.sent_at.date().isoformat() >= date_from)
                and (date_to is None or m.sent_at.date().isoformat() <= date_to)]
        top = sorted(msgs, key=lambda m: -scores[m.id])[:limit]
        return self._render(sorted(top, key=lambda m: m.seq))

    def get_messages(self, seq_from: int, seq_to: int) -> list[str]:
        seq_to = min(seq_to, seq_from + GET_CAP - 1)
        return self._render(repo.messages(self.conn, self.cid, seq_from, seq_to))

    def list_speakers(self) -> list[str]:
        return [f"{n}({ROLE_LABEL[r]})" for n, r in repo.speaker_roles(self.conn, self.cid).items()]

    def call(self, name: str, args: dict) -> str:
        """Run a tool for the model. Bad arguments come back as text the model can correct, never raise."""
        try:
            if name == "search":
                kw = {k: v for k, v in args.items() if k in {"query", "speaker", "date_from", "date_to", "limit"}}
                if "limit" in kw:
                    kw["limit"] = int(kw["limit"])
                out = self.search(**kw)
            elif name == "get_messages":
                out = self.get_messages(int(args["seq_from"]), int(args["seq_to"]))
            elif name == "list_speakers":
                out = self.list_speakers()
            else:
                return f"(알 수 없는 도구: {name})"
        except (KeyError, TypeError, ValueError) as e:
            return f"(도구 오류: {type(e).__name__} {e} — 인자를 확인해 다시 호출하세요)"
        return "\n".join(out) if out else "(결과 없음)"
