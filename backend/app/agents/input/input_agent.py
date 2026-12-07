from __future__ import annotations

import asyncio

from app.agents.input.chunker import split_chunks
from app.llm.provider import LLM, complete_json
from app.prompting.format import format_message
from app.store import repo

SYSTEM = [{"type": "text", "text": (
    "너는 카카오톡 대화 묶음을 정리하는 도우미다. 주어진 메시지만 보고 JSON 하나만 출력한다.\n"
    '형식: {"summary": "2~3문장 요약", "tags": ["주제 태그"], "schedule_candidates": ["약속·일정으로 보이는 내용"]}\n'
    "태그 예: 약속, 장소, 음식, 책, 일, 건강, 돈, 근황, 게임, 운동. 대화에 없는 내용은 쓰지 않는다.")}]


async def process_conversation(conn, conversation_id: int, llm: LLM, embedder, settings,
                               only_from_seq: int | None = None) -> int:
    if only_from_seq is None:
        conn.execute("delete from chunks where conversation_id=?", (conversation_id,))
        conn.commit()
    else:
        repo.delete_chunks_from(conn, conversation_id, only_from_seq)
    kept_end = conn.execute("select coalesce(max(seq_end), 0) from chunks where conversation_id=?",
                            (conversation_id,)).fetchone()[0]
    msgs = [m for m in repo.messages(conn, conversation_id) if m.seq > kept_end]
    ranges = split_chunks(msgs, settings.chunk_gap_minutes, settings.chunk_max_messages)
    if not ranges:
        return 0
    by_seq = {m.seq: m for m in msgs}
    anns = repo.annotations_for(conn, [m.id for m in msgs])
    sem = asyncio.Semaphore(settings.input_concurrency)

    async def one(rng):
        lines = [format_message(by_seq[s], anns.get(by_seq[s].id, [])) for s in range(rng[0], rng[1] + 1)]
        async with sem:
            data, _ = await complete_json(llm, "input", SYSTEM, [{"role": "user", "content": "\n".join(lines)}], 1024)
        return data

    results = await asyncio.gather(*(one(r) for r in ranges))
    texts = [f"{d.get('summary', '')} {' '.join(d.get('tags', []))}" for d in results]
    vectors = embedder.embed(texts)
    for rng, d, v in zip(ranges, results, vectors):
        repo.save_chunk(conn, conversation_id, rng[0], rng[1], d.get("summary", ""), d.get("tags", []), v)
    return len(ranges)
