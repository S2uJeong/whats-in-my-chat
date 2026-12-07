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


def _uncovered_runs(conn, conversation_id, msgs):
    covered = set()
    for c in repo.chunks(conn, conversation_id):
        covered.update(range(c["seq_start"], c["seq_end"] + 1))
    runs, cur = [], []
    for m in msgs:
        if m.seq in covered:
            if cur:
                runs.append(cur)
                cur = []
        else:
            cur.append(m)
    if cur:
        runs.append(cur)
    return runs


async def process_conversation(conn, conversation_id: int, llm: LLM, embedder, settings,
                               only_from_seq: int | None = None, rebuild: bool = False) -> int:
    """Summarise+embed every message range not yet covered by a chunk. Each chunk is saved as soon as
    it finishes, so a failure keeps finished work and a re-run only fills the gaps."""
    if rebuild:
        conn.execute("delete from chunks where conversation_id=?", (conversation_id,))
        conn.commit()
    elif only_from_seq is not None:
        repo.delete_chunks_from(conn, conversation_id, only_from_seq)
    msgs = repo.messages(conn, conversation_id)
    ranges = [r for run in _uncovered_runs(conn, conversation_id, msgs)
              for r in split_chunks(run, settings.chunk_gap_minutes, settings.chunk_max_messages)]
    if not ranges:
        return 0
    by_seq = {m.seq: m for m in msgs}
    anns = repo.annotations_for(conn, [m.id for m in msgs])
    sem = asyncio.Semaphore(settings.input_concurrency)

    async def one(rng):
        lines = [format_message(by_seq[s], anns.get(by_seq[s].id, [])) for s in range(rng[0], rng[1] + 1)]
        async with sem:
            data, _ = await complete_json(llm, "input", SYSTEM, [{"role": "user", "content": "\n".join(lines)}], 1024)
        text = f"{data.get('summary', '')} {' '.join(data.get('tags', []))}"
        vec = (await asyncio.to_thread(embedder.embed, [text]))[0]
        repo.save_chunk(conn, conversation_id, rng[0], rng[1], data.get("summary", ""), data.get("tags", []), vec)

    results = await asyncio.gather(*(one(r) for r in ranges), return_exceptions=True)
    errors = [e for e in results if isinstance(e, BaseException)]
    if errors:
        raise errors[0]
    return len(ranges)
