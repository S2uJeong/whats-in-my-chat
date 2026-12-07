import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.routes import create_app
from app.config import Settings
from app.llm.embedder import FakeEmbedder
from app.llm.fake import FakeLLM
from app.store.repo import set_status
from tests.llm.helpers import res

F = Path(__file__).parent.parent / "fixtures"
TXT = (F / "kakao_mobile.txt").read_bytes()
EXTRA = ("2026. 7. 22. 오후 7:10, 가나 : 추가1\n2026. 7. 22. 오후 7:10, 다라 : 추가2\n"
         "2026. 7. 22. 오후 7:11, 마바 : 추가3\n").encode()
SUMMARY = res('{"summary":"s","tags":["약속"],"schedule_candidates":[]}')
GOOD = json.dumps({"answer": "7시", "claims": [{"text": "7시", "citations": [{"seq": 3, "quote": "시간 : 7시"}]}],
                   "not_found": False}, ensure_ascii=False)


@pytest.fixture
def env(conn, tmp_path):
    llm = FakeLLM({"input": [SUMMARY] * 20})
    app = create_app(conn=conn, llm=llm, embedder=FakeEmbedder(), settings=Settings(),
                     feedback_path=tmp_path / "private" / "feedback.jsonl")
    return TestClient(app), llm, conn, tmp_path


def upload(client, data=TXT, name="Talk.txt", cid=None, roles=None):
    form = {"conversation_id": str(cid)} if cid else {}
    r = client.post("/api/uploads", files={"file": (name, data)}, data=form)
    assert r.status_code == 200, r.text
    p = r.json()
    c = client.post(f"/api/uploads/{p['token']}/confirm", json={"roles": roles or {"가나": "me"}})
    return p, c


def test_upload_preview_then_confirm(env):
    client, _, conn, _ = env
    p, c = upload(client)
    assert {"name": "가나", "count": 1, "suggested_role": "friend"} in p["speakers"]
    assert p["merge_status"] == "first" and p["new_count"] > 5
    body = c.json()
    assert c.status_code == 200 and body["added_count"] == p["new_count"]
    assert client.get(f"/api/conversations/{body['conversation_id']}/status").json() == {"status": "ready"}


def test_reupload_adds_only_new(env):
    client, _, _, _ = env
    _, c = upload(client)
    cid = c.json()["conversation_id"]
    r = client.post("/api/uploads", files={"file": ("Talk.txt", TXT + EXTRA)}, data={"conversation_id": str(cid)}).json()
    assert r["new_count"] == 3 and r["merge_status"] == "overlap"
    assert {"name": "가나", "count": 2, "suggested_role": "me"} in r["speakers"]
    c2 = client.post(f"/api/uploads/{r['token']}/confirm", json={"roles": {}}).json()
    assert c2["added_count"] == 3 and c2["conversation_id"] == cid


def test_new_room_suggests_known_me(env):
    client, _, _, _ = env
    upload(client)
    r = client.post("/api/uploads", files={"file": ("Talk.txt", TXT)}).json()
    assert {"name": "가나", "count": 1, "suggested_role": "me"} in r["speakers"]


def test_question_while_processing_409(env):
    client, _, conn, _ = env
    _, c = upload(client)
    cid = c.json()["conversation_id"]
    set_status(conn, cid, "processing")
    r = client.post(f"/api/conversations/{cid}/questions", json={"question": "q"})
    assert r.status_code == 409 and r.json() == {"error": "processing"}


def test_ask_returns_answer_and_citations(env):
    client, llm, _, _ = env
    _, c = upload(client)
    cid = c.json()["conversation_id"]
    llm.script["input"] = [res("schedule")]
    llm.script["analysis"] = [res(GOOD)]
    llm.script["verify"] = [res('[{"index":0,"supported":true,"reason":""}]'), res('{"ok":true,"issues":[]}')]
    r = client.post(f"/api/conversations/{cid}/questions", json={"question": "몇 시?"}).json()
    assert r["answer"]["answer"] == "7시" and r["verdict"]["passed"] is True
    assert r["citations"]["3"].endswith("가나(나): 시간 : 7시")
    assert r["qa_id"] > 0


def test_unsupported_format_422(env):
    client, _, _, _ = env
    r = client.post("/api/uploads", files={"file": ("x.json", b"{}")})
    assert r.status_code == 422 and r.json()["error"] == "unsupported_format"


def test_list_and_delete(env):
    client, _, _, _ = env
    _, c = upload(client)
    cid = c.json()["conversation_id"]
    rows = client.get("/api/conversations").json()
    assert rows[0]["id"] == cid and rows[0]["room_name"] == "Talk_2026.8.1 19:34-1.txt"
    assert client.delete(f"/api/conversations/{cid}").status_code == 204
    assert client.get("/api/conversations").json() == []
    assert client.delete(f"/api/conversations/{cid}").status_code == 404


def test_messages_around(env):
    client, _, _, _ = env
    _, c = upload(client)
    cid = c.json()["conversation_id"]
    out = client.get(f"/api/conversations/{cid}/messages", params={"around": 4, "radius": 1}).json()
    assert len(out) == 3 and out[1].startswith("[#4 ")


def test_feedback_written(env):
    client, llm, _, tmp = env
    _, c = upload(client)
    cid = c.json()["conversation_id"]
    llm.script["input"] = [res("schedule")]
    llm.script["analysis"] = [res(GOOD)]
    llm.script["verify"] = [res('[{"index":0,"supported":true,"reason":""}]'), res('{"ok":true,"issues":[]}')]
    qa = client.post(f"/api/conversations/{cid}/questions", json={"question": "몇 시?"}).json()["qa_id"]
    assert client.post(f"/api/qa/{qa}/feedback", json={"correct_answer": "7시 맞음"}).status_code == 200
    line = json.loads((tmp / "private" / "feedback.jsonl").read_text().splitlines()[0])
    assert line["question"] == "몇 시?" and line["correct_answer"] == "7시 맞음" and line["conversation_id"] == cid
