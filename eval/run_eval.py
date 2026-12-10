"""정답셋 평가. 사용법은 docs/evaluation.md 참고.

uv run --project backend python eval/run_eval.py --label E1 --out eval/results/E1.json [--private] [--only id1,id2]
모델 구성은 MODEL_INPUT / MODEL_ANALYSIS / MODEL_VERIFY / EMBEDDER 환경변수(또는 backend/.env)로 바꾼다.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "backend"))

from app.config import Settings  # noqa: E402
from app.evaluation import load_cases, run_case  # noqa: E402
from app.llm.embedder import FakeEmbedder, build_embedder  # noqa: E402
from app.llm.router import build_llm  # noqa: E402


def _fmt(d: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in sorted(d.items())) or "-"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run", help="이 구성의 이름 (예: E1)")
    ap.add_argument("--out", help="결과 JSON 저장 경로")
    ap.add_argument("--private", action="store_true", help="eval/private/cases 도 포함")
    ap.add_argument("--only", help="쉼표로 구분한 케이스 id만 실행")
    ap.add_argument("--fake-embedder", action="store_true", help="임베딩 모델 없이 실행")
    args = ap.parse_args()
    s = Settings()
    llm = build_llm(s)
    embedder = FakeEmbedder() if args.fake_embedder else build_embedder(s)
    config = {"input": s.model_input, "analysis": s.model_analysis, "verify": s.model_verify,
              "embedder": "fake" if args.fake_embedder else s.embedder}
    print(f"[{args.label}] {_fmt(config)}\n")
    runs = [(c, ROOT / "fixtures") for c in load_cases(ROOT / "cases")]
    if args.private:
        runs += [(c, ROOT / "private" / "fixtures") for c in load_cases(ROOT / "private" / "cases")]
    if args.only:
        keep = set(args.only.split(","))
        runs = [r for r in runs if r[0].id in keep]
    rows = []
    for case, fixtures in runs:
        try:
            r = await run_case(case, fixtures, llm, embedder, s)
        except Exception as e:  # one broken case must not hide the others
            r = {"id": case.id, "passed": False, "verified": False, "retries": 0, "tokens": 0,
                 "tokens_by_provider": {}, "upload_tokens_by_provider": {}, "seconds": 0, "answer": f"ERROR {e}"}
        rows.append(r)
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['id']:<26} verified={r['verified']} retries={r['retries']} "
              f"{r['seconds']}s  질문토큰[{_fmt(r['tokens_by_provider'])}]  {r['answer'][:50]!r}")
    n = len(rows) or 1
    total: dict[str, int] = {}
    for r in rows:
        for p, t in r["tokens_by_provider"].items():
            total[p] = total.get(p, 0) + t
    summary = {"label": args.label, "config": config, "cases": len(rows),
               "accuracy": sum(r["passed"] for r in rows) / n, "verified_rate": sum(r["verified"] for r in rows) / n,
               "avg_retries": sum(r["retries"] for r in rows) / n, "avg_seconds": sum(r["seconds"] for r in rows) / n,
               "avg_question_tokens_by_provider": {p: round(t / n) for p, t in total.items()}}
    print(f"\n정확도 {sum(r['passed'] for r in rows)}/{len(rows)}  검증통과 {summary['verified_rate']:.0%}  "
          f"평균 재시도 {summary['avg_retries']:.2f}  평균 {summary['avg_seconds']:.1f}s  "
          f"질문당 토큰[{_fmt(summary['avg_question_tokens_by_provider'])}]")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1))
        print(f"저장: {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
