"""정답셋 평가: uv run --project backend python eval/run_eval.py [--private] [--fake-embedder]"""
import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "backend"))

from app.config import Settings  # noqa: E402
from app.evaluation import load_cases, run_case  # noqa: E402
from app.llm.embedder import BgeM3Embedder, FakeEmbedder  # noqa: E402
from app.llm.provider import AnthropicLLM  # noqa: E402


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--private", action="store_true", help="eval/private/cases 도 포함")
    ap.add_argument("--fake-embedder", action="store_true", help="임베딩 모델 없이 실행")
    args = ap.parse_args()
    settings = Settings()
    llm = AnthropicLLM(settings)
    embedder = FakeEmbedder() if args.fake_embedder else BgeM3Embedder()
    runs = [(c, ROOT / "fixtures") for c in load_cases(ROOT / "cases")]
    if args.private:
        runs += [(c, ROOT / "private" / "fixtures") for c in load_cases(ROOT / "private" / "cases")]
    rows = []
    for case, fixtures in runs:
        r = await run_case(case, fixtures, llm, embedder, settings)
        rows.append(r)
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['id']:<28} verified={r['verified']} "
              f"retries={r['retries']} tokens={r['tokens']}  {r['answer'][:60]!r}")
    n = len(rows) or 1
    print(f"\naccuracy {sum(r['passed'] for r in rows)}/{len(rows)}  "
          f"verified {sum(r['verified'] for r in rows) / n:.0%}  "
          f"avg retries {sum(r['retries'] for r in rows) / n:.2f}  "
          f"avg tokens {sum(r['tokens'] for r in rows) / n:.0f}")


if __name__ == "__main__":
    asyncio.run(main())
