"""Record my own games on the evaluation seeds, for the human baseline.

    python eval/record_human.py

Opens Lane Hopper in a Chromium window. Games go through EVAL_SEEDS in order, starting after the
last one already recorded, and each finished game is appended to results/human/runs.jsonl
(seed, every move with the tick it was pressed on, score, death cause). Each seed is played once:
the first attempt is the one that counts. Close the window to stop; pick up later where you left off.
A game still in progress when the window closes is not saved, and that seed comes up again next time.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from playwright.sync_api import Error as PlaywrightError  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

from env.seeds import EVAL_SEEDS  # noqa: E402
from eval.evaluation import HUMAN_RUNS, ROOT, git_state, load_human_runs  # noqa: E402

GAME_PAGE = ROOT / "lane-hopper" / "index.html"
PROFILE = ROOT / ".playwright-profile"     # keeps your character and settings between sessions


def main():
    done = {r["eval_index"] for r in load_human_runs()}
    todo = [{"index": i, "seed": s} for i, s in enumerate(EVAL_SEEDS) if i not in done]
    if not todo:
        print(f"All {len(EVAL_SEEDS)} eval seeds are recorded in {HUMAN_RUNS.relative_to(ROOT)}.")
        return
    print(f"{len(done)} of {len(EVAL_SEEDS)} eval seeds recorded; next is #{todo[0]['index'] + 1}. "
          "Close the window to stop.")
    HUMAN_RUNS.parent.mkdir(parents=True, exist_ok=True)
    git = git_state()
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(str(PROFILE), headless=False, no_viewport=True,
                                                   args=["--start-maximized"])
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.add_init_script(f"window.__recordSeeds = {json.dumps(todo)};")
        page.goto(GAME_PAGE.as_uri())
        try:
            while True:
                page.wait_for_timeout(500)
                for rec in page.evaluate("window.__records.splice(0)"):
                    rec.update(git)
                    with HUMAN_RUNS.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"eval seed #{rec['eval_index'] + 1}: score {rec['score']} ({rec['death_cause']})")
        except PlaywrightError:
            pass   # window closed
        finally:
            try:
                ctx.close()
            except PlaywrightError:
                pass
    total = load_human_runs()
    if total:
        scores = [r["score"] for r in total]
        print(f"{len(total)} games recorded, mean score {sum(scores) / len(scores):.2f}")


if __name__ == "__main__":
    main()
