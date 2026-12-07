"""Exercise the classroom replays without visiting a remote site or starting a run."""
import argparse
import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def check(base):
    edge = Path(os.getenv("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe"
    executable = os.getenv("PAPER_RANK_BROWSER") or (str(edge) if edge.is_file() else None)
    errors = []
    unexpected = []
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=executable)
        context = browser.new_context(viewport={"width": 1440, "height": 1000})

        def local_only(route):
            if not route.request.url.startswith(base + "/"):
                route.abort()
            elif route.request.method != "GET":
                unexpected.append(route.request.url)
                route.abort()
            else:
                route.continue_()

        context.route("**/*", local_only)
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(base + "/sessions?walk=rdma", wait_until="domcontentloaded")
        expect(page.get_by_role("heading", name="RDMA 技术相关论文")).to_be_visible()
        expect(page.get_by_test_id("reading-summary")).to_have_text("21 篇中选 5 篇")
        rows = page.locator("button[data-reading-paper]")
        expect(rows).to_have_count(5)
        expect(page.get_by_test_id("citation-walk")).to_have_count(0)
        third = rows.nth(2)
        expect(third).to_contain_text("原第 17 名")
        third.click()
        steps = page.get_by_test_id("walk-rank-change").locator("li")
        expect(steps).to_have_text(["原序 17", "结合文本 16", "加入引用 3"])
        page.get_by_test_id("walk-simulation-toggle").click()
        expect(page.locator("svg[aria-label='可选择节点的候选论文引文图']")).to_be_visible()
        page.get_by_test_id("walk-reader").click()
        page.get_by_test_id("walk-step").click()
        expect(page.get_by_test_id("walk-event")).to_be_visible()
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

        page.goto(base + "/sessions?walk=fewrel", wait_until="domcontentloaded")
        expect(page.get_by_role("heading", name="FewRel 标注示例")).to_be_visible()
        expect(page.get_by_test_id("reading-summary")).to_have_text("107 篇中选 5 篇")
        expect(page.get_by_test_id("citation-walk")).to_be_visible()
        assert not errors and not unexpected, (errors, unexpected)
        browser.close()
    print("Native RDMA and FewRel replays passed with remote browser requests blocked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8786")
    args = parser.parse_args()
    check(args.base.rstrip("/"))
