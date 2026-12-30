"""The demo page has its own copy of the analyst. It must give the same answers as the Python one."""
import json, shutil, subprocess
from pathlib import Path
import pytest
from skywarden.agent import Analyst
from skywarden.store import Store

ROOT = Path(__file__).resolve().parent.parent
MORE = ["Which cars came back today?", "Did a red pickup come in?", "How many people were on the field at midnight?", "cars before noon", "anyone on the ring road after 10:30pm", "vehicles between 2 and 3pm", "what happened in the evening?", "Were there people at the courts tonight?", "How many cyclists this afternoon?"]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_page_and_python_agree():
    qs = [q for q, *_ in json.loads((ROOT / "eval/scenario.json").read_text())["questions"]] + MORE
    js = """import {createAnalyst} from './web/agent.js';import fs from 'fs';const r=f=>JSON.parse(fs.readFileSync(f));
            const a=createAnalyst(r('web/index.json'),r('data/site.json'));console.log(JSON.stringify(r(0).map(q=>a(q))))"""
    out = json.loads(subprocess.run(["node", "--input-type=module", "-e", js], input=json.dumps(qs), capture_output=True, text=True, cwd=ROOT, check=True).stdout)
    an = Analyst(Store(ROOT / "data/skywarden.db"), json.loads((ROOT / "data/site.json").read_text()))
    for q, got in zip(qs, out):
        want = an.answer(q)
        if got["intent"] == "search":                          # ranking may differ slightly; the best patrol must not
            assert want["evidence"][0]["flight"] == got["evidence"][0]["flight"], q
        else:
            assert (got["answer"], got["note"]) == (want["answer"], want["note"]), q
            assert [(e["flight"], round(e["t"], 1)) for e in got["evidence"]] == [(e["flight"], round(e["t"], 1)) for e in want["evidence"]], q
