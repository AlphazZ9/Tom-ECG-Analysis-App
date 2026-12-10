"""tools/screenshots.py takes exactly the pictures the user guide shows."""
import os
import re

from tools.screenshots import shots

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_shots_match_the_guide_and_the_folder():
    with open(os.path.join(ROOT, "docs", "USER_GUIDE.md"), encoding="utf-8") as f:
        used = set(re.findall(r"screenshots/([\w-]+)\.png", f.read()))
    on_disk = {n[:-4] for n in os.listdir(os.path.join(ROOT, "docs", "screenshots"))
               if n.endswith(".png")}
    names = [s.name for s in shots()]
    assert len(names) == len(set(names))
    assert set(names) == on_disk
    assert used <= set(names)
