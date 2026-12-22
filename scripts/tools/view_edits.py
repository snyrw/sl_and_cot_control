"""Build a self-contained HTML viewer for suppression edits.

    view_edits.py results/pilots/<run>        # an editor pilot run (edits.jsonl)
    view_edits.py data/sft/<build>            # an A_easy build (its suppression records)
        [--out FILE]

Writes <dir>/viewer.html unless --out is given. Open it in any browser; nothing is uploaded.
From WSL on Windows: explorer.exe "$(wslpath -w <dir>/viewer.html)".
"""

from __future__ import annotations

import argparse

from cotsl.teachers.edit_viewer import build_viewer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path")
    p.add_argument("--out")
    a = p.parse_args()
    print(f"Wrote {build_viewer(a.path, a.out)}")


if __name__ == "__main__":
    main()
