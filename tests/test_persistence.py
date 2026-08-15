"""
Persistence verification. This is a MANUAL two-run test, not a single pytest
run, because it specifically checks that data survives a process restart --
a single Python process can't kill and restart itself meaningfully.

Procedure (also documented in README.md):

    1. python ingest.py                 # indexes data/, note the chunk count printed
    2. python tests/test_persistence.py --check   # confirms collection.count() > 0
    3. Close the terminal / kill the process entirely
    4. Open a NEW terminal, do NOT run ingest.py again
    5. python tests/test_persistence.py --check   # should show the SAME count,
                                                     with no re-indexing needed

If step 5's count matches step 2's count without calling ingest.py again,
persistence works.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest import get_chroma_collection


def check():
    _, collection = get_chroma_collection()
    count = collection.count()
    print(f"Chroma collection '{collection.name}' currently has {count} chunks.")
    if count == 0:
        print("Collection is EMPTY. Run `python ingest.py` first, then re-run this "
              "script in a fresh process to verify persistence.")
        return False
    print("If this number matches what you saw in a PREVIOUS, separate process "
          "run (without re-running ingest.py in between), persistence is working.")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    ok = check()
    sys.exit(0 if ok else 1)
