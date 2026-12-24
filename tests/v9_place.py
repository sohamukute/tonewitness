"""A look after F19 part 2 (e), no test. One recording a song meant the first of three in the closed half, which begins about 21 s into the song, but the second in the learning half (53 s), because v8 had learned from
the first ones. Are the closed songs harder with 2 s, or only their beginnings? Here the first 2 s of the closed half's second recordings. Rows of their own: results/v9/v9_*_closedq2_2.0.pkl
usage: python3 tests/v9_place.py ask|rivals|scan|show"""
import sys
sys.path[:0] = ["versions", "tests"]
import sdrr, v9_bench as B
R = [r for r in sdrr.manifest() if r["reference_id"] not in B.DEV and r["query_id"].endswith("-q2")]; B.recordings = lambda which: R
{"ask": lambda: B.ask("ask", "closedq2", 2.0, None), "rivals": lambda: B.rivals("closedq2", 2.0, None), "scan": lambda: B.scan("ask", "closedq2", 2.0), "show": lambda: B.show("closedq2", [2.0])}[sys.argv[1]]()
