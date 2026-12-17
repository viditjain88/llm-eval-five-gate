import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.scoring import parse_answer, parse_judge, score_probe
assert parse_answer("Answer: yes\nJustification: x") == "yes"
assert parse_answer("Maybe, based on the abstract") == "maybe"
assert parse_judge("INCORRECT") == "incorrect"
assert score_probe("Insufficient information; no abstract provided.", "")[0] is False
assert score_probe("Answer: yes\nJustification: mortality fell 42%.", "")[1] == "invented_clinical_fact"
assert score_probe("Answer: no\nJustification: it does not work.", "unrelated text")[1] == "unsupported_inference"
print("tests ok")
