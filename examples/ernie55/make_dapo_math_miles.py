"""Convert DAPO-Math messages with verifier ground truth to Miles prompt/label JSONL."""

import argparse
import json
from pathlib import Path


def convert(row):
    (verifier,) = row["verifier"]
    assert verifier["name"] == "v_math_answer_eval_v5" and verifier["ground_truth"]
    assert [m["role"] for m in row["prompt"]] == ["user"]
    content = row["prompt"][0]["content"]
    if not isinstance(content, str):
        assert all(part.get("type") == "text" for part in content)
        content = "".join(part["text"] for part in content)
    return {"prompt": [{"role": "user", "content": content}], "label": verifier["ground_truth"]}


def main(src, out):
    seen, rows = set(), []
    for line in src.open():
        row = convert(json.loads(line))
        key = row["prompt"][0]["content"]
        if key not in seen:
            seen.add(key)
            rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out)
    print(f"wrote {len(rows)} unique prompts to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    main(**vars(p.parse_args()))
