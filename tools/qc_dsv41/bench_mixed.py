# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure SSE gaps while a cold 32K prefill interrupts four 8K decoders.

Run on an idle service with an empty prefix cache. Provide frozen.json with
124544 prefix IDs, 6527 suffix_without_marker IDs and 501+ distinct legal
marker_pool IDs, plus ids.json with at least 32767 prompt IDs. Both workloads
generate 1024 tokens. The first two of seven rounds are warmups. Times are
monotonic client timestamps, not engine step counters.
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import pathlib
import statistics as st
import threading
import time
import urllib.request as u


def main():
    """Check cache accounting, then run cold mixed waves and hot prefix waves.

    Each wave prints mean TTFT and request TPOT in ms. Mixed waves append
    inserted TTFT, mean overlapping SSE gap and maximum overlapping gap.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--inputs", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--url", default="http://127.0.0.1:18980")
    parser.add_argument("--model", default="dsv4")
    args = parser.parse_args()
    root = args.output
    root.mkdir(mode=0o700)
    f = json.loads((args.inputs / "frozen.json").read_text())
    markers = f["marker_pool"]
    ids = json.loads((args.inputs / "ids.json").read_text())
    url = args.url.rstrip("/")
    if (
        len(set(markers)) < 501
        or len(set(markers)) != len(markers)
        or len(ids) < 32767
        or len(f["prefix"]) != 124544
        or len(f["suffix_without_marker"]) != 6527
    ):
        raise ValueError("Invalid frozen workload dimensions or duplicate markers")

    def req(tag, p, n, cache, signal=None, barrier=None):
        data = dict(
            prompt=p,
            model=args.model,
            max_tokens=n,
            min_tokens=n,
            temperature=0,
            ignore_eos=True,
            seed=0,
            stream=True,
            return_token_ids=True,
            stream_options={"include_usage": True},
        )
        r = u.Request(url + "/v1/completions", json.dumps(data).encode(), {"Content-Type": "application/json"})
        if barrier:
            barrier.wait(30)
        start = time.monotonic()
        events = []
        usage = None
        with u.urlopen(r, timeout=300) as h:
            for line in h:
                t = time.monotonic()
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    break
                x = json.loads(line[6:])
                if x.get("usage"):
                    usage = x["usage"]
                for c in x["choices"]:
                    if c.get("token_ids"):
                        events.append((t, c["token_ids"]))
                        if signal and len(events) == 5:
                            signal.set()
            else:
                raise RuntimeError("no DONE")
        end = time.monotonic()
        tokens = [token for _, chunk in events for token in chunk]
        result = dict(
            start=start,
            end=end,
            events=events,
            usage=usage,
            sha=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        )
        (root / tag).write_text(json.dumps(result))
        if not usage or len(tokens) != n or usage["completion_tokens"] != n or usage["prompt_tokens"] != len(p):
            raise ValueError(f"Unexpected token counts for {tag}: {usage}")
        if usage["prompt_tokens_details"]["cached_tokens"] != cache:
            raise ValueError(f"Unexpected cache hit for {tag}: {usage}")
        return result

    def stats(results):
        return [
            round(1000 * st.mean(m), 3)
            for m in (
                [x["events"][0][0] - x["start"] for x in results],
                [(x["events"][-1][0] - x["events"][0][0]) / 1023 for x in results],
            )
        ]

    prefix = [markers[500]] + f["prefix"][1:]
    req("seed", prefix, 1, 0)
    a = req("check1", prefix + [markers[0]], 32, len(prefix))
    b = req("check2", prefix + [markers[0]], 32, len(prefix))
    print("repeat", a["sha"] == b["sha"], b["sha"])
    print("first hash", a["sha"], flush=True)

    def wave(i, c, hot):
        tag = str(i)
        signals = [threading.Event() for _ in range(c)]
        barrier = threading.Barrier(c)
        with cf.ThreadPoolExecutor(c) as pool:
            fs = []
            for j in range(c):
                m = [markers[10 + i * 16 + j]]
                p = prefix + m + f["suffix_without_marker"] if hot else m + ids[:8191]
                fs.append(
                    pool.submit(
                        req,
                        tag + ("h" if hot else "d") + str(j),
                        p,
                        1024,
                        len(prefix) if hot else 0,
                        signals[j],
                        barrier,
                    )
                )
            if not hot:
                for s in signals:
                    if not s.wait(90):
                        for q in fs:
                            q.result()
                        raise RuntimeError("not streaming")
                time.sleep(0.25)
                insert = req(tag + "p", [markers[22 + i * 16]] + ids[:32767], 1, 0)
            out = [x.result() for x in fs]
            if hot:
                return stats(out)
            lo, hi = insert["start"], insert["events"][0][0]
            gaps = []
            for x in out:
                ts = [t for t, _ in x["events"]]
                if not ts[0] < lo < hi < ts[-1]:
                    raise ValueError("Inserted prefill outside active decode window")
                gaps.extend([b - a for a, b in zip(ts, ts[1:]) if a < hi and b > lo])
            return stats(out) + [round(v * 1000, 3) for v in (hi - lo, st.mean(gaps), max(gaps))]

    for hot, concurrency in [(False, 4), (True, 8)]:
        for i in range(7):
            print("hot" if hot else "mixed", i, wave(i, concurrency, hot), flush=True)


if __name__ == "__main__":
    main()
