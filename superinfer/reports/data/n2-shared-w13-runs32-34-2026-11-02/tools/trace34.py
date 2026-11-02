import json, sys
ev = json.load(open(sys.argv[1]))["traceEvents"]
k = sorted([e for e in ev if e.get("cat") == "kernel"], key=lambda e: e["ts"])
t0 = k[0]["ts"]
for e in k:
    n = e["name"]
    short = ("humming" if "humming" in n.lower() else n[:60])
    if "humming" in n.lower():
        import re
        m = re.search(r"Shape<[^>]*>", n.replace(" ", "")); short += " " + (m.group(0) if m else "")
        short += " grid=" + str(e["args"].get("grid")) + " blk=" + str(e["args"].get("block"))
    print(f"{e['ts']-t0:9.2f} {e['ts']+e['dur']-t0:9.2f} s{e['args'].get('stream')} {short}")
