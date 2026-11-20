import sys, collections, datetime as dt
f = sys.argv[1]
P = lambda s: dt.datetime.fromisoformat(s) if s not in ("Unknown", "None", "") else None
arr = collections.defaultdict(list)
for l in open(f):
    jid, name, state, elig, start, end, el, tres = l.rstrip("\n").split("|")
    if "_" not in jid or "[" in jid: continue
    arr[name].append((P(start), P(end), el))
for name, t in arr.items():
    t = [x for x in t if x[0]]
    starts = sorted(x[0] for x in t); ends = sorted(x[1] for x in t if x[1])
    waits = []
    for i, s in enumerate(starts):
        if i >= 8 and i - 8 < len(ends):
            waits.append(max(0, (s - ends[i - 8]).total_seconds() / 60))
    durs = [ (x[1]-x[0]).total_seconds()/60 for x in t if x[1] and (x[1]-x[0]).total_seconds() > 120]
    w = sorted(waits)
    print(f"{name:28s} tasks {len(t):3d}  first start {starts[0]:%H:%M}  last end {max(ends):%m-%d %H:%M}" if ends else name,
          f" task min med {sorted(durs)[len(durs)//2]:.0f}" if durs else "",
          f" slot wait min: med {w[len(w)//2]:.1f}, max {w[-1]:.0f}, total {sum(w):.0f}" if w else "")
