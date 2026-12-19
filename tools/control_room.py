"""VPE control room (12/19): one scoreboard for every idea VPE is paper-trading, so nothing needs a person to read reports.

  python control_room.py --dir DIR --today YYYY-MM-DD --out control.json

DIR holds the Pick Log tabs saved as JSON (the get_values result with its "values" list, or a plain list of rows, header
row first): move_patterns.json (A:F), shadow_builds.json (A:L), book_gaps.json (A:M), research.json (A:J),
close_log.json (A:G), bus.json (A:H). A missing file is skipped and named. Report-only: it changes nothing.

Output control.json = {"scoreboard": [rows for the 'Scoreboard' tab], "bus": [new rows for the 'Bus' tab],
"digest": text, "notify": true/false}.
"""
import argparse, json, math, os
from collections import defaultdict

BARS = {"pattern_nights": 20, "pattern_se": 2.0, "builds": 30, "gaps": 50}


def rows(d, name):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None
    j = json.load(open(p))
    v = j.get("values", []) if isinstance(j, dict) else j
    return [list(r) for r in v[1:]] if v else []


def f(x, d=0.0):
    try:
        return float(str(x).replace("+", ""))
    except (TypeError, ValueError):
        return d


def dec(o):
    o = f(o)
    return 1 + (o / 100 if o > 0 else 100 / abs(o)) if o else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--today", required=True); ap.add_argument("--out", default="control.json")
    a = ap.parse_args()
    sb, bus, miss, lines = [], [], [], []
    old = rows(a.dir, "bus.json") or []
    seen = {(str(r[1]), str(r[3])) for r in old if len(r) > 3}          # (from, topic) already on the bus

    def post(kind, topic, detail, needs):
        if ("control room", topic) not in seen:
            bus.append([a.today, "control room", kind, topic, detail, needs, "open", ""])

    # 1. line-move patterns: return per $1 vs the blind baseline, at 2 hours before tip
    mp = rows(a.dir, "move_patterns.json")
    if mp is None:
        miss.append("move_patterns")
    else:
        t = defaultdict(lambda: [set(), 0.0, 0.0, 0.0, 0.0])
        for r in mp:
            if len(r) < 6 or not str(r[1]).endswith("@2h"):
                continue
            x = t[str(r[1])[:-3]]
            x[0].add(str(r[0])); x[1] += f(r[2]); x[2] += f(r[3]); x[3] += f(r[4]); x[4] += f(r[5])
        base = {"over": t.get("base_over"), "under": t.get("base_under")}
        bret = min((b[3] / b[1]) for b in base.values() if b and b[1]) if any(base.values()) else -0.05
        bbest = max((b[3] / b[1]) for b in base.values() if b and b[1]) if any(base.values()) else -0.05
        for k, (nights, n, w, pr, ss) in sorted(t.items()):
            if k.startswith(("base_", "after_move")) or n <= 0:
                continue
            ret = pr / n
            se = math.sqrt(max(ss - pr * pr / n, 0)) / n
            ok = len(nights) >= BARS["pattern_nights"] and se > 0 and (ret - bbest) / se >= BARS["pattern_se"]
            state = "PROMOTE" if ok and ret > 0 else ("cheaper leg" if ok else ("paper" if len(nights) < BARS["pattern_nights"] else "no edge"))
            sb.append([a.today, "line move: " + k, len(nights), int(n), round(100 * ret, 1), round(100 * se, 1), round(100 * bbest, 1),
                       f"{BARS['pattern_nights']} nights and 2 SE over the better blind side", state])
            if state in ("PROMOTE", "cheaper leg"):
                post("finding", "line move: " + k, f"{100 * ret:+.1f}% per $1 (SE {100 * se:.1f}) over {len(nights)} nights vs {100 * bbest:+.1f}% blind: {state}", "engineer")
    # 2. shadow builds by kind (1 unit each at the boosted price)
    bd = rows(a.dir, "shadow_builds.json")
    if bd is None:
        miss.append("shadow_builds")
    else:
        g = defaultdict(lambda: [0, 0, 0.0, 0.0])
        last = ""
        for r in bd:
            r = r + [""] * (12 - len(r))
            last = max(last, str(r[0]))
            if str(r[10]).upper() not in ("WIN", "LOSS"):
                continue
            x = g[str(r[1])]
            d_ = dec(r[4]); pay = (d_ - 1) * (1 + f(r[5]) / 100)
            x[0] += 1; x[1] += r[10].upper() == "WIN"; x[2] += pay if r[10].upper() == "WIN" else -1.0; x[3] += f(r[7])
        for k, (n, w, u, e) in sorted(g.items()):
            state = "paper" if n < BARS["builds"] else ("earning" if u > 0 else "not earning")
            sb.append([a.today, "builds: " + k, "", n, round(100 * u / n, 1), "", "", f"{BARS['builds']} graded builds", f"{state} ({w}-{n - w}, fair price expected {e:.1f} wins)"])
        lines.append(f"last auto-run night on record: {last or 'none'}")
    # 3. book gaps
    bg = rows(a.dir, "book_gaps.json")
    if bg is None:
        miss.append("book_gaps")
    else:
        g = defaultdict(lambda: [0, 0, 0.0]); done = set()
        for r in bg:
            r = r + [""] * (13 - len(r))
            k_ = (str(r[0]), str(r[1]), str(r[5]))
            if str(r[12]).upper() not in ("WIN", "LOSS") or k_ in done:
                continue
            done.add(k_)
            v = str(r[11]); grp = "TAKE" if v.startswith("TAKE") else ("WATCH" if v.startswith("WATCH") else "other")
            x = g[grp]; x[0] += 1; x[1] += r[12].upper() == "WIN"; x[2] += (dec(r[6]) - 1) if r[12].upper() == "WIN" else -1.0
        for k, (n, w, u) in sorted(g.items()):
            se = 100 * math.sqrt(max(n, 1)) / max(n, 1) * 1.1
            state = "paper" if n < BARS["gaps"] else ("PROMOTE" if u / n * 100 >= 2 * se else "no edge")
            sb.append([a.today, "book gap: " + k, "", n, round(100 * u / n, 1), round(se, 1), "", f"{BARS['gaps']} graded and 2 SE above zero", state])
            if state == "PROMOTE":
                post("finding", "book gap: " + k, f"{100 * u / n:+.1f}% per $1 on {n} graded gaps", "engineer")
    # 4. research desk rows nobody has picked up
    rs = rows(a.dir, "research.json")
    if rs is None:
        miss.append("research")
    else:
        for i, r in enumerate(rs, 2):
            r = r + [""] * (10 - len(r))
            if str(r[9]).strip().lower() == "new" and str(r[8]).upper().startswith("PROMISING"):
                topic = f"research row {i}"
                if ("control room", topic) not in seen:
                    bus.append([a.today, "control room", "request", topic, str(r[1])[:300] + " | " + str(r[8])[:200], "engineer", "open", ""])
    # 5. health
    cl = rows(a.dir, "close_log.json")
    if cl is None:
        miss.append("close_log")
    else:
        bad = [r for r in cl[-6:] if len(r) > 6 and f(r[5]) == 0 and "source:" in str(r[6])]
        for r in bad:
            post("alert", f"closing prices {r[2]} {r[1]}", str(r[6])[:200], "engineer")
    open_e = [r for r in old + bus if len(r) > 6 and str(r[6]) == "open" and str(r[5]) == "engineer"]
    open_a = [r for r in old + bus if len(r) > 6 and str(r[6]) == "open" and str(r[5]) == "adrian"]
    promo = [r for r in sb if str(r[8]).startswith("PROMOTE")]
    dg = [f"VPE control room {a.today}: {len(sb)} ideas on the scoreboard, {len(promo)} cleared its bar, "
          f"{len(open_e)} open for the engineer, {len(open_a)} waiting on Adrian."]
    dg += [f"  cleared: {r[1]} {r[4]:+}% per $1 on {r[3]}" for r in promo]
    dg += [f"  for Adrian: {r[3]}: {r[4]}" for r in open_a]
    dg += ["  " + x for x in lines]
    if miss:
        dg.append("  tabs not read: " + ", ".join(miss))
    json.dump({"scoreboard": sb, "bus": bus, "digest": "\n".join(dg), "notify": bool(promo or open_a or bus and any(b[2] == "alert" for b in bus))}, open(a.out, "w"))
    print("\n".join(dg))
    print(f"CONTROL ROOM: {len(sb)} scoreboard row(s), {len(bus)} new bus row(s) -> {a.out}")


if __name__ == "__main__":
    main()
