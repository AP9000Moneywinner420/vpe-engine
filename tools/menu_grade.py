"""VPE menu grader (12/19, v2): closes the loop on the boost menu. Grades every menu ticket and every candidate leg, then
works out, with hindsight, the best ticket that night's candidates could have made for each book and number of legs.

  python menu_grade.py --log menu_log.json --pool menu_pool.json [--results menu_results.json] --engine-dir DIR --out menu_grade.json

--log / --pool / --results: the 'Menu log' (A:L), 'Menu pool' (A:M) and 'Menu results' (A:N) tabs as JSON (the get_values
result with its "values" list, or a list of rows; header row first). --engine-dir holds the pinned vpe_nba.py and
vpe_nfl.py (used only to load box scores). Results come from free public files (sportsdataverse / nflverse); a game
that is not final yet is left blank and picked up on a later run. Writes
  {"log": [{"row": n, "values": [result, legs_hit]}], "pool": [{"row": n, "values": [result]}], "results": [new rows]}
and prints the running record. Report-only.

v2: the menu Adrian sees (kind cross-game: legs judged by each book's own fair price) is graded next to the paper
market-fair tickets (legs judged by the other books' fair price), and the two fair prices are scored against what
happened. A prop is only called VOID once that player's team has a posted box score (a game that is simply not posted
yet stays blank), and a ticket with a void or pushed leg is VOID, since the book would have repriced it.
"""
import argparse, json, math, os, re, sys, urllib.request
from collections import defaultdict

SDV = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
CACHE = "/tmp/vpe_menu_cache"


def rows(path):
    if not path or not os.path.exists(path):
        return []
    j = json.load(open(path))
    v = j.get("values", []) if isinstance(j, dict) else j
    return [list(r) for r in v]


def f(x, d=None):
    try:
        return float(str(x).replace("+", ""))
    except (TypeError, ValueError):
        return d


def dec(o):
    o = f(o, 0) or 0
    return 1 + (o / 100 if o > 0 else 100 / abs(o)) if o else 0.0


def am(d):
    return round((d - 1) * 100) if d >= 2 else round(-100 / (d - 1))


def norm(s):
    s = str(s).lower().replace(".", "").replace("'", "").replace("’", "").replace("-", " ")
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def fetch(url, name):
    import pandas as pd
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, name)
    if not os.path.exists(p):
        req = urllib.request.Request(url, headers={"User-Agent": "vpe-menu-grade/1.0"})
        with urllib.request.urlopen(req, timeout=90) as r, open(p, "wb") as o:
            o.write(r.read())
    return pd.read_parquet(p)


class Scores:
    """Final scores by league and date: {(date, team key): (own score, other score, other key)}."""
    def __init__(self):
        self.c, self.err = {}, {}

    def get(self, sport, date):
        import pandas as pd
        k = (sport, date[:4], date[5:7] >= "07")
        if k in self.c:
            return self.c[k]
        season = int(date[:4]) + (1 if date[5:7] >= "07" else 0)
        out = {}
        try:
            if sport == "NHL":
                d = fetch(f"{SDV}/nhl_schedules/nhl_schedule_{season}.parquet", f"nhl_{season}.parquet")
                d = d[d["home_score"].notna() & d["away_score"].notna() & d["game_state"].astype(str).str.upper().isin(["OFF", "FINAL", "OVER", "7", "6"])]
                for _, r in d.iterrows():
                    gd = str(r["game_date"])[:10]; h, a_ = str(r["home_team_abbr"]).upper(), str(r["away_team_abbr"]).upper()
                    out[(gd, h)] = (float(r["home_score"]), float(r["away_score"]), a_); out[(gd, a_)] = (float(r["away_score"]), float(r["home_score"]), h)
            else:
                tag = {"NBA": ("espn_nba_schedules", "nba_schedule"), "NCAAB": ("espn_mens_college_basketball_schedules", "mbb_schedule")}[sport]
                d = fetch(f"{SDV}/{tag[0]}/{tag[1]}_{season}.parquet", f"{tag[1]}_{season}.parquet")
                d = d[d["status_type_completed"] == True]
                for _, r in d.iterrows():
                    gd = str(r["game_date"])[:10]
                    if sport == "NBA":
                        h, a_ = str(r["home_abbreviation"]).upper(), str(r["away_abbreviation"]).upper()
                    else:
                        h, a_ = norm(r["home_display_name"]), norm(r["away_display_name"])
                    out[(gd, h)] = (float(r["home_score"]), float(r["away_score"]), a_); out[(gd, a_)] = (float(r["away_score"]), float(r["home_score"]), h)
        except Exception as e:
            self.err[sport] = f"{type(e).__name__}: {str(e)[:120]}"
        self.c[k] = out
        return out


class Props:
    def __init__(self, engine_dir):
        self.dir, self.box, self.nfl, self.nfl_all, self.err, self.mods = engine_dir, {}, {}, {}, {}, {}

    def mod(self, name):
        if name not in self.mods:
            try:
                sys.path.insert(0, self.dir)
                self.mods[name] = __import__(name)
            except Exception as e:
                self.mods[name] = None; self.err[name] = f"{type(e).__name__}: {str(e)[:120]}"
        return self.mods[name]

    def nba(self, date, who, mk):
        import pandas as pd
        V = self.mod("vpe_nba")
        if V is None or mk not in V.MARKETS:
            return None
        if "all" not in self.box:
            try:
                self.box["all"] = V.load_box(V.season_for(pd.Timestamp(date)), max_age_hours=1)
            except Exception as e:
                self.box["all"] = None; self.err["nba box"] = f"{type(e).__name__}: {str(e)[:120]}"
        ball = self.box["all"]
        if ball is None or ball.empty:
            return None
        b = ball[ball["date"] == pd.Timestamp(date)]
        if b.empty:
            return None
        key = V.norm_name(who)
        r = b[b["_key"] == key]
        if not r.empty:
            return float(r[V.MARKETS[mk]].sum(axis=1).iloc[0]) if bool(r["played"].iloc[0]) else "VOID"
        # not in that night's box: void only if his team's game is posted (else the game is simply not in yet)
        past = ball[(ball["_key"] == key) & (ball["date"] <= pd.Timestamp(date))]
        if past.empty:
            return None
        team = past.sort_values("date")["team"].iloc[-1]
        return "VOID" if (b["team"] == team).any() else None

    def nfl_val(self, date, who, mk):
        V = self.mod("vpe_nfl")
        if V is None or mk not in V.MARKETS:
            return None
        if date not in self.nfl:
            try:
                g = V.load_games()
                g = g[g["gameday"].astype(str).str[:10] == date]
                if g.empty:
                    self.nfl[date] = None
                else:
                    season, week = int(g["season"].iloc[0]), int(g["week"].iloc[0])
                    s = V.load_stats(season, max_age_hours=1)
                    teams = set(g["home_team"]) | set(g["away_team"])
                    self.nfl[date] = s[(s["week"] == week) & s["team"].isin(teams)]
                    self.nfl_all[date] = s[s["week"] <= week]
            except Exception as e:
                self.nfl[date] = None; self.err["nfl stats"] = f"{type(e).__name__}: {str(e)[:120]}"
        s = self.nfl[date]
        if s is None or s.empty:
            return None
        key = V.norm_name(who)
        r = s[s["player_display_name"].map(V.norm_name) == key]
        if not r.empty:
            return float(r[V.MARKETS[mk]["cols"]].fillna(0).sum(axis=1).iloc[0])
        allw = self.nfl_all.get(date)
        if allw is None:
            return None
        past = allw[allw["player_display_name"].map(V.norm_name) == key]
        if past.empty:
            return None
        team = past.sort_values("week")["team"].iloc[-1]
        return "VOID" if (s["team"] == team).any() else None


def grade_leg(sport, date, who, mk, side, line, game, S, P):
    """WIN / LOSS / PUSH / VOID, or None when the result is not available yet."""
    line = f(line, 0.0) or 0.0
    if mk in ("ml", "spread", "total"):
        sc = S.get(sport, date)
        if not sc:
            return None
        clean = lambda t: t.strip().rstrip("-").strip()
        nhl_ = {"LA": "LAK", "TB": "TBL", "NJ": "NJD", "SJ": "SJS", "VEG": "VGK", "LV": "VGK", "WAS": "WSH", "MON": "MTL", "CLB": "CBJ",
                "NAS": "NSH", "WIN": "WPG", "CAL": "CGY", "UTAH": "UTA"}
        key = ((lambda t: nhl_.get(clean(t).upper(), clean(t).upper())) if sport == "NHL" else (lambda t: clean(t).upper())) if sport in ("NBA", "NHL") \
            else (lambda t: norm(clean(t)))
        if mk == "total":
            g = str(game or who).replace("@", " @ ")
            t = [x for x in re.split(r"\s+@\s+", g) if x.strip()]
            r = sc.get((date, key(t[-1]))) if t else None
            if r is None:
                return None
            tot = r[0] + r[1]
            return "PUSH" if tot == line else ("WIN" if (tot > line) == (side == "Over") else "LOSS")
        r = sc.get((date, key(who)))
        if r is None:
            return None
        m = r[0] - r[1] + (line if mk == "spread" else 0.0)
        return "PUSH" if m == 0 else ("WIN" if m > 0 else "LOSS")
    v = P.nba(date, who, mk) if sport == "NBA" else (P.nfl_val(date, who, mk) if sport == "NFL" else None)
    if v is None or v == "VOID":
        return v
    return "PUSH" if v == line else ("WIN" if (v > line) == (side == "Over") else "LOSS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True); ap.add_argument("--pool", required=True); ap.add_argument("--results")
    ap.add_argument("--engine-dir", default="."); ap.add_argument("--out", default="menu_grade.json")
    a = ap.parse_args()
    L, Pl, R = rows(a.log), rows(a.pool), rows(a.results)
    S, P = Scores(), Props(a.engine_dir)
    out = {"log": [], "pool": [], "results": []}
    # 1. candidate legs
    for n, r in enumerate(Pl, 1):
        r += [""] * (13 - len(r))
        if n == 1 or not re.match(r"\d{4}-\d\d-\d\d", str(r[0])) or str(r[9]).strip():
            continue
        g = grade_leg(str(r[1]), str(r[0])[:10], r[3], r[4], r[5], r[6], r[10], S, P)
        if g:
            r[9] = g; out["pool"].append({"row": n, "values": [g]})
    # 2. menu tickets
    for n, r in enumerate(L, 1):
        r += [""] * (12 - len(r))
        if n == 1 or not re.match(r"\d{4}-\d\d-\d\d", str(r[0])) or str(r[10]).strip():
            continue
        try:
            legs = json.loads(r[9])
        except Exception:
            continue
        gs = [grade_leg(str(r[1]), str(r[0])[:10], l["who"], l["market"], l["side"], l["line"], l.get("game") or (r[3] if r[2] == "same-game" else ""), S, P) for l in legs]
        if not legs or any(g is None for g in gs):
            continue
        live = [g for g in gs if g not in ("VOID", "PUSH")]
        res = "VOID" if len(live) < len(gs) else ("WIN" if all(g == "WIN" for g in live) else "LOSS")
        hit = f"{sum(g == 'WIN' for g in gs)}/{len(gs)}" + (" (a leg was void or pushed: the book reprices the ticket, so it is not counted)" if len(live) < len(gs) else "")
        r[10], r[11] = res, hit
        out["log"].append({"row": n, "values": [res, hit]})
    # 3. hindsight: the best winning ticket the night's candidates could have made, per book and number of legs
    have = {(str(x[0]), str(x[1]), str(x[2]), str(x[3])) for x in R[1:] if len(x) > 3}
    pool_by = defaultdict(list)
    for r in Pl[1:]:
        if str(r[9]).strip():
            pool_by[(str(r[0])[:10], str(r[1]), str(r[2]).lower())].append(r)
    shadow = {(str(r[0])[:10], str(r[1]), str(r[3]), str(r[4])): r for r in L[1:] if r[2] == "market-fair"}
    for r in L[1:]:
        if r[2] != "cross-game" or not str(r[10]).strip():
            continue
        k = (str(r[0])[:10], str(r[1]), str(r[3]), str(r[4]))
        if k in have:
            continue
        have.add(k)
        cand = pool_by.get((k[0], k[1], str(r[3]).lower()), [])
        wins, seen = [], set()
        for c in sorted([c for c in cand if c[9] == "WIN"], key=lambda c: -dec(c[7])):
            gk = str(c[10]) or str(c[3])
            if gk not in seen:
                seen.add(gk); wins.append(c)
        n_ = int(f(r[4], 1))
        best = wins[:n_] if len(wins) >= n_ else []
        bd = 1.0
        for c in best:
            bd *= dec(c[7])
        fair = [f(c[8], 0) for c in cand if c[9] in ("WIN", "LOSS")]
        out["results"].append([k[0], k[1], k[2], n_, r[8], r[10], f(r[5]), " | ".join(f"{c[3]} {c[5]} {f(c[6], 0):g} {c[4]} ({int(f(c[7], 0)):+d})" for c in best) or ("no graded candidates saved for this book" if not cand else "none of the candidates could make a winning ticket this size"),
                               am(bd) if best else "", len(fair), sum(c[9] == "WIN" for c in cand), round(sum(fair) / len(fair), 4) if fair else "",
                               (shadow.get(k) or [""] * 12)[8], (shadow.get(k) or [""] * 12)[10]])
    json.dump(out, open(a.out, "w"))
    # 4. the running record (everything graded so far, old and new)
    print(f"MENU GRADE: {len(out['log'])} menu ticket(s) and {len(out['pool'])} candidate leg(s) graded this run; {len(out['results'])} new hindsight row(s) -> {a.out}")
    T = defaultdict(lambda: [0, 0, 0.0, 0.0, 0.0, 0.0])
    for r in L[1:]:
        if r[2] in ("cross-game", "market-fair") and r[10] in ("WIN", "LOSS"):
            t = T[(r[1], r[2], int(f(r[4], 1)))]; d_ = dec(r[5]); t[0] += 1; t[1] += r[10] == "WIN"; t[5] += f(r[6], 0) or 0
            for i, b in enumerate((0.0, 0.3, 0.5)):
                t[2 + i] += (d_ - 1) * (1 + b) if r[10] == "WIN" else -1.0
    if T:
        print("  MENU TICKETS (one leg per game), at 1 unit each: sport, how the legs were priced, legs | record | wins its fair price expected | return with no boost / 30% / 50%")
        for (sp, kind, n_), (c, w, u0, u3, u5, e) in sorted(T.items()):
            how = "other books' fair (paper)" if kind == "market-fair" else ("other books' fair (the menu)" if sp in ("NHL", "NCAAB") else "book's own fair (the menu)")
            print(f"    {sp:<6} {how:<27} {n_} | {w}-{c - w} | {e:.1f} wins expected | {100 * u0 / c:+.0f}% / {100 * u3 / c:+.0f}% / {100 * u5 / c:+.0f}%" + ("" if c >= 30 else "  (under 30 tickets: too early)"))
    SG = defaultdict(lambda: [0, 0, 0.0])
    for r in L[1:]:
        if r[2] == "same-game" and r[10] in ("WIN", "LOSS"):
            t = SG[(r[1], int(f(r[4], 2)))]; t[0] += 1; t[1] += r[10] == "WIN"; t[2] += f(r[6], 0) or 0
    for (sp, n_), (c, w, e) in sorted(SG.items()):
        print(f"  SAME-GAME BUILDS {sp} {n_} legs: hit together {w} of {c}; the measured links expected {e:.1f}" + ("" if c >= 30 else "  (too early)"))
    B = defaultdict(lambda: [0, 0, 0.0, 0.0])
    for r in Pl[1:]:
        if len(r) > 9 and r[9] in ("WIN", "LOSS"):
            o = f(r[7], 0) or 0
            band = "favourite (-150 or shorter)" if o <= -150 else ("near even (-149 to +100)" if o <= 100 else "underdog (+101 or longer)")
            kind = "game line" if r[4] in ("ml", "spread", "total") else ("prop " + str(r[5]))
            keys = [(r[1], "price: " + band, 8), (r[1], "type: " + kind, 8)]
            pb = str(r[12]).strip() if len(r) > 12 else ""
            if pb in ("book", "both"):
                keys.append((r[1], "picked by: the book's own fair", 8))
            if pb in ("market", "both") and f(r[11]) is not None:
                keys.append((r[1], "picked by: other books' fair", 11))
            for sp_, sl_, col in keys:
                t = B[(sp_, sl_)]; t[0] += 1; t[1] += r[9] == "WIN"; t[2] += f(r[col], 0) or 0; t[3] += (dec(o) - 1) if r[9] == "WIN" else -1.0
    if B:
        print("  WHICH CANDIDATE LEGS WON: sport | slice | legs | hit vs fair price | return per $1 with no boost")
        for (sp, sl), (c, w, e, u) in sorted(B.items()):
            se = 100 * math.sqrt(max(w / c * (1 - w / c), 1e-9) / c)
            print(f"    {sp:<6} {sl:<34} {c:>4} | {100 * w / c:.1f}% vs {100 * e / c:.1f}% (+/- {se:.1f}) | {100 * u / c:+.1f}%" + ("" if c >= 200 else "  (too early)"))
    FC = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0, 0])
    for r in Pl[1:]:
        if len(r) > 11 and r[9] in ("WIN", "LOSS") and f(r[8]) is not None and f(r[11]) is not None:
            y = 1.0 if r[9] == "WIN" else 0.0; t = FC[r[1]]
            t[0] += 1; t[1] += (f(r[8]) - y) ** 2; t[2] += (f(r[11]) - y) ** 2; t[3] += f(r[8]); t[4] += f(r[11]); t[5] += int(y)
    for sp, (c, b1, b2, e1, e2, w) in sorted(FC.items()):
        print(f"  WHICH FAIR PRICE IS CLOSER {sp}: {c} legs priced both ways | won {w} | book's own fair expected {e1:.1f} (error score {b1 / c:.4f}) | "
              f"other books' fair expected {e2:.1f} (error score {b2 / c:.4f}); lower error = closer" + ("" if c >= 300 else "  (too early)"))
    HB = defaultdict(lambda: [0, 0, 0.0, 0.0])
    for r in R[1:] + out["results"]:
        if len(r) > 8 and r[5] in ("WIN", "LOSS"):
            t = HB[(r[1], int(f(r[3], 1)))]; t[0] += 1; t[1] += bool(str(r[8]).strip())
    for (sp, n_), (c, poss, _, _) in sorted(HB.items()):
        print(f"  HINDSIGHT {sp} {n_} leg(s): on {poss} of {c} nights the candidates could have made a winning ticket this size")
    for k, v in {**S.err, **P.err}.items():
        print(f"  ! {k}: {v}")


if __name__ == "__main__":
    main()
