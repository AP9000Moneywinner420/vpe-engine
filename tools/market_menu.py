"""VPE market menu (12/19): the boost menu and the price-gap check for a league VPE has no model for (NHL, college
basketball, any league the odds feed carries game lines for). Arithmetic on prices only: no prediction.

  python market_menu.py --feed /tmp/vpe_feed --league nhl --date YYYY-MM-DD [--out-dir .]

Reads feed/<league>/<date>/games_fd.csv, games_dk.csv, fair_games.csv, links.csv. Writes menu_<league>.json (rows for
menu_pdf.py, each leg with its bet-slip link) and gaps_<league>.json (rows for the 'Market gaps' tab). Fair chance of a
side = the average no-vig chance of the OTHER books in the feed when 2+ have that exact line, else this book's own
no-vig chance. Games that have already started are left out.
"""
import argparse, csv, itertools, json, os
from datetime import datetime, timezone

BOOKS = {"fanduel": "FanDuel", "draftkings": "DraftKings"}
USE = 0.05
LEG_MIN, LEG_MAX = -200, 150          # standing rule: no leg shorter than -200
GAP_MIN, GAP_OTHERS = 0.02, 3         # a gap = this book's price beats the rest of the market's fair chance by 2+ pts, 3+ other books


def dec(o):
    o = float(o)
    return 1 + (o / 100 if o > 0 else 100 / abs(o))


def am(d):
    return round((d - 1) * 100) if d >= 2 else round(-100 / (d - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feed", required=True); ap.add_argument("--league", required=True); ap.add_argument("--date", required=True)
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    base = os.path.join(a.feed, a.league, a.date)
    rd = lambda fn: list(csv.DictReader(open(os.path.join(base, fn)))) if os.path.exists(os.path.join(base, fn)) else []
    fair, links = rd("fair_games.csv"), rd("links.csv")
    now = datetime.now(timezone.utc)
    started = set()
    for fn in ("games_fd.csv", "games_dk.csv"):
        for g in rd(fn):
            try:
                if datetime.fromisoformat(g["start_utc"].replace("Z", "+00:00")) <= now:
                    started.add(f"{g['away']} @ {g['home']}")
            except Exception:
                pass
    url = {}
    for l in links:
        try:
            url[(l["matchup"], l["market"], round(float(l["line"] or 0), 1), l["side"], l["book"])] = l["url"]
        except Exception:
            pass
    sides = []          # every bettable side with its fair chance
    for r in fair:
        mu, mk, bk = r["matchup"], r["market"], r["book"]
        if mu in started or " @ " not in mu:
            continue
        aw, hm = mu.split(" @ ")
        clean = lambda t: t.strip().rstrip("-").strip()          # college names arrive as "Dayton Flyers -"
        try:
            line = float(r["line"] or 0); oa, oh = float(r["away_or_over_odds"]), float(r["home_or_under_odds"])
        except ValueError:
            continue
        n_o = int(float(r["n_others"] or 0))
        own = float(r["nv_home_or_under"]) if r["nv_home_or_under"] else None
        oth = float(r["others_fair_home_or_under"]) if r["others_fair_home_or_under"] else None
        p_home = oth if (oth is not None and n_o >= 2) else own
        if p_home is None:
            continue
        for is_home, odds, p in ((False, oa, 1 - p_home), (True, oh, p_home)):
            if mk == "total":
                side, lab, ln = ("Under" if is_home else "Over"), f"{clean(aw)} @ {clean(hm)} {'Under' if is_home else 'Over'} {line:g}", line
            elif mk == "spread":
                ln = line if is_home else -line
                side, lab = (hm if is_home else aw), f"{clean(hm if is_home else aw)} {ln:+g}"
            else:
                side, lab, ln = (hm if is_home else aw), f"{clean(hm if is_home else aw)} to win", 0.0
            u = url.get((mu, mk, round(float(ln if mk != "total" else line), 1), side, bk)) or url.get((mu, mk, round(line, 1), side, bk))
            sides.append({"matchup": mu, "market": mk, "side": side, "line": ln, "book": bk, "odds": int(odds), "dec": dec(odds), "fair": p,
                          "n_others": n_o, "from_market": bool(oth is not None and n_o >= 2), "label": lab, "url": u or ""})
    rows, gaps, pool_rows = [], [], []
    for bk, bname in BOOKS.items():
        pool = [s for s in sides if s["book"] == bk and LEG_MIN <= s["odds"] <= LEG_MAX]
        best = {}
        for s in pool:                                        # one leg per game: the cheapest side of each game
            v = s["fair"] * s["dec"]
            if s["matchup"] not in best or v > best[s["matchup"]][0]:
                best[s["matchup"]] = (v, s)
        ranked = [s for _, s in sorted(best.values(), key=lambda x: -x[0])]
        for n in (1, 2, 3, 4):
            if len(ranked) < n:
                continue
            combo = ranked[:n]
            d_ = 1.0; f_ = 1.0
            for s in combo:
                d_ *= s["dec"]; f_ *= s["fair"]
            need = lambda v: max(0.0, ((1 + v) / f_ - 1) / (d_ - 1) - 1)
            rows.append({"kind": "cross-game", "league": a.league.upper(), "book": bname, "legs": n, "odds": am(d_), "fair_hit": round(f_, 4),
                         "no_boost_value": round(f_ * d_ - 1, 4), "boost_even": round(100 * need(0.0), 1), "boost_use": round(100 * need(USE), 1),
                         "ticket": " | ".join(f"{s['label']} ({s['odds']:+d})" for s in combo),
                         "leg_list": [{"label": f"{s['label']} ({s['odds']:+d})", "url": s["url"], "book": bname, "who": s["matchup"] if s["market"] == "total" else s["side"],
                                       "matchup": s["matchup"], "market": s["market"], "side": s["side"] if s["market"] == "total" else "Over", "line": s["line"], "odds": s["odds"]} for s in combo]})
        # the night's candidate legs at this book (best side of each game, cheapest first): graded later so VPE can see
        # which kinds of legs won and what the best ticket would have been
        for s in ranked[:30]:
            pool_rows.append([a.date, a.league.upper(), bname, s["matchup"] if s["market"] == "total" else s["side"], s["market"],
                              s["side"] if s["market"] == "total" else "Over", s["line"], s["odds"], round(s["fair"], 4), "", s["matchup"]])
    for s in sides:
        edge = s["fair"] * s["dec"] - 1
        if s["from_market"] and s["n_others"] >= GAP_OTHERS and s["fair"] - 1 / s["dec"] >= GAP_MIN and LEG_MIN <= s["odds"] <= 400:
            gaps.append([a.date, a.league.upper(), s["matchup"], s["market"], s["side"], s["line"], BOOKS.get(s["book"], s["book"]), s["odds"],
                         round(s["fair"], 4), s["n_others"], round(edge, 4), "", s["url"]])
    gaps.sort(key=lambda r: -r[10])
    json.dump(rows, open(os.path.join(a.out_dir, f"menu_{a.league}.json"), "w"))
    json.dump(gaps, open(os.path.join(a.out_dir, f"gaps_{a.league}.json"), "w"))
    json.dump(pool_rows, open(os.path.join(a.out_dir, f"pool_{a.league}.json"), "w"))
    games = len({s["matchup"] for s in sides})
    print(f"=== {a.league.upper()} BOOST MENU {a.date}: {games} game(s) not yet started ===")
    for r in rows:
        print(f"  {r['book']:<10} {r['legs']} leg(s) {r['odds']:+5d} | hits about {r['fair_hit']:.0%} | no boost {r['no_boost_value']:+.1%} | "
              f"break-even with a {r['boost_even']:.0f}% boost | USE IT with {r['boost_use']:.0f}% or more\n      {r['ticket']}")
    print(f"=== {a.league.upper()} PRICE GAPS (paper only, unproven): {len(gaps)} side(s) where one book beats the rest of the market's fair price by 2+ pts ===")
    for g in gaps[:8]:
        print(f"  {g[2]} {g[3]} {g[4]} {g[5]:g} at {g[6]} {g[7]:+d} | rest of the market says {g[8]:.1%} ({g[9]} books) | edge {g[10]:+.1%}")
    print(f"MARKET MENU: {len(rows)} menu row(s), {len(gaps)} gap row(s) -> menu_{a.league}.json, gaps_{a.league}.json")


if __name__ == "__main__":
    main()
