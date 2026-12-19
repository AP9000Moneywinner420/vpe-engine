"""VPE menu log (12/19, v2): turn a night's boost menu into rows for the 'Menu log' and 'Menu pool' tabs so every menu
ticket and every candidate leg gets graded later (menu_grade.py).

  python menu_log.py --date YYYY-MM-DD --menu NBA=menu.json [--all NBA=bets_all.csv]
                     [--fair NBA=fair.csv --book-props NBA:FanDuel=props_fd.csv --book-props NBA:DraftKings=props_dk.csv]
                     [--pool NHL=pool_nhl.json] [--out-log menu_log_rows.json] [--out-pool menu_pool_rows.json]

Menu log row (12 cells): date, sport, kind, book_or_game, legs, odds, fair_hit, needs, ticket, legs_json, result, legs_hit
  kind = cross-game (the menu Adrian sees: cheapest ticket by each book's OWN fair price), same-game (NFL), or
         market-fair (paper only, v2: the cheapest ticket when each leg is judged against the OTHER books' fair price;
         graded next to the real menu so VPE learns which way of pricing a leg is closer to the truth).
  odds = the ticket's price; for a same-game row the FAIR price, since the app sets the real one.
  needs = the boost % that makes the ticket worth using, or the 30%-boost take-if price for a same-game row.
Menu pool row (13 cells): date, sport, book, who, market, side, line, odds, fair, result, game, fair_market, picked_by
  fair = the book's own two-sided price with its cut removed; fair_market = the average of 2+ other books (blank when
  the feed has fewer); picked_by = book (among the 30 cheapest by the book's own fair), market (among the 30 cheapest
  by the other books' fair) or both. Legs priced -200 to +150 only. Other leagues' pools come from market_menu.py.
"""
import argparse, csv, json, os, re

LEG = re.compile(r"^(?P<who>.+?) (?P<side>Over|Under) (?P<line>-?\d+(?:\.\d+)?) (?P<mk>\S+) \((?P<odds>[+-]\d+)\)$")
USE = 0.05          # the engines' PROFIT["use"]: a boost is worth using when the ticket is 5% or more above fair
BOOKS = {"fanduel": "FanDuel", "draftkings": "DraftKings"}


def dec(o):
    o = float(o)
    return 1 + (o / 100 if o > 0 else 100 / abs(o))


def am(d):
    return round((d - 1) * 100) if d >= 2 else round(-100 / (d - 1))


def norm(s):
    s = str(s).lower().replace(".", "").replace("'", "").replace("’", "").replace("-", " ")
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def fnum(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def specs(items, sep="="):
    out = []
    for s in items:
        k, v = s.split(sep, 1)
        out.append((k, v))
    return out


def market_candidates(sport, fair_path, book_files, ok_markets):
    """Every two-sided main line at each book, with the book's own fair chance and the other books' fair chance."""
    fair = {}
    if fair_path and os.path.exists(fair_path):
        for r in csv.DictReader(open(fair_path)):
            fair[(norm(r["player"]), r["market"], fnum(r["line"]))] = r
    cands, where = [], {}
    for book, path in book_files:
        if not os.path.exists(path):
            continue
        bk = book.lower()
        for r in csv.DictReader(open(path)):
            if r.get("kind", "main") not in ("main", ""):
                continue
            oo, uo, line = fnum(r.get("over_odds")), fnum(r.get("under_odds")), fnum(r.get("line"))
            mk = r.get("market", "")
            where[norm(r["player"])] = r.get("matchup", "")
            if oo is None or uo is None or line is None or (ok_markets and mk not in ok_markets) or mk == "pass_int":
                continue
            po, pu = 1 / dec(oo), 1 / dec(uo)
            own_over = po / (po + pu)
            f = fair.get((norm(r["player"]), mk, line)) or {}
            col = {"draftkings": ("fair_ex_dk", "n_ex_dk"), "fanduel": ("fair_ex_fd", "n_ex_fd")}.get(bk)
            mkt_over = fnum(f.get(col[0])) if col else None
            if mkt_over is not None and (fnum(f.get(col[1])) or 0) < 2:
                mkt_over = None
            for side, o, own, mkt in (("Over", oo, own_over, mkt_over), ("Under", uo, 1 - own_over, None if mkt_over is None else 1 - mkt_over)):
                if -200 <= o <= 150:
                    cands.append({"book": BOOKS.get(bk, book), "who": r["player"], "market": mk, "side": side, "line": line, "odds": int(o),
                                  "own": own, "mkt": mkt, "game": r.get("matchup", "")})
    return cands, where


def shadow_tickets(date, sport, cands):
    """Paper only: per book, the cheapest 1-4 leg ticket when legs are judged against the other books' fair price.
    One leg per game and per player, at most one Under once there are 2+ legs (the Unders cap)."""
    rows = []
    for book in BOOKS.values():
        c = sorted([x for x in cands if x["book"] == book and x["mkt"] is not None], key=lambda x: -x["mkt"] * dec(x["odds"]))
        for n in (1, 2, 3, 4):
            pick, games, unders = [], set(), 0
            for x in c:
                if x["game"] in games or (n >= 2 and x["side"] == "Under" and unders >= 1):
                    continue
                pick.append(x); games.add(x["game"]); unders += x["side"] == "Under"
                if len(pick) == n:
                    break
            if len(pick) < n:
                continue
            d, fair = 1.0, 1.0
            for x in pick:
                d *= dec(x["odds"]); fair *= x["mkt"]
            need = ((1 + USE) / fair - 1) / (d - 1) - 1
            legs = [{"who": x["who"], "market": x["market"], "side": x["side"], "line": x["line"], "odds": x["odds"], "game": x["game"]} for x in pick]
            rows.append([date, sport, "market-fair", book, n, am(d), round(fair, 4), round(max(0.0, 100 * need), 1),
                         " | ".join(f"{x['who']} {x['side']} {x['line']:g} {x['market']} ({x['odds']:+d})" for x in pick), json.dumps(legs), "", ""])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True); ap.add_argument("--menu", action="append", default=[])
    ap.add_argument("--all", action="append", default=[]); ap.add_argument("--pool", action="append", default=[])
    ap.add_argument("--fair", action="append", default=[]); ap.add_argument("--book-props", action="append", default=[])
    ap.add_argument("--out-log", default="menu_log_rows.json"); ap.add_argument("--out-pool", default="menu_pool_rows.json")
    a = ap.parse_args()
    log, pool, notes = [], [], []
    for sport, path in specs(a.menu):
        if not os.path.exists(path):
            continue
        for r in json.load(open(path)):
            legs = []
            if r.get("leg_list") and "market" in r["leg_list"][0]:
                legs = [{"who": g["who"], "market": g["market"], "side": g["side"], "line": g["line"], "odds": g["odds"], "game": g.get("matchup", "")} for g in r["leg_list"]]
            else:
                for t in str(r.get("ticket", "")).split(" | "):
                    m = LEG.match(t.strip())
                    if m:
                        legs.append({"who": m["who"], "market": m["mk"], "side": m["side"], "line": float(m["line"]), "odds": int(m["odds"])})
            same = r.get("kind") == "same-game"
            log.append([a.date, sport, r.get("kind") or "cross-game", r.get("game") if same else r.get("book", ""), r["legs"],
                        r.get("fair_price") if same else r.get("odds"), r.get("fair_hit"), r.get("take_if_30") if same else r.get("boost_use"),
                        r.get("ticket", ""), json.dumps(legs), "", ""])
    fair_of = dict(specs(a.fair))
    books_of = {}
    for k, path in specs(a.book_props):
        sport, book = k.split(":", 1)
        books_of.setdefault(sport, []).append((book, path))
    for sport, path in specs(a.all):
        if not os.path.exists(path):
            continue
        rows_all = list(csv.DictReader(open(path)))
        ok_markets = {r["market"] for r in rows_all}
        cands, where = market_candidates(sport, fair_of.get(sport), books_of.get(sport, []), ok_markets)
        mkt_of = {(c["book"], norm(c["who"]), c["market"], c["side"], c["line"]): c for c in cands}
        chosen = {}
        # (a) the 30 cheapest legs at each book by the book's own fair price (the engine's all-lines file)
        best = {}
        for r in rows_all:
            o, mp = fnum(r.get("odds")), fnum(r.get("market_prob"))
            if o is None or mp is None or not (-200 <= o <= 150) or not (0 < mp < 1) or str(r.get("mkt_est", "")).lower() in ("true", "1") or r["market"] == "pass_int":
                continue
            bk = [x.strip().lower() for x in str(r.get("book", "")).split("/")]      # 'over book/under book'
            bk = bk[0] if (r["side"] == "Over" or len(bk) == 1) else bk[1]
            if bk not in BOOKS:
                continue
            k = (bk, r["player"], r["market"])
            if k not in best or mp * dec(o) > best[k][0]:
                best[k] = (mp * dec(o), r, o, mp, bk)
        for bk in BOOKS:
            for v, r, o, mp, _ in sorted([x for x in best.values() if x[4] == bk], key=lambda x: -x[0])[:30]:
                key = (BOOKS[bk], norm(r["player"]), r["market"], r["side"], float(r["line"]))
                m = mkt_of.get(key)
                chosen[key] = [a.date, sport, BOOKS[bk], r["player"], r["market"], r["side"], float(r["line"]), int(o), round(mp, 4), "",
                               where.get(norm(r["player"])) or r.get("game_id", ""), round(m["mkt"], 4) if m and m["mkt"] is not None else "", "book"]
        # (b) the 30 cheapest legs at each book by the OTHER books' fair price
        n_mkt = 0
        for book in BOOKS.values():
            seen = set()
            for c in sorted([x for x in cands if x["book"] == book and x["mkt"] is not None], key=lambda x: -x["mkt"] * dec(x["odds"])):
                if (norm(c["who"]), c["market"]) in seen:
                    continue
                seen.add((norm(c["who"]), c["market"]))
                key = (book, norm(c["who"]), c["market"], c["side"], c["line"])
                if key in chosen:
                    chosen[key][12] = "both"
                else:
                    chosen[key] = [a.date, sport, book, c["who"], c["market"], c["side"], c["line"], c["odds"], round(c["own"], 4), "", c["game"], round(c["mkt"], 4), "market"]
                n_mkt += 1
                if len(seen) >= 30:
                    break
        pool += list(chosen.values())
        sh = shadow_tickets(a.date, sport, cands)
        log += sh
        notes.append(f"{sport}: {len(cands)} two-sided book lines, {sum(c['mkt'] is not None for c in cands)} with 2+ other books; {len(sh)} market-fair paper ticket(s)")
    for sport, path in specs(a.pool):
        if os.path.exists(path):
            pool += json.load(open(path))
    json.dump(log, open(a.out_log, "w")); json.dump(pool, open(a.out_pool, "w"))
    print(f"MENU LOG: {len(log)} menu row(s) -> {a.out_log} (append to 'Menu log'!A1) | {len(pool)} candidate leg(s) -> {a.out_pool} (append to 'Menu pool'!A1)")
    for n in notes:
        print("  " + n)


if __name__ == "__main__":
    main()
