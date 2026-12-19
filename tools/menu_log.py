"""VPE menu log (12/19): turn a night's boost menu into rows for the 'Menu log' and 'Menu pool' tabs so every menu
ticket and every candidate leg gets graded later (menu_grade.py).

  python menu_log.py --date YYYY-MM-DD --menu NBA=menu.json [--all NBA=bets_all.csv] [--pool NHL=pool_nhl.json]
                     [--out-log menu_log_rows.json] [--out-pool menu_pool_rows.json]

Menu log row (12 cells): date, sport, kind, book_or_game, legs, odds, fair_hit, needs, ticket, legs_json, result, legs_hit
  (odds = the ticket's price; for a same-game row the FAIR price, since the app sets the real one.
   needs = the boost % that makes a one-leg-per-game ticket worth using, or the 30%-boost take-if price for a same-game row.)
Menu pool row (11 cells): date, sport, book, who, market, side, line, odds, fair, result, game
  (for NBA / NFL the pool is taken from bets_all.csv: the 30 cheapest legs at each book at fair prices, one per player
   and market, priced -200 to +150; for other leagues market_menu.py writes it.)
"""
import argparse, csv, json, os, re

LEG = re.compile(r"^(?P<who>.+?) (?P<side>Over|Under) (?P<line>-?\d+(?:\.\d+)?) (?P<mk>\S+) \((?P<odds>[+-]\d+)\)$")


def dec(o):
    o = float(o)
    return 1 + (o / 100 if o > 0 else 100 / abs(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True); ap.add_argument("--menu", action="append", default=[])
    ap.add_argument("--all", action="append", default=[]); ap.add_argument("--pool", action="append", default=[])
    ap.add_argument("--out-log", default="menu_log_rows.json"); ap.add_argument("--out-pool", default="menu_pool_rows.json")
    a = ap.parse_args()
    log, pool = [], []
    for spec in a.menu:
        sport, path = spec.split("=", 1)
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
            log.append([a.date, sport, r.get("kind", "cross-game"), r.get("game") if same else r.get("book", ""), r["legs"],
                        r.get("fair_price") if same else r.get("odds"), r.get("fair_hit"), r.get("take_if_30") if same else r.get("boost_use"),
                        r.get("ticket", ""), json.dumps(legs), "", ""])
    for spec in a.all:
        sport, path = spec.split("=", 1)
        if not os.path.exists(path):
            continue
        best = {}
        for r in csv.DictReader(open(path)):
            try:
                o, mp = float(r["odds"]), float(r["market_prob"])
            except (KeyError, ValueError, TypeError):
                continue
            if not (-200 <= o <= 150) or not (0 < mp < 1) or str(r.get("mkt_est", "")).lower() in ("true", "1") or r["market"] == "pass_int":
                continue
            bk = [x.strip().lower() for x in str(r.get("book", "")).split("/")]      # 'over book/under book'
            bk = bk[0] if (r["side"] == "Over" or len(bk) == 1) else bk[1]
            if bk not in ("fanduel", "draftkings"):
                continue
            v = mp * dec(o)
            k = (bk, r["player"], r["market"])
            if k not in best or v > best[k][0]:
                best[k] = (v, r, o, mp, bk)
        for book in ("fanduel", "draftkings"):          # the 30 cheapest legs at each book
            for v, r, o, mp, bk in sorted([x for x in best.values() if x[4] == book], key=lambda x: -x[0])[:30]:
                pool.append([a.date, sport, "FanDuel" if bk == "fanduel" else "DraftKings", r["player"], r["market"], r["side"], float(r["line"]), int(o), round(mp, 4), "", r.get("game_id", "")])
    for spec in a.pool:
        sport, path = spec.split("=", 1)
        if os.path.exists(path):
            pool += json.load(open(path))
    json.dump(log, open(a.out_log, "w")); json.dump(pool, open(a.out_pool, "w"))
    print(f"MENU LOG: {len(log)} menu row(s) -> {a.out_log} (append to 'Menu log'!A1) | {len(pool)} candidate leg(s) -> {a.out_pool} (append to 'Menu pool'!A1)")


if __name__ == "__main__":
    main()
