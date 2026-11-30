"""VPE game-line closing prices (11/30). The closing-prices job only sees player props, so spread / total / moneyline bets
never got a closing price. This fills them from the 'Line moves' tab (the last price each book showed before tip).

  python game_close.py --log nba_tab.json --moves moves_1.json [moves_2.json ...] --out game_close.json

--log    the NBA tab, all columns, header row first (JSON list of rows or a {"values": [...]} object, rows in sheet order)
--moves  'Line moves' rows (columns A:S) for the dates wanted, any number of files, with or without the header
Writes [{"row": N, "closing_odds": X}] for bets and legs on game lines whose closing_odds cell is blank and whose exact line
was still on the board at the last pull. A different (alt) line gets no price. Changes nothing itself.
"""
import argparse, json

ALIAS = {"GSW": "GS", "NYK": "NY", "SAS": "SA", "NOP": "NO", "UTA": "UTAH", "WAS": "WSH", "PHO": "PHX"}


def rows(path):
    j = json.load(open(path))
    if isinstance(j, dict):
        j = j.get("values") or j.get("content", {}).get("values") or []
    return [list(r) for r in j if isinstance(r, list)]


def num(x):
    try:
        return float(str(x).replace("'", "").replace("+", "").strip())
    except Exception:
        return None


def team(x):
    x = str(x).strip().upper()
    return ALIAS.get(x, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True); ap.add_argument("--moves", nargs="+", required=True); ap.add_argument("--out", default="game_close.json")
    a = ap.parse_args()
    mv = {}
    for f in a.moves:
        for r in rows(f):
            r = r + [""] * (19 - len(r))
            if r[3] not in ("ml", "spread", "total"):
                continue
            d, bk = str(r[0]).lstrip("'")[:10], str(r[4]).lower()[:2]
            away, home = [team(t) for t in str(r[2]).replace(" ", "").split("@")[:2]] if "@" in str(r[2]) else ("", "")
            mv[(d, r[3], bk, home, away)] = (num(r[14]), num(r[15]), num(r[16]))
    log = rows(a.log)
    h = [str(c).strip() for c in log[0]]
    ix = {c: h.index(c) for c in ("date", "player", "market", "side", "line", "book", "closing_odds", "bet_type")}
    out, seen = [], 0
    for n, r in enumerate(log[1:], 2):
        r = r + [""] * (len(h) - len(r))
        mk = r[ix["market"]]
        if mk not in ("ml", "spread", "total") or r[ix["bet_type"]] not in ("straight", "leg") or str(r[ix["closing_odds"]]).strip():
            continue
        seen += 1
        d, bk = str(r[ix["date"]]).lstrip("'")[:10], str(r[ix["book"]]).lower()[:2]
        who, side, line = str(r[ix["player"]]).upper().replace(" ", ""), str(r[ix["side"]]), num(r[ix["line"]]) or 0.0
        for (d2, mk2, bk2, home, away), (ll, lo, lu) in mv.items():
            if d2 != d or mk2 != mk or bk2 != bk or lo is None or lu is None:
                continue
            px = None
            if mk == "total" and who == f"{away}@{home}" and ll is not None and abs(ll - line) < 0.01:
                px = lo if side == "Over" else lu
            elif mk == "ml" and team(who) in (home, away):
                px = lo if team(who) == home else lu
            elif mk == "spread" and team(who) in (home, away) and ll is not None:
                want = ll if team(who) == home else -ll
                px = (lo if team(who) == home else lu) if abs(want - line) < 0.01 else None
            if px is not None:
                out.append({"row": n, "closing_odds": int(px)})
                break
    json.dump(out, open(a.out, "w"))
    print(f"GAME-LINE CLOSES: {seen} game-line bet(s)/leg(s) without a closing price; {len(out)} priced from the Line moves tab -> {a.out}"
          + ("" if len(out) == seen else f" ({seen - len(out)} left blank: alt line, other date, or no line-move row)"))


if __name__ == "__main__":
    main()
