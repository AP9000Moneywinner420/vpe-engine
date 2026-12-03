"""VPE line-move pattern scorecard (12/3, report-only). Does any pattern in how a prop's price or number moved say who wins?

For every NBA prop at DraftKings and FanDuel it rebuilds what was on the board a set number of hours before tip, applies a
fixed list of patterns, and grades each against the box score. One row per pattern per night goes to the 'Move patterns'
tab; nothing here changes a pick. The feed keeps the minute-by-minute history for 7 days only, so this has to run daily.

  python move_patterns.py --feed /tmp/vpe_feed --engine . --done done.json --out move_patterns_rows.json

--feed    a clone of the private feed branch (folders <date>/day.csv and <date>/moves.csv)
--engine  folder holding the pinned vpe_nba.py (used read-only for box scores and name matching)
--done    JSON list of dates already in the tab (or the tab's column A as a get_values result); those are skipped
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd

HOURS = (2, 6)
COLS = ["date", "pattern", "n", "wins", "profit_units", "sum_sq", "what_it_is"]
WHAT = {
    "base_over": "every line: Over", "base_under": "every line: Under",
    "price_with": "price moved 2+ pts on the same number: bet with the move", "price_against": "price moved 2+ pts: bet against the move",
    "number_with": "the number moved: Over if it went up, Under if it went down", "number_against": "the number moved: the other side",
    "number_down_under": "the number dropped: Under at the new number", "number_up_over": "the number rose: Over at the new number",
    "books_gap3": "books 3+ pts apart on the same number: the better price on each side",
    "books_diff_number": "books show different numbers: Over the lower, Under the higher",
    "after_move_continued": "after a 2+ pt price move: wins = times the price kept going the same way by the close (not a bet)",
    "after_move_reversed": "after a 2+ pt price move: wins = times the price came back by the close (not a bet)",
}


def imp(o):
    o = float(o)
    return 100 / (o + 100) if o > 0 else -o / (-o + 100)


def dec(o):
    o = float(o)
    return 1 + (o / 100 if o > 0 else 100 / abs(o))


def ok(v):
    return pd.notna(v) and abs(float(v)) >= 100


def board(day, mv, acts, hours):
    g = dict(tuple(mv.groupby(["bet", "market", "book"])))
    recs = []
    for r in day.itertuples():
        a = acts.get((r.bet, r.market))
        if a is None or pd.isna(r.tip):
            continue
        T = r.tip - pd.Timedelta(hours=hours)
        if r.t0 > T:
            continue
        line, o, u = r.first_line, r.first_over, r.first_under
        l0, o0, u0 = line, o, u
        h = g.get((r.bet, r.market, r.book))
        if h is not None:
            for m in h[h.t <= T].sort_values("t").itertuples():
                line, o, u = m.new_line, m.new_over, m.new_under
        if pd.isna(line) or pd.isna(l0) or not all(ok(v) for v in (o, u, o0, u0)) or a == float(line):
            continue
        pl = imp(r.last_over) / (imp(r.last_over) + imp(r.last_under)) if ok(r.last_over) and ok(r.last_under) else np.nan
        over = int(a > float(line))
        recs.append(dict(bet=r.bet, market=r.market, book=str(r.book)[:2], l0=float(l0), p0=imp(o0) / (imp(o0) + imp(u0)), line=float(line),
                         p=imp(o) / (imp(o) + imp(u)), over=over, ro=over * dec(o) - 1, ru=(1 - over) * dec(u) - 1, o=float(o), u=float(u),
                         lastl=r.last_line, plast=pl))
    return pd.DataFrame(recs)


def score(x):
    out = {}
    def put(k, rets, wins=None):
        rets = np.asarray(rets, dtype=float)
        out[k] = (len(rets), int((rets > 0).sum()) if wins is None else int(wins), float(rets.sum()), float((rets ** 2).sum()))
    if x.empty:
        return out
    put("base_over", x.ro); put("base_under", x.ru)
    s = x[x.l0 == x.line].assign(d=lambda z: z.p - z.p0)
    put("price_with", np.r_[s[s.d >= .02].ro, s[s.d <= -.02].ru]); put("price_against", np.r_[s[s.d >= .02].ru, s[s.d <= -.02].ro])
    up, dn = x[x.line > x.l0], x[x.line < x.l0]
    put("number_with", np.r_[up.ro, dn.ru]); put("number_against", np.r_[up.ru, dn.ro])
    put("number_down_under", dn.ru); put("number_up_over", up.ro)
    k = x.pivot_table(index=["bet", "market"], columns="book", values=["line", "p", "o", "u", "over"], aggfunc="first").dropna()
    if len(k) and {"dr", "fa"} <= set(k.columns.get_level_values(1)):
        k.columns = [a + "_" + b for a, b in k.columns]
        same = k[k.line_dr == k.line_fa].assign(gap=lambda z: z.p_dr - z.p_fa)
        a, b = same[same.gap >= .03], same[same.gap <= -.03]
        put("books_gap3", np.r_[a.over_fa * a.o_fa.map(dec) - 1, (1 - a.over_dr) * a.u_dr.map(dec) - 1,
                                b.over_dr * b.o_dr.map(dec) - 1, (1 - b.over_fa) * b.u_fa.map(dec) - 1])
        dl = k[k.line_dr != k.line_fa]
        lo = np.where(dl.line_dr < dl.line_fa, "dr", "fa")
        ov = np.where(lo == "dr", dl.over_dr * dl.o_dr.map(dec) - 1, dl.over_fa * dl.o_fa.map(dec) - 1)
        un = np.where(lo == "dr", (1 - dl.over_fa) * dl.u_fa.map(dec) - 1, (1 - dl.over_dr) * dl.u_dr.map(dec) - 1)
        put("books_diff_number", np.r_[ov, un])
    mm = s[s.plast.notna() & (s.lastl == s.line) & (s.d.abs() >= .02)]
    c = np.sign(mm.d) * np.sign(mm.plast - mm.p)
    out["after_move_continued"] = (len(mm), int((c > 0).sum()), 0.0, 0.0)
    out["after_move_reversed"] = (len(mm), int((c < 0).sum()), 0.0, 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feed", required=True); ap.add_argument("--engine", default="."); ap.add_argument("--done")
    ap.add_argument("--out", default="move_patterns_rows.json")
    a = ap.parse_args()
    sys.path.insert(0, a.engine)
    import vpe_nba as v
    done = set()
    if a.done and os.path.exists(a.done):
        j = json.load(open(a.done))
        j = j.get("values", []) if isinstance(j, dict) else j
        done = {str(r[0] if isinstance(r, list) and r else r).lstrip("'")[:10] for r in j}
    today = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    rows, notes = [], []
    for d in sorted(glob.glob(os.path.join(a.feed, "20??-??-??"))):
        date = os.path.basename(d)
        if date >= today or date in done or not (os.path.exists(os.path.join(d, "day.csv")) and os.path.exists(os.path.join(d, "moves.csv"))):
            continue
        try:
            bx = v.load_box(v.season_for(pd.Timestamp(date)), max_age_hours=1)
            bx = bx[(bx["date"] == pd.Timestamp(date)) & bx["played"].astype(bool)]
        except Exception as e:
            notes.append(f"{date}: box scores unavailable ({e})"); continue
        if bx.empty:
            notes.append(f"{date}: no box scores yet"); continue
        day, mv = pd.read_csv(os.path.join(d, "day.csv")), pd.read_csv(os.path.join(d, "moves.csv"))
        day = day[day.market.isin(list(v.MARKETS))]; mv = mv[mv.market.isin(list(v.MARKETS))]
        mv["t"] = pd.to_datetime(mv.time_utc.str.replace(" UTC", ""), utc=True)
        day["tip"] = pd.to_datetime(day.tip_utc, utc=True); day["t0"] = pd.to_datetime(day.first_seen_utc.str.replace(" UTC", ""), utc=True)
        acts = {}
        byk = {k: g for k, g in bx.groupby("_key")}
        for bet, mk in day[["bet", "market"]].drop_duplicates().itertuples(index=False):
            g = byk.get(v.norm_name(bet))
            if g is not None and len(g):
                acts[(bet, mk)] = float(g[v.MARKETS[mk]].sum(axis=1).iloc[0])
        n_ = 0
        for h in HOURS:
            for k, (n, w, pr, sq) in score(board(day, mv, acts, h)).items():
                rows.append([date, f"{k}@{h}h", n, w, round(pr, 3), round(sq, 3), WHAT[k] + f" ({h} hours before tip)"]); n_ += 1
        notes.append(f"{date}: {n_} pattern rows")
    json.dump(rows, open(a.out, "w"))
    print(f"MOVE PATTERNS: {len(rows)} new row(s) -> {a.out} | " + "; ".join(notes or ["no new graded night in the feed"]))


if __name__ == "__main__":
    main()
