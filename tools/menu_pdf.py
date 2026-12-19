"""VPE boost-menu PDF (12/19): one page per sport with every menu row and a tap-to-open bet-slip link per leg.

  python menu_pdf.py --menu menu.json [--menu menu_nhl.json ...] --links links.csv --title "VPE boost menu" --out VPE_menu.pdf

A menu row either carries "leg_list" ([{label, url, book}], from market_menu.py) or only "ticket"
("Player Over 8.5 reb (-118) | ..."), in which case each leg is looked up in --links (the odds feed's links.csv:
bet, market, line, side, book, odds, url). Links are never opened or checked here: they are printed as-is.
"""
import argparse, csv, html, json, os, re

LEG = re.compile(r"^(?P<who>.+?) (?P<side>Over|Under) (?P<line>-?\d+(?:\.\d+)?) (?P<mk>\S+) \((?P<odds>[+-]\d+)\)$")


def norm(s):
    s = str(s).lower().replace(".", "").replace("'", "").replace("’", "").replace("-", " ")
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menu", action="append", required=True); ap.add_argument("--links", action="append", default=[])
    ap.add_argument("--title", default="VPE boost menu"); ap.add_argument("--asof", default=""); ap.add_argument("--out", default="VPE_menu.pdf")
    a = ap.parse_args()
    L = []
    for lp in a.links:
        if os.path.exists(lp):
            L += list(csv.DictReader(open(lp)))
    idx = {}
    for l in L:
        try:
            idx.setdefault((norm(l.get("bet", "")), l.get("market", ""), l.get("side", ""), round(float(l.get("line") or 0), 1)), {})[str(l.get("book", "")).lower()] = l["url"]
        except Exception:
            pass
    stats = {"links": 0, "nolinks": 0}

    def leg_links(text, book):
        m = LEG.match(text.strip())
        if not m:
            return []
        who, mk = m["who"], m["mk"]
        d = idx.get((norm(who), mk, m["side"], round(float(m["line"]), 1))) or idx.get((norm(who.replace(" @ ", "@")), mk, m["side"], round(float(m["line"]), 1))) or {}
        bk = (book or "").lower()
        if bk and bk in d:
            return [(book, d[bk])]
        return [] if bk else [({"draftkings": "DraftKings", "fanduel": "FanDuel"}.get(k, k), u) for k, u in sorted(d.items())]

    e = html.escape
    blocks = []
    def pretty(text):
        m = LEG.match(text.strip())
        if not m:
            return text
        who, sd, ln, mk, od = m["who"], m["side"], float(m["line"]), m["mk"], m["odds"]
        if mk == "ml":
            return f"{who} to win ({od})"
        if mk == "spread":
            return f"{who} {ln:+g} ({od})"
        if mk == "total":
            return f"{who.replace('@', ' @ ')} {sd} {ln:g} points ({od})"
        return f"{who} {sd} {ln:g} {mk.replace('_', ' ')} ({od})"

    for mp in a.menu:
        lab_ = ""
        if "=" in mp and not os.path.exists(mp):          # --menu NBA=menu.json
            lab_, mp = mp.split("=", 1)
        if not os.path.exists(mp):
            continue
        rows = json.load(open(mp))
        if not rows:
            continue
        for kind, head in (("cross-game", "One leg per game: match your parlay boost"), ("same-game", "Same game: match your same-game boost")):
            rs = [r for r in rows if r.get("kind", "cross-game") == kind]
            if not rs:
                continue
            lg = lab_ or rs[0].get("league") or ""
            out = [f"<h2>{e((lg + ' · ') if lg else '')}{e(head)}</h2>"]
            for r in rs:
                if kind == "cross-game":
                    hd = (f"<b>{e(r['book'])} · {r['legs']} leg{'s' if r['legs'] != 1 else ''} · {int(r['odds']):+d}</b> "
                          f"<span class='need'>worth using with a boost of {r['boost_use']:.0f}% or more</span>"
                          f"<div class='sub'>hits about {100 * r['fair_hit']:.0f}% · no boost {100 * r['no_boost_value']:+.1f}% · breaks even at {r['boost_even']:.0f}%"
                          + ("" if r.get("gate", True) else " · certainty gate NOT met") + "</div>")
                else:
                    hd = (f"<b>{e(r.get('game', ''))} · {r['legs']} legs</b> <span class='need'>app price before the boost must be at least "
                          f"{int(r['take_if_25']):+d} (25% boost) · {int(r['take_if_30']):+d} (30%) · {int(r['take_if_50']):+d} (50%)</span>"
                          f"<div class='sub'>hit together about {100 * r['fair_hit']:.0f}% · fair price {int(r['fair_price']):+d}</div>")
                legs = r.get("leg_list") or [{"label": t, "url": None, "book": r.get("book")} for t in str(r.get("ticket", "")).split(" | ") if t.strip()]
                li = []
                for g in legs:
                    lk = [(g.get("book") or "", g["url"])] if g.get("url") else leg_links(g["label"], g.get("book"))
                    if lk:
                        stats["links"] += 1
                        btn = " ".join(f"<a class='btn' href='{e(u)}'>Open in {e(b or 'the app')} &#8599;</a>" for b, u in lk)
                    else:
                        stats["nolinks"] += 1
                        btn = "<span class='nolink'>no link for this line: find it in the app</span>"
                    li.append(f"<div class='leg'><span>{e(pretty(g['label']))}</span>{btn}</div>")
                out.append(f"<div class='card'>{hd}{''.join(li)}</div>")
            blocks.append("".join(out))
    doc = f"""<!doctype html><html><head><meta charset='utf-8'><style>
body{{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#111;margin:22px;font-size:12.5px}}
h1{{font-size:20px;margin:0 0 2px}} h2{{font-size:14px;margin:18px 0 6px;border-bottom:1px solid #ddd;padding-bottom:3px}}
.note{{color:#555;margin:2px 0 10px}} .card{{border:1px solid #ddd;border-radius:8px;padding:8px 10px;margin:7px 0;page-break-inside:avoid}}
.need{{color:#0a5;font-weight:600;margin-left:6px}} .sub{{color:#666;margin:2px 0 5px}}
.leg{{display:flex;justify-content:space-between;align-items:center;padding:3px 0;border-top:1px dotted #e3e3e3}}
.btn{{background:#1a56db;color:#fff;text-decoration:none;padding:3px 9px;border-radius:5px;font-size:11.5px;margin-left:6px;white-space:nowrap}}
.nolink{{color:#999;font-size:11px}} .foot{{color:#666;margin-top:14px;font-size:11px}}
</style></head><body><h1>{e(a.title)}</h1><div class='note'>{e(a.asof)} · Find the row for the boost you have. No boost = no bet: without one every row loses the book's cut.</div>
{''.join(blocks) or '<p>No menu rows today.</p>'}
<div class='foot'>Prices move: check each price in the app before placing. Fair-price arithmetic, not a prediction and not a promise of profit.</div></body></html>"""
    hp = os.path.splitext(a.out)[0] + ".html"
    open(hp, "w").write(doc)
    how = "html only"
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            b = pw.chromium.launch(); pg = b.new_page(); pg.goto("file://" + os.path.abspath(hp)); pg.pdf(path=a.out, format="Letter", print_background=True); b.close()
        how = "chromium"
    except Exception as ex:
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
            from reportlab.lib.styles import getSampleStyleSheet
            st = getSampleStyleSheet(); story = [Paragraph(e(a.title), st["Title"])]
            txt = re.sub(r"<style>.*?</style>", "", doc, flags=re.S)
            for part in re.split(r"</div>|</h2>|</h1>", txt):
                t = re.sub(r"<(?!/?a\b|/?b\b)[^>]+>", " ", part).strip()
                t = re.sub(r"<a class='btn' href='([^']+)'>", r"<a href='\1' color='blue'>", t)
                if t:
                    story += [Paragraph(t, st["BodyText"]), Spacer(1, 3)]
            SimpleDocTemplate(a.out, pagesize=letter).build(story); how = "reportlab"
        except Exception as ex2:
            how = f"html only ({type(ex2).__name__})"
    print(f"MENU PDF: {a.out if how != 'html only' and not how.startswith('html only') else hp} ({how}) | legs with a link {stats['links']}, without {stats['nolinks']}")


if __name__ == "__main__":
    main()
