#!/usr/bin/env python3
"""Elo on the CCRL Blitz scale from matches against anchor engines.

    scripts/rating.py result MATCH_OUTPUT.txt "Carp 3.0.1" 3526 60+0.6 > carp.json
    scripts/rating.py add HISTORY.csv --commit SHA --net pz003 --date "2026-12-17 00:00" a.json b.json ...
    scripts/rating.py chart HISTORY.csv rating.svg
    scripts/rating.py anchors HISTORY.csv rating-mecze.svg
    scripts/rating.py table HISTORY.csv rating-ostatni.svg

`result` reads the fastchess output of one match (PotatoZero first, the anchor second) and
writes the estimate for that anchor: anchor rating + Elo difference, with its error margin.
`add` appends one row per commit (replacing an earlier row for the same commit) with the
median of the per-anchor estimates. `chart` draws the median over time (hover a point for
the per-anchor numbers), using the same renderer as the puzzle chart. `anchors` draws one
panel per anchor with the wins, draws and losses of PotatoZero in every run (last 26 runs);
`table` draws the latest run as a table.
"""

import csv
import html
import datetime
import json
import math
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from statystyki_zadan import rysuj  # noqa: E402  (shared chart renderer)

FIELDS = ["date", "commit", "net", "median", "games", "tc", "anchors"]
# A perfect or zero score has no finite Elo; cap the difference instead.
MAX_DIFF = 800


def elo_from_score(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return max(-MAX_DIFF, min(MAX_DIFF, -400 * math.log10(1 / p - 1)))


def result(argv):
    path, anchor, ccrl = argv[0], argv[1], float(argv[2])
    text = open(path, errors="replace").read()
    games = re.findall(r"Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+)", text)
    if not games:
        sys.exit(f"{path}: no 'Games:' line, did the match run?")
    n, w, l, d = map(int, games[-1])
    # "Elo: X +/- Y, nElo: ..." - the plain Elo, not the normalized one.
    elo = re.findall(r"(?<![nN])Elo: (-?[\d.]+|inf|-inf) \+/- ([\d.]+|inf|nan)", text)
    score = (w + d / 2) / n
    diff = elo_from_score(score)
    err = None
    if elo:
        try:
            diff = max(-MAX_DIFF, min(MAX_DIFF, float(elo[-1][0])))
            err = float(elo[-1][1]) or None  # 0 = degenerate sample, no error estimate
        except ValueError:
            pass
    tc = argv[3] if len(argv) > 3 else ""
    json.dump(
        {
            "anchor": anchor,
            "ccrl": ccrl,
            "games": n,
            "wins": w,
            "losses": l,
            "draws": d,
            "score": round(score, 4),
            "diff": round(diff, 1),
            "error": None if err is None else round(err, 1),
            "estimate": round(ccrl + diff),
            "tc": tc,
        },
        sys.stdout,
    )
    print()


def short_commit(label):
    return label[:7] if re.fullmatch(r"[0-9a-f]{40}", label) else label


def add(argv):
    history = argv[0]
    rest = argv[1:]
    opts, files = {}, []
    i = 0
    while i < len(rest):
        if rest[i].startswith("--"):
            opts[rest[i]] = rest[i + 1]
            i += 2
        else:
            files.append(rest[i])
            i += 1
    results = [json.load(open(f)) for f in files]
    if not results:
        sys.exit("no results")
    median = statistics.median(r["estimate"] for r in results)

    def anchor_text(r):
        err = f" ±{r['error']:.0f}" if r["error"] is not None else ""
        return (
            f"{r['anchor']} ({r['ccrl']:.0f}): {r['estimate']}{err}, "
            f"+{r['wins']} -{r['losses']} ={r['draws']}"
        )

    row = {
        "date": opts.get("--date")
        or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M"),
        # A full SHA is shortened; any other label (e.g. a binary name) is kept whole.
        "commit": short_commit(opts.get("--commit", "")),
        "net": opts.get("--net", ""),
        "median": f"{median:.0f}",
        "games": sum(r["games"] for r in results),
        "tc": results[0]["tc"],
        "anchors": "; ".join(anchor_text(r) for r in results),
    }
    try:
        rows = list(csv.DictReader(open(history)))
    except FileNotFoundError:
        rows = []
    rows = [r for r in rows if r["commit"] != row["commit"]] + [row]
    with open(history, "w", newline="") as f:
        out = csv.DictWriter(f, FIELDS)
        out.writeheader()
        out.writerows(rows)
    print(f"median {row['median']}: {row['anchors']}")


def chart(argv):
    history, svg = argv[0], argv[1]
    rows = list(csv.DictReader(open(history)))
    if not rows:
        sys.exit("empty history")
    when = lambda r: datetime.datetime.strptime(r["date"][:16], "%Y-%m-%d %H:%M")
    rows.sort(key=when)
    label = lambda r: f'{r["commit"]} ({r["date"][:10]}, {r["net"]}) | {r["anchors"]} | median'
    points = [(label(r), int(float(r["median"])), r) for r in rows]
    last = rows[-1]
    caption = (
        f'Median of per-anchor estimates, {last["games"]} games at {last["tc"]}; '
        f'latest commit {last["commit"]} ({last["net"]})'
    )
    panels = [("Elo on the CCRL Blitz scale", "", 25, points)]
    rysuj(rows, when, panels, caption, "Elo history against anchor engines", svg)


ANCHOR_RE = re.compile(
    r"(?P<name>.+?) \((?P<ccrl>\d+)\): (?P<est>\d+)(?: ±(?P<err>\d+))?, "
    r"\+(?P<w>\d+) -(?P<l>\d+) =(?P<d>\d+)"
)


def table(argv):
    history, svg = argv[0], argv[1]
    rows = list(csv.DictReader(open(history)))
    if not rows:
        sys.exit("empty history")
    last = max(rows, key=lambda r: r["date"])
    anchors = [m.groupdict() for m in map(ANCHOR_RE.match, last["anchors"].split("; ")) if m]
    if not anchors:
        sys.exit(f"cannot read the anchors of {last['commit']}")
    anchors.sort(key=lambda a: int(a["ccrl"]))
    w, d, l = (sum(int(a[k]) for a in anchors) for k in "wdl")
    body = [
        (f'{a["name"]} ({a["ccrl"]})', a["w"], a["d"], a["l"],
         (int(a["w"]) + int(a["d"]) / 2) / (int(a["w"]) + int(a["d"]) + int(a["l"])),
         a["est"] + (f' ±{a["err"]}' if a["err"] else ""))
        for a in anchors
    ]
    body.append(("All anchors", w, d, l, (w + d / 2) / (w + d + l), f'{last["median"]} (median)'))

    W, row_h, top = 760, 28, 58
    cols = [("Anchor (CCRL)", 24, "start"), ("Wins", 330, "end"), ("Draws", 410, "end"),
            ("Losses", 490, "end"), ("Score", 580, "end"), ("Estimate", 736, "end")]
    e = html.escape
    out = [
        f'<text class="tytul" x="24" y="28">Latest rating: commit {e(last["commit"])} '
        f'({e(last["net"])}, {e(last["date"][:10])}, {e(last["tc"])})</text>',
        f'<line class="siatka" x1="24" x2="{W - 24}" y1="{top + 8}" y2="{top + 8}"/>',
    ]
    out += [f'<text class="os" x="{x}" y="{top}" text-anchor="{a}">{t}</text>' for t, x, a in cols]
    for i, (name, *vals) in enumerate(body):
        y = top + 30 + i * row_h
        cls = "wartosc" if i == len(body) - 1 else "komorka"
        if i == len(body) - 1:
            out.append(f'<line class="siatka" x1="24" x2="{W - 24}" y1="{y - 19}" y2="{y - 19}"/>')
        cells = [name, vals[0], vals[1], vals[2], f"{vals[3] * 100:.1f}%", vals[4]]
        out += [f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{a}">{e(str(c))}</text>'
                for c, (_, x, a) in zip(cells, cols)]
    H = top + 30 + len(body) * row_h - 8
    style = """
  svg { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; font-variant-numeric: tabular-nums; }
  .tlo { fill: #ffffff; }
  .tytul { font-size: 14px; font-weight: 600; fill: #191919; }
  .os { font-size: 11px; fill: #666666; }
  .komorka { font-size: 13px; fill: #191919; }
  .wartosc { font-size: 13px; font-weight: 600; fill: #191919; }
  .siatka { stroke: #e5e5e5; stroke-width: 1; }
  @media (prefers-color-scheme: dark) {
    .tlo { fill: #191919; }
    .tytul, .komorka, .wartosc { fill: #efefef; }
    .os { fill: #9c9c9c; }
    .siatka { stroke: #383838; }
  }"""
    open(svg, "w").write(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-label="Wins, draws and losses against each anchor">\n<style>{style}\n</style>\n'
        f'<rect class="tlo" width="{W}" height="{H}" rx="6"/>\n' + "\n".join(out) + "\n</svg>\n"
    )


def anchors_chart(argv):
    """One panel per anchor: a 100% bar of wins/draws/losses for every run, oldest left."""
    history, svg = argv[0], argv[1]
    rows = sorted(csv.DictReader(open(history)), key=lambda r: r["date"])[-26:]
    if not rows:
        sys.exit("empty history")
    runs = []  # per run: {anchor name: groupdict}
    for r in rows:
        found = (ANCHOR_RE.match(t) for t in r["anchors"].split("; "))
        runs.append({m["name"]: m.groupdict() for m in found if m})
    names = sorted({n for run in runs for n in run}, key=lambda n: next(
        int(run[n]["ccrl"]) for run in runs if n in run))
    e = html.escape
    W, left, right, top = 760, 56, 24, 56
    PH, BAR_H = 204, 130  # panel height, bar area height
    width = W - left - right
    slot = width / max(len(runs), 1)
    bar = min(48, slot * 0.7)
    out = [f'<text class="tytul" x="{left}" y="24">Wins, draws and losses against each anchor</text>',
           f'<text class="os" x="{W - right}" y="44" text-anchor="end">'
           f'under each bar: date and score of PotatoZero</text>']
    lx = left
    for cls, label in (("w", "Wins"), ("d", "Draws"), ("l", "Losses")):
        out.append(f'<rect class="{cls}" x="{lx}" y="35" width="10" height="10" rx="2"/>')
        out.append(f'<text class="os" x="{lx + 15}" y="44">{label}</text>')
        lx += 70
    for k, name in enumerate(names):
        y0 = top + k * PH
        latest = next(run[name] for run in reversed(runs) if name in run)
        est = latest["est"] + (f' ±{latest["err"]}' if latest["err"] else "")
        out.append(f'<text class="podtytul" x="{left}" y="{y0 + 18}">{e(name)} '
                   f'(CCRL {latest["ccrl"]})</text>')
        out.append(f'<text class="os" x="{W - right}" y="{y0 + 18}" text-anchor="end">'
                   f'latest estimate {est}</text>')
        by = y0 + 30  # top of the bar area
        for pct in (0, 50, 100):
            y = by + BAR_H * (1 - pct / 100)
            out.append(f'<line class="{"os-linia" if pct == 0 else "siatka"}" x1="{left}" '
                       f'x2="{W - right}" y1="{y:.1f}" y2="{y:.1f}"/>')
            out.append(f'<text class="os" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{pct}%</text>')
        for i, (r, run) in enumerate(zip(rows, runs)):
            cx = left + slot * (i + 0.5)
            out.append(f'<text class="os" x="{cx:.1f}" y="{by + BAR_H + 16}" '
                       f'text-anchor="middle">{e(r["date"][5:10])}</text>')
            if name not in run:
                continue
            a = run[name]
            w, d, l = int(a["w"]), int(a["d"]), int(a["l"])
            n = w + d + l
            score = (w + d / 2) / n * 100
            tip = (f'{r["date"][:10]} {r["commit"]} ({r["net"]}): +{w} ={d} -{l}, '
                   f'score {score:.1f}%, estimate {a["est"]}')
            out.append(f'<text class="os" x="{cx:.1f}" y="{by + BAR_H + 30}" '
                       f'text-anchor="middle">{score:.0f}%</text>')
            out.append(f'<g class="pkt"><title>{e(tip)}</title>')
            y = by + BAR_H
            for cls, v in (("w", w), ("d", d), ("l", l)):  # wins at the bottom
                h = BAR_H * v / n
                if h <= 0:
                    continue
                y -= h
                gap = 2 if y > by + 0.5 else 0  # 2px surface gap between segments
                out.append(f'<rect class="{cls}" x="{cx - bar / 2:.1f}" y="{y + gap:.1f}" '
                           f'width="{bar:.1f}" height="{max(h - gap, 0.5):.1f}"/>')
                if h >= 16:
                    out.append(f'<text class="w-{cls}" x="{cx:.1f}" y="{y + h / 2 + 4 + gap / 2:.1f}" '
                               f'text-anchor="middle">{v}</text>')
            out.append("</g>")
    H = top + len(names) * PH + 4
    style = """
  svg { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; font-variant-numeric: tabular-nums; }
  .tlo { fill: #ffffff; }
  .tytul { font-size: 14px; font-weight: 600; fill: #191919; }
  .podtytul { font-size: 13px; font-weight: 600; fill: #191919; }
  .os { font-size: 11px; fill: #666666; }
  .siatka { stroke: #e7e7e7; stroke-width: 1; }
  .os-linia { stroke: #c2c2c2; stroke-width: 1; }
  .w { fill: #257de0; } .d { fill: #b4b4b4; } .l { fill: #ec4647; }
  .w-w, .w-l { font-size: 11px; font-weight: 600; fill: #ffffff; }
  .w-d { font-size: 11px; font-weight: 600; fill: #191919; }
  .pkt:hover rect { opacity: 0.85; }
  @media (prefers-color-scheme: dark) {
    .tlo { fill: #191919; }
    .tytul, .podtytul { fill: #efefef; }
    .os { fill: #9c9c9c; }
    .siatka { stroke: #303030; }
    .os-linia { stroke: #474747; }
    .w { fill: #338ced; } .d { fill: #5c5c5c; } .l { fill: #eb6263; }
    .w-d { fill: #efefef; }
  }"""
    open(svg, "w").write(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-label="Wins, draws and losses against each anchor over time">\n'
        f'<style>{style}\n</style>\n<rect class="tlo" width="{W}" height="{H}" rx="6"/>\n'
        + "\n".join(out) + "\n</svg>\n"
    )


if __name__ == "__main__":
    commands = {"result": result, "add": add, "chart": chart, "anchors": anchors_chart, "table": table}
    if len(sys.argv) < 4 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](sys.argv[2:])
