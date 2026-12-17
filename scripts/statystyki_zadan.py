#!/usr/bin/env python3
"""Historia testu zadań (potatozero zadania --json) i jej wykres SVG.

    scripts/statystyki_zadan.py dopisz WYNIK.json HISTORIA.csv --commit SHA --siec pz003 --opis "..."
    scripts/statystyki_zadan.py wykres HISTORIA.csv WYKRES.svg

`dopisz` dodaje wiersz (albo zastępuje wiersz tego samego commita). `wykres` rysuje dwa
panele jeden pod drugim, każdy z własną osią: odsetek rozwiązanych zadań i ranking silnika
na skali zadań Lichessa. Oś X to czas (data commita), więc odstępy między punktami
odpowiadają odstępom w czasie. Napisy na wykresie po angielsku. Kolory i tryb ciemny przez prefers-color-scheme; najechanie na punkt
pokazuje od razu jego wartość (CSS :hover) i, po chwili, commit (element <title>). Bez zależności poza biblioteką standardową.
"""

import csv
import datetime
import json
import sys
from html import escape

POLA = ["data", "commit", "siec", "zadan", "rozwiazane", "procent", "ranking", "limit", "opis"]


def dopisz(argv):
    wynik, historia = argv[0], argv[1]
    opcje = dict(zip(argv[2::2], argv[3::2]))
    w = json.load(open(wynik))
    wiersz = {
        "data": opcje.get("--data")
        or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "commit": opcje.get("--commit", "")[:7],
        "siec": opcje.get("--siec", ""),
        "zadan": w["zadan"],
        "rozwiazane": w["rozwiazane"],
        "procent": f'{w["procent"]:.2f}',
        "ranking": f'{w["ranking"]:.0f}',
        "limit": w["limit"],
        "opis": opcje.get("--opis", "").replace("\n", " ")[:100],
    }
    try:
        wiersze = list(csv.DictReader(open(historia)))
    except FileNotFoundError:
        wiersze = []
    wiersze = [r for r in wiersze if r["commit"] != wiersz["commit"]] + [wiersz]
    with open(historia, "w", newline="") as f:
        z = csv.DictWriter(f, POLA)
        z.writeheader()
        z.writerows(wiersze)


def limit_en(limit):
    """Opis limitu z `zadania` ("50000 węzłów na ruch") po angielsku na wykres."""
    liczba = "".join(c for c in limit if c.isdigit())
    if not liczba:
        return limit
    return f"{int(liczba):,} nodes per move" if "węz" in limit else f"{int(liczba)} ms per move"


def skala(lo, hi, krok):
    """Zaokrąglony zakres osi i podziałka."""
    lo = (lo // krok) * krok
    hi = -(-hi // krok) * krok
    if hi == lo:
        hi = lo + krok
    return lo, hi


def panel(punkty, y0, wys, tytul, jednostka, krok, x_px, szer, lewo):
    """Jeden panel: tytuł, siatka, oś Y, linia, punkty, etykieta ostatniej wartości."""
    wart = [p[1] for p in punkty]
    lo, hi = skala(min(wart), max(wart), krok)
    gora, dol = y0 + 34, y0 + wys - 28
    yp = lambda v: dol - (v - lo) / (hi - lo) * (dol - gora)
    out = [f'<text class="tytul" x="{lewo}" y="{y0 + 16}">{escape(tytul)}</text>']
    v = lo
    while v <= hi + 1e-9:
        y = yp(v)
        out.append(f'<line class="siatka" x1="{lewo}" x2="{lewo + szer}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<text class="os" x="{lewo - 8}" y="{y + 4:.1f}" text-anchor="end">{v:g}{jednostka}</text>')
        v += krok
    xy = [(x_px(i), yp(w)) for i, (_, w, _) in enumerate(punkty)]
    if len(xy) > 1:
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)
        out.append(f'<polyline class="linia" points="{d}"/>')
    for (x, y), (opis, w, _) in zip(xy, punkty):
        # Dymek z wartością widoczny od razu po najechaniu (CSS :hover), <title> z opisem commita.
        kot = "end" if x > lewo + szer - 40 else "start" if x < lewo + 40 else "middle"
        out.append(
            f'<g class="pkt"><circle class="cel" cx="{x:.1f}" cy="{y:.1f}" r="10"/>'
            f'<circle class="kropka" cx="{x:.1f}" cy="{y:.1f}" r="4"/>'
            f'<text class="dymek" x="{x:.1f}" y="{y - 12:.1f}" text-anchor="{kot}">{w:g}{jednostka}</text>'
            f"<title>{escape(opis)}: {w:g}{jednostka}</title></g>"
        )
    x, y = xy[-1]
    out.append(f'<text class="wartosc" x="{x + 10:.1f}" y="{y + 4:.1f}">{wart[-1]:g}{jednostka}</text>')
    return out


def rysuj(wiersze, czas, panele, podpis, aria, svg):
    """Wspólny rysunek: panele jeden pod drugim na wspólnej osi czasu.

    `wiersze` posortowane po czasie, `czas(r)` -> datetime, `panele` = lista
    (tytuł, jednostka, krok osi, punkty), punkty = [(opis do podpowiedzi, wartość, wiersz)].
    Używa go też scripts/rating.py.
    """
    W, lewo, prawo = 760, 64, 72
    szer = W - lewo - prawo
    # Oś czasu od północy pierwszego dnia do północy po ostatnim dniu (min. 1 dzień).
    t0 = czas(wiersze[0]).replace(hour=0, minute=0)
    t1 = czas(wiersze[-1]).replace(hour=0, minute=0) + datetime.timedelta(days=1)
    rozp = (t1 - t0).total_seconds()
    x_t = lambda t: lewo + (t - t0).total_seconds() / rozp * szer
    x_px = lambda i: x_t(czas(wiersze[i]))
    HP = 230
    elementy = []
    for k, (tytul, jednostka, krok_osi, punkty) in enumerate(panele):
        elementy += panel(punkty, k * HP, HP, tytul, jednostka, krok_osi, x_px, szer, lewo)
    # Oś X: daty co `krok` dni (najwyżej ok. 8 etykiet), kreska na dole każdego panelu.
    dol = len(panele) * HP - 6
    dni = (t1 - t0).days
    krok = next(k for k in (1, 2, 7, 14, 30, 61, 91, 182, 365, 10**6) if dni / k <= 8)
    d = t0
    while d <= t1:
        x = x_t(d)
        for k in range(len(panele)):
            y_dol = (k + 1) * HP - 28
            elementy.append(
                f'<line class="siatka" x1="{x:.1f}" x2="{x:.1f}" y1="{y_dol}" y2="{y_dol + 4}"/>'
            )
        kot = "start" if d == t0 else "end" if d >= t1 else "middle"
        elementy.append(
            f'<text class="os" x="{x:.1f}" y="{dol}" text-anchor="{kot}">{d:%Y-%m-%d}</text>'
        )
        d += datetime.timedelta(days=krok)
    elementy.append(f'<text class="os" x="{lewo}" y="{len(panele) * HP + 14}">{escape(podpis)}</text>')
    styl = """
  svg { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; }
  .tlo { fill: #ffffff; }
  .tytul { font-size: 14px; font-weight: 600; fill: #191919; }
  .os { font-size: 11px; fill: #666666; }
  .wartosc { font-size: 12px; font-weight: 600; fill: #191919; }
  .siatka { stroke: #e5e5e5; stroke-width: 1; }
  .linia { fill: none; stroke: #257de0; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
  .kropka { fill: #257de0; stroke: #ffffff; stroke-width: 2; }
  .cel { fill: transparent; }
  .pkt:hover .kropka { r: 6; }
  .dymek { display: none; font-size: 12px; font-weight: 600; fill: #191919;
    paint-order: stroke; stroke: #ffffff; stroke-width: 4px; stroke-linejoin: round; }
  .pkt:hover .dymek { display: inline; }
  @media (prefers-color-scheme: dark) {
    .tlo { fill: #191919; }
    .tytul, .wartosc { fill: #efefef; }
    .os { fill: #9c9c9c; }
    .siatka { stroke: #383838; }
    .linia { stroke: #338ced; }
    .kropka { fill: #338ced; stroke: #191919; }
    .dymek { fill: #efefef; stroke: #191919; }
  }"""
    H = len(panele) * HP + 22
    tresc = "\n".join(elementy)
    open(svg, "w").write(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-label="{escape(aria)}">\n<style>{styl}\n</style>\n'
        f'<rect class="tlo" width="{W}" height="{H}" rx="6"/>\n{tresc}\n</svg>\n'
    )


def wykres(argv):
    historia, svg = argv[0], argv[1]
    wiersze = list(csv.DictReader(open(historia)))
    if not wiersze:
        sys.exit("pusta historia")
    czas = lambda r: datetime.datetime.strptime(r["data"][:16], "%Y-%m-%d %H:%M")
    wiersze.sort(key=czas)
    opis = lambda r: f'{r["commit"]} ({r["data"][:10]}, {r["siec"]}) {r["opis"]}'
    proc = [(opis(r), round(float(r["procent"]), 2), r) for r in wiersze]
    rank = [(opis(r), int(float(r["ranking"])), r) for r in wiersze]
    ostatni = wiersze[-1]
    podpis = (
        f'{int(ostatni["zadan"]):,} puzzles, {limit_en(ostatni["limit"])}; latest commit '
        f'{ostatni["commit"]} ({ostatni["siec"]}): {int(ostatni["rozwiazane"]):,} solved'
    )
    panele = [
        ("Puzzles solved", "%", 1, proc),
        ("Rating on the Lichess puzzle scale", "", 25, rank),
    ]
    rysuj(wiersze, czas, panele, podpis, "Puzzle test history", svg)


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("dopisz", "wykres"):
        sys.exit(__doc__)
    {"dopisz": dopisz, "wykres": wykres}[sys.argv[1]](sys.argv[2:])
