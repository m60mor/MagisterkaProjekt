"""Raport tekstowy z optymalizacji: ustawienia, statystyki iteracji i wynik końcowy (bez Qt)."""
import os


def _num(x):
    return "-" if x is None else f"{x:.0f}"


def format_duration(seconds):
    """Czas w czytelnej postaci: 12.3 s, 2 min 05 s, 1 h 02 min 03 s."""
    if seconds is None:
        return "-"
    seconds = max(float(seconds), 0.0)
    if seconds < 59.95:
        return f"{seconds:.1f} s"
    total = int(round(seconds))
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    return f"{h} h {m:02d} min {s:02d} s" if h else f"{m} min {s:02d} s"


def format_iteration_table(rows):
    """rows: lista słowników z kluczami it, best, change (w %), min, mean, max, better, n.
    Zwraca tabelę tekstową; wartości min/śr./maks oznaczają oceny wszystkich kandydatów w danej iteracji."""
    with_time = any(r.get("dt") is not None for r in rows)
    head = ["Iteracja", "Najlepszy wynik", "Zmiana wzgl. bazowego", "Min", "Średnia", "Maks", "Lepszych od bazowego"]
    if with_time:
        head += ["Czas iteracji", "Czas narastająco"]
    body = []
    for r in rows:
        better = "-" if not r.get("n") else f"{r['better']}/{r['n']}"
        body.append([str(r["it"]), _num(r["best"]), f"{r['change']:+.1f}%",
                     _num(r.get("min")), _num(r.get("mean")), _num(r.get("max")), better]
                    + ([format_duration(r.get("dt")), format_duration(r.get("elapsed"))] if with_time else []))
    widths = [max([len(h)] + [len(row[i]) for row in body]) for i, h in enumerate(head)]
    line = lambda cells: "  ".join(c.rjust(w) for c, w in zip(cells, widths))
    return "\n".join([line(head), "  ".join("-" * w for w in widths)] + [line(row) for row in body])


def _pairs(pairs):
    width = max((len(k) for k, _ in pairs), default=0)
    return [f"{k.ljust(width)} : {v}" for k, v in pairs]


def build_report(title, settings, baseline, rows, notes, results, extras=None, extras_title="",
                 baseline_label="Wynik bazowy (punkt odniesienia, iteracja 0)", timings=None):
    """Składa raport. settings i results to listy par (nazwa, wartość); notes to dodatkowe linie
    pod tabelą iteracji; extras to opcjonalna lista linii z własnym nagłówkiem."""
    out = [title, "=" * len(title), "", "Ustawienia", "----------"] + _pairs(settings)
    out += ["", f"{baseline_label}: {baseline:.0f}", "", "Statystyki iteracji", "-------------------"]
    out += [format_iteration_table(rows) if rows else "(brak iteracji)"]
    out += [""] + [f"* {n}" for n in notes]
    if extras:
        out += ["", extras_title, "-" * len(extras_title)] + list(extras)
    out += ["", "Wynik końcowy", "-------------"] + _pairs(results)
    if timings:
        out += ["", "Czas działania", "--------------"] + _pairs(timings)
    return "\n".join(out) + "\n"


def write_text_report(path, text):
    """Zapisuje raport (przez plik tymczasowy, żeby nie zostawić uciętego pliku)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)