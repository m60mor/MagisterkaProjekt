"""Natężenie ruchu z Excela/CSV, okno godzin i generowanie tras (bez Qt)."""
import os
import re
import sys
import math

import numpy as np

from config import (NET_FILE, OD_POOL_FILE, WINDOW_ROUTE_FILE, TEMP_TRIPS_FILE, DATA_DIR)
from sumo_utils import format_time_of_day, parse_time_cell
import class_demand
from class_demand import ClassProfile, CLASSES

import sumolib


def parse_number(cell):
    if cell is None or isinstance(cell, bool):
        return None
    if isinstance(cell, (int, float)):
        v = float(cell)
    elif isinstance(cell, str):
        try:
            v = float(cell.strip().replace(" ", "").replace(",", "."))
        except ValueError:
            return None
    else:
        return None
    return v if (math.isfinite(v) and v >= 0) else None


def read_rows(path):
    """Wszystkie wiersze pliku .xlsx/.xlsm/.csv."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        try:
            return [list(r) for r in wb.active.iter_rows(values_only=True)]
        finally:
            wb.close()
    if ext == ".csv":
        import csv
        with open(path, newline="", encoding="utf-8-sig") as f:
            first = f.readline()
            f.seek(0)
            delimiter = max(";\t,", key=first.count)
            return list(csv.reader(f, delimiter=delimiter))
    raise ValueError("Obsługiwane formaty: .xlsx, .xlsm, .csv (starszy .xls zapisz jako .xlsx).")


def load_profile(path):
    """Plik z kolumnami nazwanymi jak klasy dróg -> ClassProfile, inaczej dawny format (godzina, natężenie)."""
    rows = read_rows(path)
    if rows and any(str(c or "").strip().lower() in CLASSES for c in rows[0][1:]):
        return ClassProfile(rows[0], rows[1:])
    return DemandProfile(load_demand_file(path))


def load_demand_file(path):
    """Wczytuje punkty (sekundy od północy, natężenie) z pliku .xlsx/.xlsm/.csv (kolumna A: godzina, B: natężenie).
    Wiersze, których nie da się odczytać (np. nagłówek), są pomijane."""
    rows = [(r[0], r[1]) for r in read_rows(path) if len(r) >= 2]
    points = []
    for t_cell, v_cell in rows:
        t, v = parse_time_cell(t_cell), parse_number(v_cell)
        if t is not None and v is not None:
            points.append((t, v))
    if not points:
        raise ValueError("Nie znaleziono danych. Oczekiwane: kolumna A — godzina, kolumna B — natężenie [poj./h].")
    return points


class DemandProfile:
    """Natężenie ruchu [poj./h] w siatce 5-minutowej. Braki w środku są uzupełniane liniowo (jeśli włączono),
    a godziny przed pierwszym i po ostatnim punkcie są niedostępne."""
    STEP = 300  # s

    def __init__(self, points):
        slots = {}
        for t, v in points:
            slots.setdefault(int(round(t / self.STEP)), []).append(v)
        self.values = {k: float(np.mean(v)) for k, v in slots.items()}
        self.keys = sorted(self.values)
        self.first, self.last = self.keys[0], self.keys[-1]
        self.missing = [k for k in range(self.first, self.last + 1) if k not in self.values]
        self._xs = np.array(self.keys, dtype=float)
        self._ys = np.array([self.values[k] for k in self.keys], dtype=float)

    def rate(self, t):
        """Natężenie w chwili t (s od północy), interpolacja liniowa między znanymi punktami."""
        return float(np.interp(t / self.STEP, self._xs, self._ys))

    def missing_runs(self):
        """Ciągłe przedziały brakujących punktów jako [(od_s, do_s, liczba_punktów)]."""
        runs, start, prev = [], None, None
        for k in self.missing:
            if start is None:
                start = prev = k
            elif k == prev + 1:
                prev = k
            else:
                runs.append((start * self.STEP, prev * self.STEP, prev - start + 1))
                start = prev = k
        if start is not None:
            runs.append((start * self.STEP, prev * self.STEP, prev - start + 1))
        return runs

    def segments(self, interpolate):
        """Zakresy (od_s, do_s), w których wolno wybrać okno."""
        if interpolate:
            return [(self.first * self.STEP, self.last * self.STEP)]
        segs, start, prev = [], None, None
        for k in self.keys:
            if start is None:
                start = prev = k
            elif k == prev + 1:
                prev = k
            else:
                segs.append((start * self.STEP, prev * self.STEP))
                start = prev = k
        segs.append((start * self.STEP, prev * self.STEP))
        return segs

    def window_ok(self, t0, t1, interpolate):
        if t1 <= t0:
            return False, "Koniec okna musi być późniejszy niż początek."
        if t0 < self.first * self.STEP or t1 > self.last * self.STEP:
            return False, "Okno wykracza poza zakres danych (brak danych na początku lub końcu)."
        for a, b in self.segments(interpolate):
            if a <= t0 and t1 <= b:
                return True, ""
        return False, "Okno obejmuje brakujące punkty, a uzupełnianie braków jest wyłączone."


def load_od_pool(log):
    """Pula par start-cel (zapisywana w pliku i używana ponownie, dopóki sieć się nie zmieni)."""
    import subprocess
    fresh = (os.path.exists(OD_POOL_FILE)
             and os.path.getmtime(OD_POOL_FILE) >= os.path.getmtime(NET_FILE))
    if not fresh:
        os.makedirs(DATA_DIR, exist_ok=True)
        log("Generuję pulę par start-cel (O-D)...")
        random_trips = os.path.join(os.environ["SUMO_HOME"], "tools", "randomTrips.py")
        subprocess.run([
            sys.executable, random_trips,
            "-n", NET_FILE, "-e", "500", "--period", "0.05",
            "--min-distance", "300", "--fringe-factor", "10", "--fringe-threshold", "10",
            "-o", OD_POOL_FILE,
        ], check=True)
    with open(OD_POOL_FILE) as f:
        content = f.read()
    pool = re.findall(r'<trip id="([^"]+)"[^>]*from="([^"]+)"[^>]*to="([^"]+)"[^>]*/>', content)
    if not pool:
        raise RuntimeError("Nie udało się wygenerować puli O-D.")
    return pool


def generate_window_routes(profile, t0, t1, warmup, multiplier, log, seed=42,
                           route_file=None, trips_file=None):
    """Trasy dla okna [t0, t1] (s od północy): pojazdy pojawiają się według profilu natężenia (proces Poissona).
    Czas symulacji s = t - (t0 - warmup); w czasie rozgrzewki natężenie jest stałe i równe natężeniu z początku okna.
    Zwraca opis scenariusza dla run_simulation / replay_simulation."""
    import subprocess
    route_file = route_file or WINDOW_ROUTE_FILE
    trips_file = trips_file or TEMP_TRIPS_FILE
    if getattr(profile, "by_class", False):
        return class_demand.generate(profile, t0, t1, warmup, multiplier, log, seed, route_file, trips_file)
    od_pool = load_od_pool(log)
    sim_end = warmup + (t1 - t0)
    offset = t0 - warmup
    hold_rate = profile.rate(t0) * multiplier

    rng = np.random.default_rng(seed)   # to samo ziarno: wszyscy kandydaci widzą ten sam ruch
    trips = []
    s = 0.0
    while s < sim_end:
        width = min(60.0, sim_end - s)
        t_abs = offset + s + width / 2.0
        rate = hold_rate if t_abs < t0 else profile.rate(min(t_abs, t1)) * multiplier
        n = rng.poisson(rate * width / 3600.0)
        for depart in rng.uniform(s, s + width, size=n):
            _, from_edge, to_edge = od_pool[rng.integers(len(od_pool))]
            trips.append((float(depart), from_edge, to_edge))
        s += 60.0
    trips.sort()

    os.makedirs(os.path.dirname(os.path.abspath(trips_file)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(route_file)), exist_ok=True)
    with open(trips_file, "w") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<routes>\n')
        for i, (depart, from_edge, to_edge) in enumerate(trips):
            f.write(f'    <trip id="veh{i}" depart="{depart:.2f}" from="{from_edge}" to="{to_edge}"/>\n')
        f.write('</routes>\n')

    log(f"Okno {format_time_of_day(t0)}–{format_time_of_day(t1)}: {len(trips)} pojazdów "
        f"(średnio {len(trips) / (sim_end / 3600.0):.0f} poj./h), ziarno ruchu {seed}, wyznaczam trasy...")
    subprocess.run([
        sumolib.checkBinary("duarouter"), "-n", NET_FILE, "--route-files", trips_file,
        "-o", route_file, "--no-step-log", "--ignore-errors", "--remove-loops",
    ], check=True)

    return {
        "route_file": route_file,
        "end_time": float(sim_end),
        "measure_from": float(warmup),
        "clock_offset": float(offset),
        "preview_end": float(min(sim_end, warmup + 900)),
    }


def generate_window_scenarios(profile, t0, t1, warmup, multiplier, log, seeds):
    """Osobny plik tras dla każdego ziarna ruchu.
    Zwraca opis scenariusza jak generate_window_routes, z dodatkowymi polami:
    route_files (lista plików, po jednym na ziarno) i seeds. Pole route_file to pierwszy z plików."""
    seeds = list(seeds) or [42]
    scenarios = []
    for seed in seeds:
        scenarios.append(generate_window_routes(
            profile, t0, t1, warmup, multiplier, log, seed=seed,
            route_file=WINDOW_ROUTE_FILE.replace(".rou.xml", f"_s{seed}.rou.xml"),
            trips_file=TEMP_TRIPS_FILE.replace(".trips.xml", f"_s{seed}.trips.xml")))
    out = dict(scenarios[0])
    out["route_files"] = [s["route_file"] for s in scenarios]
    out["seeds"] = seeds
    return out