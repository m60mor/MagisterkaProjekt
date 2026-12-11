"""Ruch z natężeń per klasa drogi (poj./h na jeden wlot) i opcjonalne manewry na skrzyżowaniach (bez Qt)."""
import os
import sys
import subprocess
import functools
import importlib.util
import xml.etree.ElementTree as ET

import numpy as np

from config import NET_FILE, DATA_DIR
from sumo_utils import parse_time_cell
import sumolib

CLASSES = ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service")


def _class_of(edge):
    return edge.getType().split(".")[-1].replace("_link", "")


@functools.lru_cache(maxsize=1)
def network():
    """(sieć, wloty z brzegu, wyloty na brzeg) dla samochodów."""
    net = sumolib.net.readNet(NET_FILE)
    edges = [e for e in net.getEdges() if e.allows("passenger")]
    entries = [e for e in edges if not any(i.allows("passenger") and i.getFromNode() != e.getToNode()
                                           for i in e.getFromNode().getIncoming())]
    exits = [e for e in edges if not any(o.allows("passenger") and o.getToNode() != e.getFromNode()
                                         for o in e.getToNode().getOutgoing())]
    return net, entries, exits


def _step(times):
    d = np.diff(sorted(set(times)))
    return int(d.min()) if len(d) else 900


class ClassProfile:
    """Wiersz z godziną t opisuje przedział [t, t+dt). Dziury w środku są interpolowane liniowo,
    a okno nie może wyjść poza zakres wspólny dla wszystkich klas wlotów sieci."""
    by_class = True
    STEP = 300

    def __init__(self, header, rows):
        names = [str(h or "").strip().lower() for h in header]
        data = {n: [] for n in names[1:] if n in CLASSES}
        times = []
        for row in rows:
            t = parse_time_cell(row[0])
            if t is None:
                continue
            times.append(t)
            for i, n in enumerate(names):
                cell = row[i] if i < len(row) else None
                if n in data and cell not in (None, ""):
                    v = float(str(cell).replace(",", "."))
                    if v < 0:
                        raise ValueError(f"Ujemne natężenie w kolumnie {n}.")
                    data[n].append((t, v))
        dt = _step(times)
        self.used = sorted({_class_of(e) for e in network()[1]})
        missing = [c for c in self.used if not data.get(c)]
        if missing:
            raise ValueError("Brak danych dla klas wlotów sieci: " + ", ".join(missing) + " (wpisz 0, aby pominąć).")
        self.curves, covered = {}, []
        for c in self.used:
            pts = sorted(data[c])
            self.curves[c] = (np.array([x for t, _ in pts for x in (t, t + dt - 1)], dtype=float),
                              np.array([v for _, v in pts for _ in (0, 1)], dtype=float))
            covered.append({k for t, _ in pts for k in range(t // self.STEP, (t + dt) // self.STEP)})
        self.first = max(min(s) for s in covered)
        self.last = min(max(s) for s in covered) + 1
        if self.last <= self.first:
            raise ValueError("Klasy dróg nie mają wspólnego zakresu godzin.")
        common = set.intersection(*covered)
        self.keys = [k for k in range(self.first, self.last) if k in common]
        self.missing = [k for k in range(self.first, self.last) if k not in common]
        self.counts = None          # {(od, do): {godzina_s: liczba}}
        self.counts_step = 900

    def rate(self, cls, t):
        xs, ys = self.curves[cls]
        return float(np.interp(t, xs, ys))

    def _runs(self, keys):
        runs = []
        for k in keys:
            if runs and k == runs[-1][1] + 1:
                runs[-1][1] = k
            else:
                runs.append([k, k])
        return runs

    def missing_runs(self):
        return [(a * self.STEP, (b + 1) * self.STEP, b - a + 1) for a, b in self._runs(self.missing)]

    def segments(self, interpolate):
        if interpolate:
            return [(self.first * self.STEP, self.last * self.STEP)]
        return [(a * self.STEP, (b + 1) * self.STEP) for a, b in self._runs(self.keys)]

    def window_ok(self, t0, t1, interpolate):
        if t1 <= t0:
            return False, "Koniec okna musi być późniejszy niż początek."
        if any(a <= t0 and t1 <= b for a, b in self.segments(interpolate)):
            return True, ""
        return False, "Okno wykracza poza dane albo obejmuje braki przy wyłączonym uzupełnianiu."

    def load_counts(self, header, rows):
        """Manewry: kolumny godzina, od, do, liczba (pojazdy w przedziale); od/do to identyfikatory odcinków."""
        names = [str(h or "").strip().lower() for h in header]
        try:
            ih, io, id_, il = (names.index(n) for n in ("godzina", "od", "do", "liczba"))
        except ValueError:
            raise ValueError("Plik skrzyżowań musi mieć kolumny: godzina, od, do, liczba.")
        net = network()[0]
        counts, times = {}, []
        for row in rows:
            if len(row) <= max(ih, io, id_, il) or parse_time_cell(row[ih]) is None or row[il] in (None, ""):
                continue
            t, a, b = parse_time_cell(row[ih]), str(row[io]).strip(), str(row[id_]).strip()
            if not (net.hasEdge(a) and net.hasEdge(b) and net.getEdge(b) in net.getEdge(a).getOutgoing()):
                raise ValueError(f"Manewr {a} → {b} nie istnieje w sieci.")
            slot = counts.setdefault((a, b), {})
            slot[t] = slot.get(t, 0.0) + float(str(row[il]).replace(",", "."))
            times.append(t)
        if not counts:
            raise ValueError("Plik skrzyżowań nie zawiera danych.")
        self.counts, self.counts_step = counts, _step(times)


def generate(profile, t0, t1, warmup, multiplier, log, seed, route_file, trips_file):
    net, entries, exits = network()
    rng = np.random.default_rng(seed)
    sim_end, offset = warmup + (t1 - t0), t0 - warmup

    @functools.lru_cache(maxsize=None)
    def path(a, b):
        p = net.getOptimalPath(net.getEdge(a), net.getEdge(b), vClass="passenger")[0]
        return tuple(e.getID() for e in p) if p else None

    od = {}   # wlot -> [(trasa, klasa celu)]
    for a in entries:
        od[a.getID()] = [(path(a.getID(), b.getID()), _class_of(b)) for b in exits
                         if b.getToNode() != a.getFromNode() and path(a.getID(), b.getID())]

    def row_at(t):
        """Godzina wiersza z manewrami obejmującego chwilę t (albo None)."""
        for h in hours:
            if h <= t < h + profile.counts_step:
                return h
        return None

    counts = profile.counts or {}
    hours = sorted({h for v in counts.values() for h in v})
    # przedziały po maks. 15 min, osobno dla rozgrzewki i okna
    cuts = sorted({0.0, float(warmup), float(sim_end), *np.arange(warmup, sim_end, 900.0).tolist(),
                   *np.arange(0.0, warmup, 900.0).tolist()})
    chunks = []
    for s0, s1 in zip(cuts[:-1], cuts[1:]):
        t_abs = max(offset + s0, t0)       # w rozgrzewce obowiązuje stan z początku okna
        chunks.append((s0, s1, t_abs, row_at(t_abs)))

    vehicles = []   # (wyjazd, trasa)
    base = os.path.splitext(trips_file)[0]
    os.makedirs(DATA_DIR, exist_ok=True)
    if any(h is not None for *_, h in chunks):
        cand = {r for routes in od.values() for r, _ in routes}
        for a, b in counts:
            heads = [path(e.getID(), a) for e in entries]
            tails = [path(b, x.getID()) for x in exits]
            cand.update(h + t for h in heads if h for t in tails if t and len(set(h + t)) == len(h + t))
        cand_file, turn_file, out_file = base + "_cand.rou.xml", base + "_turns.xml", base + "_sampled.rou.xml"
        with open(cand_file, "w") as f:
            f.write("<routes>\n" + "".join(f'<route id="c{i}" edges="{" ".join(r)}"/>\n'
                                            for i, r in enumerate(sorted(cand))) + "</routes>\n")
        with open(turn_file, "w") as f:
            f.write("<data>\n")
            for k, (s0, s1, _t, h) in enumerate(chunks):
                if h is None:
                    continue
                f.write(f'<interval id="i{k}" begin="{s0}" end="{s1}">\n')
                for (a, b), per_hour in counts.items():
                    if h in per_hour:
                        n = per_hour[h] * multiplier * (s1 - s0) / profile.counts_step
                        f.write(f'<edgeRelation from="{a}" to="{b}" count="{int(n + rng.random())}"/>\n')
                f.write("</interval>\n")
            f.write("</data>\n")
        cmd = [sys.executable, os.path.join(os.environ["SUMO_HOME"], "tools", "routeSampler.py"),
               "-r", cand_file, "--turn-files", turn_file, "-o", out_file, "--seed", str(seed)]
        if importlib.util.find_spec("scipy"):
            cmd += ["--optimize", "full"]
        else:
            log("UWAGA: brak pakietu scipy — manewry będą dopasowane mniej dokładnie.")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        root = ET.parse(out_file).getroot()
        named = {r.get("id"): r.get("edges") for r in root.findall("route")}
        for v in root.findall("vehicle"):
            inner = v.find("route")
            edges = inner.get("edges") if inner is not None else named[v.get("route")]
            vehicles.append((float(v.get("depart")), tuple(edges.split())))
    n_forced = len(vehicles)

    counted = {a for a, _ in counts}
    started = {}
    for depart, route in vehicles:
        k = next((i for i, c in enumerate(chunks) if c[0] <= depart < c[1]), len(chunks) - 1)
        started[k, route[0]] = started.get((k, route[0]), 0) + 1
    for k, (s0, s1, t_abs, h) in enumerate(chunks):
        t_mid = t_abs if offset + s0 < t0 else t_abs + (s1 - s0) / 2
        for a in entries:
            aid = a.getID()
            n = rng.poisson(profile.rate(_class_of(a), t_mid) * multiplier * (s1 - s0) / 3600.0)
            n -= started.get((k, aid), 0)      # pojazdy z manewrów liczą się do natężenia wlotu
            # w godzinach z pomiarem pozostały ruch omija zmierzone wloty skrzyżowań, żeby nie zawyżać liczb
            routes = [(r, c) for r, c in od[aid] if h is None or not counted.intersection(r)]
            weights = np.array([profile.rate(c, t_mid) if c in profile.curves else 0.0 for _, c in routes])
            if n <= 0 or weights.sum() <= 0:
                continue
            for i, depart in zip(rng.choice(len(routes), size=n, p=weights / weights.sum()),
                                 rng.uniform(s0, s1, size=n)):
                vehicles.append((float(depart), routes[i][0]))

    vehicles.sort()
    os.makedirs(os.path.dirname(os.path.abspath(route_file)), exist_ok=True)
    with open(route_file, "w") as f:
        f.write("<routes>\n" + "".join(f'<vehicle id="veh{i}" depart="{d:.2f}"><route edges="{" ".join(r)}"/></vehicle>\n'
                                       for i, (d, r) in enumerate(vehicles)) + "</routes>\n")
    log(f"Ruch według klas dróg: {len(vehicles)} pojazdów, w tym {n_forced} z manewrów na skrzyżowaniach "
        f"(ziarno {seed}).")
    return {"route_file": route_file, "end_time": float(sim_end), "measure_from": float(warmup),
            "clock_offset": float(offset), "preview_end": float(min(sim_end, warmup + 900))}
