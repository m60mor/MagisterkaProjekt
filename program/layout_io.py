"""Układy świateł: zapis do pliku, wczytywanie i stosowanie w SUMO."""
import os
import json

from config import LAYOUT_FORMAT
from sumo_utils import format_time_of_day, parse_time_cell


def save_layout_file(path, mode, window_label, states, intervals, source, changes=None, meta=None, offsets=None):
    """Zapisuje układ świateł. intervals: [(od_s, do_s, {sygnalizacja: [czasy wszystkich faz]})],
    czasy w sekundach od północy (None = cała doba). Jeden plik może opisywać wiele przedziałów."""
    def fmt(x):
        return None if x is None else format_time_of_day(x)
    data = {
        "format": LAYOUT_FORMAT, "version": 1, "mode": mode, "window": window_label, "source": source,
        "tls": {tid: {"states": st} for tid, st in states.items()},
        "layouts": [{"from": fmt(a), "to": fmt(b), "durations": d} for a, b, d in intervals],
    }
    if meta:
        data["scenario"] = meta
    if offsets:
        # w której sekundzie cyklu jest każda sygnalizacja w chwili startu symulacji
        data["offsets_s"] = {tid: round(float(v), 1) for tid, v in offsets.items()}
    if changes:
        data["changes"] = [{"time": fmt(t), "time_s": round(float(t), 1), "durations": d} for t, d in changes]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


class LayoutPlan:
    """Układ świateł wczytany z pliku: przedziały czasu z czasami wszystkich faz każdej sygnalizacji.
    Przedział bez godzin (from = None) obowiązuje przez cały czas."""

    def __init__(self, intervals, states, source="", offsets=None):
        self.intervals = sorted(intervals, key=lambda iv: -1 if iv[0] is None else iv[0])
        self.states = states
        self.source = source
        self.offsets = dict(offsets or {})     # {sygnalizacja: przesunięcie cyklu w s} (opcjonalne)

    def tls_ids(self):
        ids = set()
        for _a, _b, d in self.intervals:
            ids.update(d)
        return sorted(ids)

    def is_static(self):
        return len(self.intervals) == 1 and self.intervals[0][0] is None

    def at(self, t):
        """Układ obowiązujący w chwili t (s od północy); poza zakresem — najbliższy przedział."""
        chosen = self.intervals[0]
        for iv in self.intervals:
            if iv[0] is None or iv[0] <= t:
                chosen = iv
        return chosen[2]

    def covers(self, t0, t1):
        if self.is_static():
            return True
        ends = [iv[1] for iv in self.intervals if iv[1] is not None]
        return self.intervals[0][0] <= t0 and bool(ends) and t1 <= max(ends)

    def changes_between(self, t0, t1):
        return [(iv[0], iv[2]) for iv in self.intervals if iv[0] is not None and t0 < iv[0] < t1]

    def describe(self):
        n = len(self.tls_ids())
        if self.is_static():
            text = f"{self.source}: jeden układ dla {n} sygnalizacji"
        else:
            ends = [iv[1] for iv in self.intervals if iv[1] is not None]
            text = (f"{self.source}: {len(self.intervals)} przedziałów "
                    f"{format_time_of_day(self.intervals[0][0])}–{format_time_of_day(max(ends) if ends else self.intervals[-1][0])}, "
                    f"{n} sygnalizacji")
        if self.offsets:
            text += f"; przesunięcia cykli: {len(self.offsets)} sygnalizacji"
        return text


def _clean_durations(raw, where):
    out = {}
    for tid, lst in raw.items():
        try:
            vals = [float(x) for x in lst]
        except (TypeError, ValueError):
            raise ValueError(f"{where}: czasy faz sygnalizacji {tid} muszą być liczbami")
        if not vals or any(v < 0 for v in vals):
            raise ValueError(f"{where}: sygnalizacja {tid} ma pustą listę faz albo ujemne czasy")
        out[str(tid)] = vals
    return out


def load_layout_files(paths):
    """Wczytuje układ świateł: jeden plik wspólny (z tej aplikacji) albo kilka plików pojedynczych sygnalizacji."""
    combined, singles = None, {}
    for path in paths:
        name = os.path.basename(path)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ValueError(f"{name}: to nie jest poprawny plik JSON z układem świateł.")
        if isinstance(data, dict) and data.get("format") == LAYOUT_FORMAT:
            if combined is not None or singles:
                raise ValueError("Wybierz jeden plik z całym układem albo kilka plików pojedynczych sygnalizacji, nie oba rodzaje naraz.")
            combined = (name, data)
        elif isinstance(data, dict) and "tls_id" in data and "phases" in data:
            if combined is not None:
                raise ValueError("Wybierz jeden plik z całym układem albo kilka plików pojedynczych sygnalizacji, nie oba rodzaje naraz.")
            tid = str(data["tls_id"])
            if tid in singles:
                raise ValueError(f"Sygnalizacja {tid} występuje w dwóch plikach ({singles[tid][0]} i {name}). "
                                 "Wybierz pliki z jednego uruchomienia.")
            singles[tid] = (name, data)
        else:
            raise ValueError(f"{name}: nieznany format pliku z układem świateł.")

    if combined is not None:
        name, data = combined
        states = {tid: list(v.get("states", [])) for tid, v in data.get("tls", {}).items() if v.get("states")}
        intervals = []
        for k, lay in enumerate(data.get("layouts", [])):
            a = parse_time_cell(lay["from"]) if lay.get("from") else None
            b = parse_time_cell(lay["to"]) if lay.get("to") else None
            if (lay.get("from") and a is None) or (lay.get("to") and b is None):
                raise ValueError(f"{name}: niepoprawna godzina w przedziale {k + 1}")
            intervals.append((a, b, _clean_durations(lay.get("durations", {}), f"{name}, przedział {k + 1}")))
        if not intervals:
            raise ValueError(f"{name}: plik nie zawiera żadnego układu.")
        if any(iv[0] is None for iv in intervals) and len(intervals) > 1:
            raise ValueError(f"{name}: przedziały bez godzin nie mogą współistnieć z przedziałami z godzinami.")
        offsets = {}
        for tid, v in (data.get("offsets_s") or {}).items():
            try:
                offsets[str(tid)] = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"{name}: niepoprawne przesunięcie cyklu sygnalizacji {tid}")
        return LayoutPlan(intervals, states, name, offsets)

    durations, states = {}, {}
    for tid, (name, data) in singles.items():
        phases = data["phases"]
        durations[tid] = [ph["duration"] for ph in phases]
        states[tid] = [ph["state"] for ph in phases if "state" in ph]
    durations = _clean_durations(durations, "pliki sygnalizacji")
    states = {t: st for t, st in states.items() if len(st) == len(durations[t])}
    source = f"{len(singles)} plików sygnalizacji"
    return LayoutPlan([(None, None, durations)], states, source)


def _peek_kind(path):
    """'combined' (plik z całym układem), 'single' (plik jednej sygnalizacji) albo None."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if isinstance(data, dict) and data.get("format") == LAYOUT_FORMAT:
        return "combined"
    if isinstance(data, dict) and "tls_id" in data and "phases" in data:
        return "single"
    return None


def collect_layout_paths(folder):
    """Wybiera pliki z układem świateł z folderu (bez podfolderów).
    Jeśli jest dokładnie jeden plik z całym układem (uklad_*.json), używa go;
    w przeciwnym razie bierze wszystkie pliki pojedynczych sygnalizacji."""
    combined, singles = [], []
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith(".json"):
            continue
        path = os.path.join(folder, name)
        kind = _peek_kind(path)
        if kind == "combined":
            combined.append(path)
        elif kind == "single":
            singles.append(path)
    if len(combined) == 1:
        return combined
    if len(combined) > 1:
        raise ValueError("Folder zawiera kilka plików z całym układem — wskaż konkretny plik zamiast folderu.")
    if singles:
        return singles
    raise ValueError("W tym folderze nie ma plików .json z układem świateł "
                     "(sprawdź, czy wybrałeś folder uruchomienia, a nie folder nadrzędny).")


def apply_plan(conn, plan_durations):
    """Ustawia czasy WSZYSTKICH faz programów stałoczasowych według układu z pliku."""
    for tid, durs in plan_durations.items():
        program = conn.trafficlight.getAllProgramLogics(tid)[0]
        if getattr(program, "type", 0) not in (0, "0", "static"):
            continue
        for i, d in enumerate(durs[:len(program.phases)]):
            program.phases[i].duration = round(float(d), 1)
        conn.trafficlight.setProgramLogic(tid, program)


def check_plan_against_net(plan, net_states, tls_ids):
    """Porównuje plik z siecią. Zwraca (sygnalizacje do użycia, błędy, ostrzeżenia)."""
    errors, warnings, usable = [], [], set()
    in_plan = plan.tls_ids()
    for tid in in_plan:
        if tid not in net_states:
            warnings.append(f"sygnalizacja {tid} z pliku nie występuje w sieci (albo nie steruje ruchem samochodowym) — pomijam")
            continue
        n_net = len(net_states[tid])
        bad = False
        for _a, _b, d in plan.intervals:
            if tid in d and len(d[tid]) != n_net:
                errors.append(f"{tid}: w pliku {len(d[tid])} faz, w sieci {n_net}")
                bad = True
                break
        st = plan.states.get(tid)
        if not bad and st is not None and list(st) != list(net_states[tid]):
            errors.append(f"{tid}: stany faz w pliku różnią się od sieci (inna struktura sygnalizacji)")
            bad = True
        if not bad:
            usable.add(tid)
    missing = [t for t in tls_ids if t not in in_plan]
    if missing:
        warnings.append(f"w pliku nie ma {len(missing)} sygnalizacji z sieci ({', '.join(missing[:4])}"
                        f"{' …' if len(missing) > 4 else ''}) — zostają ich programy z sieci")
    if not usable and not errors:
        errors.append("żadna sygnalizacja z pliku nie pasuje do sieci")
    return usable, errors, warnings


def build_run_plan(plan, usable, t0, t1, clock_offset):
    """Układ na początku okna (base) i zmiany w trakcie okna jako [(czas symulacji, układ)]."""
    def keep(d):
        return {tid: d[tid] for tid in usable if tid in d}
    base = keep(plan.at(t0))
    schedule = [(a - clock_offset, keep(d)) for a, d in plan.changes_between(t0, t1)]
    return base, sorted(schedule, key=lambda x: x[0])