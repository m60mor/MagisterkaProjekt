"""Helpery SUMO / sygnalizacji świetlnej (przyjmują jawne połączenie `conn`) oraz funkcje czasu."""
import os
import re
import json
import time
import datetime

import numpy as np

import config  # musi być przed traci/sumolib (ustawia sys.path z SUMO_HOME)
from config import NET_FILE, ACT_PROGRAM_ID

import traci
import sumolib


# ============================================================
# --- Czas ---
# ============================================================

def format_time_of_day(seconds):
    h = int(seconds // 3600) % 24
    m = int((seconds % 3600) // 60)
    return f"{h:02d}:{m:02d}"


def run_stamp():
    """Znacznik czasu do nazw plików, np. 2026-11-08_14-30-12 (jeden na uruchomienie)."""
    return datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def parse_time_cell(cell):
    """Komórka z godziną -> sekundy od północy (albo None).
    Obsługuje: czas z Excela, tekst 'GG:MM[:SS]' oraz liczby (0-1 = ułamek doby jak w Excelu, 1-24 = godziny)."""
    if cell is None or isinstance(cell, bool):
        return None
    if isinstance(cell, datetime.datetime):
        return cell.hour * 3600 + cell.minute * 60 + cell.second
    if isinstance(cell, datetime.time):
        return cell.hour * 3600 + cell.minute * 60 + cell.second
    if isinstance(cell, (int, float)):
        v = float(cell)
        if 0 <= v < 1:
            return int(round(v * 86400))
        if 1 <= v <= 24:
            return int(round(v * 3600))
        return None
    if isinstance(cell, str):
        s = cell.strip()
        m = re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", s)
        if m:
            h, mi, se = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
            return h * 3600 + mi * 60 + se if (h <= 24 and mi < 60 and se < 60) else None
        try:
            return parse_time_cell(float(s.replace(",", ".")))
        except ValueError:
            return None
    return None


# ============================================================
# --- Fazy sygnalizacji ---
# ============================================================

def is_yellow_phase(state):
    return "y" in state.lower()


def classify_phase(state):
    s = state.lower()
    if "g" in s:
        return "green"
    if s.count("r") == len(s):
        return "red"
    return "mixed"


def is_actuatable_phase(state):
    """Faza zielona (z jakimś zielonym, bez żółtego) może być przedłużana/skracana przez detektory."""
    low = state.lower()
    return "g" in low and "y" not in low


def static_car_relevant_tls(net):
    """Sygnalizacje sterujące ruchem samochodowym — wyznaczone z pliku sieci (bez TraCI)."""
    ids = []
    tls_list = net.getTrafficLights() if hasattr(net, "getTrafficLights") else net.getTLSs()
    for tls in tls_list:
        edge_types = {e.getType() for e in tls.getEdges()}
        if any(not t.startswith("railway") for t in edge_types):
            ids.append(tls.getID())
    return ids


# ============================================================
# --- Układ wektora strojonych faz ---
# ============================================================

def build_tls_layout(tls_ids, log, conn, min_tunable=0.0):
    layout = {}
    offset = 0
    for tls_id in tls_ids:
        program = conn.trafficlight.getAllProgramLogics(tls_id)[0]
        # w programach akomodacyjnych (actuated itp.) o czasie decyduje minDur/maxDur, więc zmiana
        # `duration` nic by nie dała — takie sygnalizacje pomijamy
        is_static = getattr(program, "type", 0) in (0, "0", "static")
        tunable_indices = [i for i, ph in enumerate(program.phases)
                           if is_static and is_actuatable_phase(ph.state) and ph.duration >= min_tunable]
        layout[tls_id] = (offset, tunable_indices)
        offset += len(tunable_indices)
        if not is_static:
            log(f"{tls_id}: program typu {program.type} (nie stałoczasowy) — pomijam w optymalizacji")
        log(f"Phases for {tls_id}:")
        for i, phase in enumerate(program.phases):
            tag = "" if i in tunable_indices else " (stała)"
            log(f"  [{i}] state={phase.state} duration={phase.duration}{tag}")
    return layout, offset


def build_baseline_vector(layout, tls_ids, conn):
    dims = sum(len(indices) for _, indices in layout.values())
    baseline = np.zeros(dims)
    for tls_id in tls_ids:
        program = conn.trafficlight.getAllProgramLogics(tls_id)[0]
        start, tunable_indices = layout[tls_id]
        for offset, idx in enumerate(tunable_indices):
            baseline[start + offset] = program.phases[idx].duration
    return baseline


def apply_durations(layout, phase_durations, conn):
    for tls_id, (start, tunable_indices) in layout.items():
        if not tunable_indices:
            continue     # np. sygnalizacja akomodacyjna: nie ruszamy jej programu
        durations = phase_durations[start:start + len(tunable_indices)]
        program = conn.trafficlight.getAllProgramLogics(tls_id)[0]
        for idx, dur in zip(tunable_indices, durations):
            program.phases[idx].duration = round(float(dur), 1)
        conn.trafficlight.setProgramLogic(tls_id, program)


def apply_cycle_shifts(conn, shifts):
    """Ustawia, w której sekundzie swojego cyklu jest każda sygnalizacja w chwili wywołania
    (wołać przed pierwszym krokiem symulacji i po ustawieniu czasów faz). shifts: {sygnalizacja: sekundy}.
    Zwraca listę sygnalizacji, dla których weryfikacja ustawienia się nie powiodła."""
    problems = []
    now = conn.simulation.getTime()
    for tid, shift in shifts.items():
        program = conn.trafficlight.getAllProgramLogics(tid)[0]
        if getattr(program, "type", 0) not in (0, "0", "static"):
            continue
        durs = [float(ph.duration) for ph in program.phases]
        cycle = sum(durs)
        if cycle <= 0:
            continue
        s = float(shift) % cycle
        acc = 0.0
        idx, remaining = len(durs) - 1, durs[-1]
        for i, d in enumerate(durs):
            if s < acc + d:
                idx, remaining = i, acc + d - s
                break
            acc += d
        conn.trafficlight.setPhase(tid, idx)
        conn.trafficlight.setPhaseDuration(tid, remaining)
        if (conn.trafficlight.getPhase(tid) != idx
                or abs(conn.trafficlight.getNextSwitch(tid) - now - remaining) > 0.6):
            problems.append(tid)
    return problems


def read_program_snapshot(conn, tls_ids):
    """Stany i czasy wszystkich faz (pierwszego programu) podanych sygnalizacji."""
    states, durations = {}, {}
    for tid in tls_ids:
        prog = conn.trafficlight.getAllProgramLogics(tid)[0]
        states[tid] = [ph.state for ph in prog.phases]
        durations[tid] = [float(ph.duration) for ph in prog.phases]
    return states, durations


def vector_to_durations(layout, vector, base_durations):
    """Wektor czasów strojonych faz -> czasy wszystkich faz każdej sygnalizacji
    (fazy niestrojone zostają takie jak w base_durations)."""
    out = {tid: list(d) for tid, d in base_durations.items()}
    for tid, (start, idxs) in layout.items():
        for k, idx in enumerate(idxs):
            out[tid][idx] = round(float(vector[start + k]), 1)
    return out


# ============================================================
# --- Uruchamianie SUMO ---
# ============================================================

def _start_sumo_fast(cmd, label, timeout=120.0):
    """Uruchamia SUMO i łączy się z nim pętlą sprawdzającą co 20 ms. Standardowe traci.start czeka po
    każdej nieudanej próbie stałą 1 s (i wypisuje „Retrying in 1 seconds”), a SUMO nigdy nie jest gotowe
    przy pierwszej próbie, więc każda symulacja traciła co najmniej sekundę."""
    import socket
    import subprocess
    from traci import connection as traci_connection
    port = sumolib.miscutils.getFreeSocketPort()
    proc = subprocess.Popen(list(cmd) + ["--remote-port", str(port)])
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                return traci_connection.Connection("localhost", port, proc, None, True, label)
            except socket.error:
                if proc.poll() is not None:
                    raise RuntimeError(f"SUMO zakończył pracę przed połączeniem (kod {proc.returncode})")
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.02)
    except BaseException:
        if proc.poll() is None:
            proc.kill()
        raise


def start_sumo(cmd, prefix, attempts=4):
    """Uruchamia SUMO z unikalną etykietą połączenia (bez kolizji 'already active').
    Używa szybkiego łączenia; gdyby wersja TraCI miała inny interfejs, wraca do traci.start."""
    last_error = None
    for attempt in range(attempts):
        label = f"{prefix}_{os.getpid()}_{time.time_ns()}"
        try:
            try:
                return _start_sumo_fast(cmd, label)
            except (TypeError, AttributeError, ImportError):
                traci.start(cmd, port=sumolib.miscutils.getFreeSocketPort(), label=label)
                return traci.getConnection(label)
        except Exception as e:
            last_error = e
            time.sleep(0.3 * (attempt + 1))
    raise RuntimeError(f"nie udało się uruchomić SUMO po {attempts} próbach: {last_error}")


def close_conn(conn):
    try:
        conn.close()
    except Exception:
        pass


# ============================================================
# --- Zapis ustawień ---
# ============================================================

def write_tls_settings(layout, phase_durations, out_dir, log, route_file, meta=None):
    os.makedirs(out_dir, exist_ok=True)
    conn = start_sumo(["sumo", "-n", NET_FILE, "-r", route_file, "--no-step-log"], "settings")
    try:
        for tls_id, (start, tunable_indices) in layout.items():
            program = conn.trafficlight.getAllProgramLogics(tls_id)[0]
            durations = phase_durations[start:start + len(tunable_indices)]
            applied = dict(zip(tunable_indices, durations))
            phases_out = []
            for i, phase in enumerate(program.phases):
                duration = applied.get(i, phase.duration)
                phases_out.append({
                    "index": i, "state": phase.state,
                    "duration": round(float(duration), 1),
                    "yellow_fixed": is_yellow_phase(phase.state),
                })
            path = os.path.join(out_dir, f"{tls_id}.json")
            with open(path, "w") as f:
                data = {"tls_id": tls_id, "phases": phases_out}
                if meta:
                    data["scenario"] = meta
                json.dump(data, f, indent=2)
            log(f"Wrote settings for {tls_id} -> {path}")
    finally:
        close_conn(conn)


def write_actuated_from_programs(programs, path, params, log=None):
    """Zapisuje plik additional z programem 'actuated' dla każdej sygnalizacji.
    programs: {sygnalizacja: [(stan, czas), ...]} — fazy i stany kopiowane z istniejącego programu;
    fazy zielone dostają zakres minDur-maxDur. params: jeden słownik dla wszystkich sygnalizacji
    albo {sygnalizacja: słownik}."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lines = ["<additional>"]
    for tid, phases in programs.items():
        p_ = params if "max_gap" in params else params[tid]
        lines.append(f'    <tlLogic id="{tid}" type="actuated" programID="{ACT_PROGRAM_ID}" offset="0">')
        lines.append(f'        <param key="max-gap" value="{p_["max_gap"]}"/>')
        lines.append(f'        <param key="detector-gap" value="{p_["detector_gap"]}"/>')
        lines.append(f'        <param key="passing-time" value="{p_["passing_time"]}"/>')
        n_act = 0
        for state, duration in phases:
            d = float(duration)
            if is_actuatable_phase(state):
                mn = min(d, max(p_["floor"], p_["min_pct"] / 100.0 * d))
                mx = max(d, p_["max_pct"] / 100.0 * d)
                lines.append(f'        <phase duration="{d:.1f}" minDur="{mn:.1f}" maxDur="{mx:.1f}" state="{state}"/>')
                n_act += 1
            else:
                lines.append(f'        <phase duration="{d:.1f}" state="{state}"/>')
        lines.append("    </tlLogic>")
        if log:
            log(f"  {tid}: {n_act} faz akomodacyjnych z {len(phases)}")
    lines.append("</additional>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_actuated_additional(tls_ids, conn, path, params, log):
    """Zapisuje plik additional z programem 'actuated' dla każdej sygnalizacji.
    Fazy i stany są kopiowane z istniejącego programu; fazy zielone dostają zakres minDur-maxDur."""
    programs = {}
    for tid in tls_ids:
        prog = conn.trafficlight.getAllProgramLogics(tid)[0]
        programs[tid] = [(ph.state, float(ph.duration)) for ph in prog.phases]
    write_actuated_from_programs(programs, path, params, log)