"""Subskrypcje TraCI, klatki podglądu, tempo oraz skończone przebiegi symulacji (bez Qt)."""
import time

import numpy as np

from config import NET_FILE
from sumo_utils import start_sumo, close_conn, apply_durations, apply_cycle_shifts
from layout_io import apply_plan

import traci.constants as tc


# ============================================================
# --- Subskrypcje TraCI, klatki podglądu, tempo ---
# ============================================================

class VehicleTracker:
    """Śledzi pozycje i prędkości pojazdów jednym zapytaniem na krok (subskrypcje TraCI)."""

    def __init__(self, conn):
        self.conn = conn
        conn.simulation.subscribe([tc.VAR_DEPARTED_VEHICLES_IDS])

    def update(self):
        """Wywołaj po simulationStep(). Zwraca {id: {VAR_POSITION: (x, y), VAR_SPEED: v}}."""
        departed = self.conn.simulation.getSubscriptionResults().get(tc.VAR_DEPARTED_VEHICLES_IDS, ())
        for vid in departed:
            self.conn.vehicle.subscribe(vid, [tc.VAR_POSITION, tc.VAR_SPEED])
        return self.conn.vehicle.getAllSubscriptionResults()


def build_frame(conn, results, tls_ids, sim_time):
    rows = []
    for data in results.values():
        pos = data.get(tc.VAR_POSITION)
        spd = data.get(tc.VAR_SPEED)
        if pos is None or spd is None:
            continue
        rows.append((pos[0], pos[1], spd))
    veh = np.array(rows, dtype=float).reshape(-1, 3)
    tls = {tid: conn.trafficlight.getRedYellowGreenState(tid) for tid in tls_ids}
    return {"t": sim_time, "veh": veh, "tls": tls}


class FramePacer:
    """Ogranicza liczbę klatek i (opcjonalnie) tempo symulacji względem czasu rzeczywistego."""

    def __init__(self, speed_factor, fps=10):
        self.speed = speed_factor
        self.min_dt = 1.0 / fps
        self.last_emit = 0.0
        self.reset(0.0)

    def reset(self, sim_time):
        self.wall0 = time.perf_counter()
        self.sim0 = sim_time

    def due(self):
        now = time.perf_counter()
        if now - self.last_emit >= self.min_dt:
            self.last_emit = now
            return True
        return False

    def throttle(self, sim_time):
        if self.speed <= 0:
            return
        ahead = (sim_time - self.sim0) / self.speed - (time.perf_counter() - self.wall0)
        if ahead > 0:
            time.sleep(min(ahead, 0.5))


# ============================================================
# --- Statystyki przedziałów 15-minutowych ---
# ============================================================

class BinStats:
    """Statystyki ruchu w jednym przedziale 15-minutowym (z subskrypcji TraCI)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.stopped_steps = 0
        self.moving_steps = 0
        self.speed_sum = 0.0
        self.vehicles = set()

    def add_from(self, results):
        for vid, data in results.items():
            speed = data.get(tc.VAR_SPEED)
            if speed is None:
                continue
            self.vehicles.add(vid)
            if speed > 0.1:
                self.moving_steps += 1
                self.speed_sum += speed
            else:
                self.stopped_steps += 1

    def summary(self):
        # krok = 1 s, więc liczba kroków = liczba sekund
        n = len(self.vehicles)
        avg_stop = self.stopped_steps / n if n else 0.0
        avg_move = self.moving_steps / n if n else 0.0
        avg_speed_kmh = (self.speed_sum / self.moving_steps * 3.6) if self.moving_steps else 0.0
        return (avg_stop, avg_move, avg_speed_kmh)


# ============================================================
# --- Skończone symulacje ---
# ============================================================

def run_simulation(phase_durations=None, layout=None, route_file=None, end_time=None,
                   measure_from=0.0, control=None, seed=None, base_plan=None, schedule=None, shifts=None,
                   add_file=None, program_id=None, tls_ids=None):
    """Przebieg bez podglądu. Zwraca (suma czasu oczekiwania, śr. prędkość w m/s).
    end_time: koniec symulacji w s (brak = do dojazdu wszystkich pojazdów).
    measure_from: wcześniejsze sekundy (rozgrzewka) nie wchodzą do wyniku.
    control: RunControl do wstrzymywania/anulowania (sprawdzany co 10 kroków).
    seed: ziarno losowe SUMO (brak = domyślne).
    base_plan: układ z pliku stosowany na początku (czasy wszystkich faz).
    schedule: [(czas symulacji, układ)] — zmiany układu z pliku w trakcie przebiegu.
    shifts: {sygnalizacja: przesunięcie cyklu w s} ustawiane na starcie (koordynacja skrzyżowań).
    add_file, program_id, tls_ids: plik additional z programami i program włączany na podanych sygnalizacjach
    (np. akomodacyjny)."""
    cmd = ["sumo", "-n", NET_FILE, "-r", route_file, "--no-step-log"]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if add_file:
        cmd += ["-a", add_file]
    conn = start_sumo(cmd, "run")
    total_wait = 0.0
    total_speed_samples = 0.0
    n_speed_samples = 0
    pending = list(schedule or [])
    try:
        if base_plan:
            apply_plan(conn, base_plan)
        if phase_durations is not None and layout is not None:
            apply_durations(layout, phase_durations, conn)
        if shifts:
            apply_cycle_shifts(conn, shifts)
        if program_id and tls_ids:
            for tid in tls_ids:
                conn.trafficlight.setProgram(tid, program_id)
                if conn.trafficlight.getProgram(tid) != program_id:
                    raise RuntimeError(f"nie udało się włączyć programu {program_id} na sygnalizacji {tid}")
        steps = 0
        while True:
            if control is not None and steps % 10 == 0:
                control.checkpoint()
            steps += 1
            if not end_time and conn.simulation.getMinExpectedNumber() <= 0:
                break
            conn.simulationStep()
            t = conn.simulation.getTime()
            while pending and t >= pending[0][0]:
                apply_plan(conn, pending.pop(0)[1])
            if t > measure_from:
                for veh_id in conn.vehicle.getIDList():
                    total_wait += conn.vehicle.getWaitingTime(veh_id)
                    speed = conn.vehicle.getSpeed(veh_id)
                    if speed > 0.1:
                        total_speed_samples += speed
                        n_speed_samples += 1
            if end_time and t >= end_time:
                break
    finally:
        close_conn(conn)
    avg_speed = total_speed_samples / n_speed_samples if n_speed_samples else 0.0
    return total_wait, avg_speed


def replay_simulation(phase_durations, layout, tls_ids, frame_cb, speed_factor,
                      end_time=None, route_file=None, clock_offset=0.0, control=None, seed=None,
                      base_plan=None, shifts=None):
    """Odtwarza przebieg w podglądzie aplikacji (klatki przekazywane przez frame_cb).
    clock_offset: przesunięcie, dzięki któremu podgląd pokazuje godzinę z okna, a nie czas symulacji."""
    cmd = ["sumo", "-n", NET_FILE, "-r", route_file, "--no-step-log"]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    conn = start_sumo(cmd, "replay")
    try:
        if base_plan:
            apply_plan(conn, base_plan)
        if phase_durations is not None and layout is not None:
            apply_durations(layout, phase_durations, conn)
        if shifts:
            apply_cycle_shifts(conn, shifts)
        tracker = VehicleTracker(conn)
        pacer = FramePacer(speed_factor)
        while True:
            if control is not None and control.checkpoint():
                pacer.reset(conn.simulation.getTime())
            if not end_time and conn.simulation.getMinExpectedNumber() <= 0:
                break
            conn.simulationStep()
            t = conn.simulation.getTime()
            results = tracker.update()
            if pacer.due():
                frame_cb(build_frame(conn, results, tls_ids, t + clock_offset))
            pacer.throttle(t)
            if end_time and t >= end_time:
                break
    finally:
        close_conn(conn)