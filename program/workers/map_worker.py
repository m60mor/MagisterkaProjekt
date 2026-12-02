"""Worker zakładki „Mapa”: jedna żywa symulacja z podglądem. Układ świateł można wczytać albo przywrócić
bazowy także w trakcie działania, a tempo podglądu zmieniać na bieżąco."""
import threading

from PySide6.QtCore import QThread, Signal

import traci

from config import NET_FILE, SIM_SEED
from sumo_utils import start_sumo, close_conn, read_program_snapshot, apply_cycle_shifts, format_time_of_day
from run_control import RunControl, StopRequested
from simulation import VehicleTracker, FramePacer, build_frame
from layout_io import apply_plan, check_plan_against_net, build_run_plan
from demand import generate_window_routes

_NO_CHANGE = object()     # znacznik „brak prośby o zmianę układu”; None oznacza „przywróć bazowe”


class MapSimulationWorker(QThread):
    log_signal = Signal(str)
    frame_signal = Signal(object)        # klatka dla widoku mapy
    stats_signal = Signal(object)        # liczniki: t, n, stopped, avg_kmh, teleports
    finished_signal = Signal()

    def __init__(self, window_spec, speed_factor, tls_candidates, plan=None):
        super().__init__()
        self.window_spec = window_spec
        self.tls_candidates = tls_candidates
        self.control = RunControl()
        self._lock = threading.Lock()
        self._speed = speed_factor
        self._pending = _NO_CHANGE
        self._initial_plan = plan
        self._tls_ids = []
        self._net_states = {}
        self._base_durations = {}
        self._schedule = []
        self._clock_offset = 0.0
        self._t_end_clock = 0.0

    def log(self, msg):
        self.log_signal.emit(str(msg))

    def request_stop(self):
        self.control.cancel()

    def set_speed(self, factor):
        with self._lock:
            self._speed = factor

    def set_plan(self, plan):
        """Prośba o zmianę układu świateł w trakcie symulacji (None = przywróć bazowe); wykona ją wątek roboczy."""
        with self._lock:
            self._pending = plan

    # ---------- światła ----------

    def _apply_layout(self, conn, plan, sim_t, initial=False):
        if plan is None:
            apply_plan(conn, self._base_durations)
            self._schedule = []
            self.log("Przywrócono bazowe ustawienia świateł (programy z sieci).")
            return
        usable, errors, warnings = check_plan_against_net(plan, self._net_states, self._tls_ids)
        for w in warnings:
            self.log("UWAGA: " + w)
        if errors:
            for e in errors:
                self.log("BŁĄD układu świateł: " + e)
            return
        now = sim_t + self._clock_offset
        base, schedule = build_run_plan(plan, usable, now, self._t_end_clock, self._clock_offset)
        apply_plan(conn, self._base_durations)        # sygnalizacje spoza pliku wracają do czasów z sieci
        apply_plan(conn, base)
        self._schedule = schedule
        self.log(f"Układ świateł z pliku: {plan.describe()}")
        shifts = {t: v for t, v in plan.offsets.items() if t in usable}
        if shifts and initial:
            apply_cycle_shifts(conn, shifts)
            self.log(f"Przesunięcia cykli z pliku zastosowane dla {len(shifts)} sygnalizacji.")
        elif shifts:
            self.log("UWAGA: przesunięcia cykli z pliku są stosowane tylko na starcie symulacji.")

    @staticmethod
    def _stats(frame, teleports):
        veh = frame["veh"]
        n = len(veh)
        return {"t": frame["t"], "n": n, "stopped": int((veh[:, 2] <= 0.1).sum()) if n else 0,
                "avg_kmh": float(veh[:, 2].mean() * 3.6) if n else 0.0, "teleports": teleports}

    # ---------- przebieg ----------

    def run(self):
        conn = None
        try:
            ws = self.window_spec
            self.log(f"Okno godzin: {format_time_of_day(ws['t0'])}–{format_time_of_day(ws['t1'])}, "
                     f"rozgrzewka {ws['warmup'] / 60:.0f} min, mnożnik natężenia {ws['multiplier']:.2f}")
            scenario = generate_window_routes(ws["profile"], ws["t0"], ws["t1"], ws["warmup"], ws["multiplier"],
                                              self.log, seed=ws.get("seeds", [42])[0])
            self.control.checkpoint()
            sim_end, offset = scenario["end_time"], scenario["clock_offset"]
            self._clock_offset, self._t_end_clock = offset, ws["t1"]

            conn = start_sumo(["sumo", "-n", NET_FILE, "-r", scenario["route_file"],
                               "--no-step-log", "--seed", SIM_SEED], "map")
            known = set(conn.trafficlight.getIDList())
            self._tls_ids = [t for t in self.tls_candidates if t in known]
            if not self._tls_ids:
                self.log("Nie znaleziono sygnalizacji sterujących ruchem samochodowym.")
                return
            self._net_states, self._base_durations = read_program_snapshot(conn, self._tls_ids)
            if self._initial_plan is not None:
                self._apply_layout(conn, self._initial_plan, 0.0, initial=True)

            tracker = VehicleTracker(conn)
            pacer = FramePacer(self._speed)
            teleports = 0
            self.log("Rozpoczynam symulację...")
            while True:
                if self.control.checkpoint():
                    pacer.reset(conn.simulation.getTime())
                with self._lock:
                    pending, speed = self._pending, self._speed
                    self._pending = _NO_CHANGE
                if speed != pacer.speed:
                    pacer.speed = speed
                    pacer.reset(conn.simulation.getTime())
                if pending is not _NO_CHANGE:
                    self._apply_layout(conn, pending, conn.simulation.getTime())

                conn.simulationStep()
                t = conn.simulation.getTime()
                teleports += conn.simulation.getStartingTeleportNumber()
                while self._schedule and t >= self._schedule[0][0]:
                    apply_plan(conn, self._schedule.pop(0)[1])
                    self.log(f"  zmiana układu z pliku o {format_time_of_day(t + offset)}")

                results = tracker.update()
                if pacer.due():
                    frame = build_frame(conn, results, self._tls_ids, t + offset)
                    self.frame_signal.emit(frame)
                    self.stats_signal.emit(self._stats(frame, teleports))
                pacer.throttle(t)
                if t >= sim_end:
                    self.log("Osiągnięto koniec okna godzin.")
                    break
        except StopRequested:
            self.log("Zatrzymano na żądanie.")
        except traci.exceptions.FatalTraCIError as e:
            self.log(f"Połączenie z SUMO zostało przerwane: {e}")
        except Exception as e:
            self.log(f"BŁĄD: {type(e).__name__}: {e}")
        finally:
            if conn is not None:
                close_conn(conn)
            self.finished_signal.emit()