"""Worker trybu ciągłego: żywa symulacja + okresowe dostrajanie świateł algorytmem rojowym."""
import os
import threading
import multiprocessing as mp

import numpy as np
from PySide6.QtCore import QThread, Signal

import traci

from config import (OUTPUT_DIR, STATE_DIR, BIN_SECONDS, EVAL_SEEDS, VALIDATION_SEEDS,
                    MIN_GAIN, MAX_DEVIATION, MIN_SCORE_TO_TUNE, SIM_SEED, NET_FILE)
from sumo_utils import (start_sumo, close_conn, build_tls_layout, build_baseline_vector, apply_cycle_shifts,
                        apply_durations, read_program_snapshot, vector_to_durations,
                        format_time_of_day, run_stamp)
from run_control import RunControl, StopRequested, make_pool, ActiveClock
from simulation import VehicleTracker, FramePacer, BinStats, build_frame
from algorithms import ALGORITHMS, describe_algo_params
from layout_io import save_layout_file, apply_plan, check_plan_against_net, build_run_plan
from demand import generate_window_routes
from report import format_duration
from workers.tasks import _eval_task


class ContinuousWorker(QThread):
    log_signal = Signal(str)
    bin_signal = Signal(int, str, object, object)
    frame_signal = Signal(object, object)      # (klatka zoptymalizowanej, klatka bazowej)
    finished_signal = Signal()

    def __init__(self, algo_name, n_individuals, n_iterations, n_processes,
                 opt_interval, eval_window, noise, bound_lo, bound_hi,
                 speed_factor, tls_candidates, window_spec, algo_params=None):
        super().__init__()
        self.algo_name = algo_name
        self.cfg = {"n": n_individuals, "iterations": n_iterations, "noise": noise, "n_random": 1}
        self.cfg.update(algo_params or {})        # parametry wybranego algorytmu z interfejsu
        self.n_processes = n_processes
        self.opt_interval = opt_interval
        self.eval_window = eval_window
        self.bounds = (bound_lo, bound_hi)
        self.speed_factor = speed_factor
        self.tls_candidates = tls_candidates
        self.window_spec = window_spec
        self._route_file = None
        self._base_plan = None
        self._ctx = mp.get_context("spawn")
        running = self._ctx.Event()
        running.set()
        self.control = RunControl(running, self._ctx.Event())
        self._pool = None
        self._finish_requested = threading.Event()

    def log(self, msg):
        self.log_signal.emit(str(msg))

    def request_stop(self):
        self.control.cancel()

    def request_finish(self):
        """Zakończenie na żądanie: przerywa symulację i zapisuje to, co zebrano (jak na końcu okna godzin)."""
        self._finish_requested.set()
        self.control.cancel()
        return True

    def _evaluate_batch(self, vectors, layout, state_path, seeds):
        """Zadania (wektor x ziarno) rozdzielane między procesy; wynik wektora = średnia po ziarnach."""
        self.control.checkpoint()
        tasks = [(vec, layout, self._route_file, state_path, seed, self.eval_window, self._base_plan) for vec in vectors for seed in seeds]
        results = list(self._pool.map(_eval_task, tasks))
        k = len(seeds)
        return [float(np.mean(results[i * k:(i + 1) * k])) for i in range(len(vectors))]

    def _tune(self, state_path, layout, dims, current, lo_vec, hi_vec):
        """Jedno dostrojenie: zwraca nowy wektor albo ten sam obiekt `current`, jeśli bez zmian."""
        control = self._evaluate_batch([current], layout, state_path, EVAL_SEEDS)[0]
        if control < MIN_SCORE_TO_TUNE:
            self.log(f"     mały ruch (stanie: {control:.0f} s w oknie) — pomijam dostrajanie")
            return current
        self.log(f"     wynik obecnych ustawień: {control:.0f}")

        def evaluate_batch(vectors):
            return self._evaluate_batch(vectors, layout, state_path, EVAL_SEEDS)

        iter_clock = ActiveClock(self.control.paused_time)

        def on_iteration(it, total, score, _vec):
            self.log(f"     [{self.algo_name}] iteracja {it}/{total}: najlepszy wynik {score:.0f} "
                     f"(czas iteracji: {format_duration(iter_clock.lap())})")

        best_vec, best_score = ALGORITHMS[self.algo_name](
            evaluate_batch, dims, (lo_vec, hi_vec), current, control, self.cfg, on_iteration)

        if best_score >= control * (1 - MIN_GAIN):
            self.log("     bez zmian (rój nie znalazł wyraźnie lepszych ustawień)")
            return current

        # potwierdzenie na świeżych ziarnach: odrzuca dopasowanie do szumu
        ctrl_v, best_v = self._evaluate_batch([current, best_vec], layout, state_path, VALIDATION_SEEDS)
        if best_v < ctrl_v * (1 - MIN_GAIN):
            self.log(f"     zmiana potwierdzona na nowych ziarnach ({best_v:.0f} vs {ctrl_v:.0f}) — stosuję")
            return best_vec
        self.log(f"     zmiana odrzucona po walidacji ({best_v:.0f} vs {ctrl_v:.0f})")
        return current

    def run(self):
        live = None
        baseline = None
        finalize = None
        run_clock = ActiveClock(self.control.paused_time)      # czas działania (bez pauz)
        tune_total, tune_count = [0.0], [0]
        try:
            os.makedirs(STATE_DIR, exist_ok=True)
            ws = self.window_spec
            self.log(f"Okno godzin: {format_time_of_day(ws['t0'])}–{format_time_of_day(ws['t1'])}, "
                     f"rozgrzewka {ws['warmup'] / 60:.0f} min, mnożnik natężenia {ws['multiplier']:.2f}")
            traffic_seeds = ws.get("seeds", [42])
            if len(traffic_seeds) > 1:
                self.log(f"UWAGA: tryb ciągły używa tylko pierwszego ziarna ruchu ({traffic_seeds[0]}), "
                         f"pozostałe ({traffic_seeds[1:]}) są pomijane.")
            scenario = generate_window_routes(ws["profile"], ws["t0"], ws["t1"],
                                              ws["warmup"], ws["multiplier"], self.log,
                                              seed=traffic_seeds[0])
            route_file = scenario["route_file"]
            self._route_file = route_file
            sim_end, warm, clock_offset = scenario["end_time"], scenario["measure_from"], scenario["clock_offset"]
            t0 = ws["t0"]
            self.control.checkpoint()

            lo, hi = self.bounds

            live = start_sumo(["sumo", "-n", NET_FILE, "-r", route_file,
                               "--no-step-log", "--seed", SIM_SEED], "live")
            baseline = start_sumo(["sumo", "-n", NET_FILE, "-r", route_file,
                                   "--no-step-log", "--seed", SIM_SEED], "baseline")

            known = set(live.trafficlight.getIDList())
            tls_ids = [t for t in self.tls_candidates if t in known]
            if not tls_ids:
                self.log("Nie znaleziono sygnalizacji sterujących ruchem samochodowym.")
                return

            self.log(f"Skrzyżowania: {tls_ids}")

            # układ z pliku: obie symulacje startują z układu na początku okna, bazowa dodatkowo śledzi jego zmiany
            plan = ws.get("plan")
            baseline_schedule = []
            if plan is not None:
                net_states, _ = read_program_snapshot(live, tls_ids)
                usable, errors, warnings = check_plan_against_net(plan, net_states, tls_ids)
                for w_ in warnings:
                    self.log("UWAGA: " + w_)
                if errors:
                    for e in errors:
                        self.log("BŁĄD układu świateł: " + e)
                    return
                self._base_plan, baseline_schedule = build_run_plan(plan, usable, t0, ws["t1"], clock_offset)
                apply_plan(live, self._base_plan)
                apply_plan(baseline, self._base_plan)
                plan_shifts = {t: v for t, v in plan.offsets.items() if t in usable}
                if plan_shifts:
                    apply_cycle_shifts(live, plan_shifts)
                    apply_cycle_shifts(baseline, plan_shifts)
                    self.log(f"Przesunięcia cykli z pliku zastosowane dla {len(plan_shifts)} sygnalizacji.")
                self.log(f"Układ świateł z pliku: {plan.describe()}")
                if baseline_schedule:
                    self.log(f"Układ z pliku zmienia się w oknie {len(baseline_schedule)} razy — śledzi to wersja bazowa.")
                if not plan.covers(t0, ws["t1"]):
                    self.log("UWAGA: okno wykracza poza zakres układu z pliku — dla brakujących godzin używam najbliższego przedziału.")

            layout, dims = build_tls_layout(tls_ids, self.log, live, min_tunable=lo)
            if dims == 0:
                self.log("Brak faz do strojenia przy tej minimalnej długości fazy.")
                return
            self.cfg["groups"] = [(st, st + len(ix)) for st, ix in layout.values() if ix]

            original = build_baseline_vector(layout, tls_ids, live)
            current_durations = original.copy()
            # granice per faza: wokół oryginału, w ramach globalnych granic
            lo_vec = np.minimum(original, np.maximum(lo, original - MAX_DEVIATION))
            hi_vec = np.maximum(original, np.minimum(hi, original + MAX_DEVIATION))

            # zapis układu świateł dla każdego przedziału 15-minutowego (aktualizowany co przedział)
            states, base_durations = read_program_snapshot(live, tls_ids)
            run_dir = os.path.join(OUTPUT_DIR, run_stamp())    # np. tls_settings/2026-11-08_14-30-12
            layout_path = os.path.join(run_dir, "uklad_ciagly.json")
            window_label = f"{format_time_of_day(t0)}-{format_time_of_day(ws['t1'])}"
            meta = {"window": window_label, "warmup_s": ws["warmup"], "multiplier": ws["multiplier"],
                    "traffic_seed": traffic_seeds[0]}
            bin_layouts = [vector_to_durations(layout, current_durations, base_durations)]
            layout_changes = []

            def write_layout():
                ivs = []
                for k, durs in enumerate(bin_layouts):
                    a = t0 + k * BIN_SECONDS
                    ivs.append((a, min(a + BIN_SECONDS, ws["t1"]), durs))
                save_layout_file(layout_path, "ciagly", window_label, states, ivs,
                                 f"optymalizacja rojowa ({self.algo_name}), tryb ciągły", layout_changes,
                                 meta=meta)

            write_layout()

            self._pool = make_pool(self._ctx, self.n_processes, self.control)
            self.log(f"Algorytm: {self.algo_name} ({describe_algo_params(self.algo_name, self.cfg)}), "
                     f"procesy równoległe: {self.n_processes}")

            live_tracker = VehicleTracker(live)
            base_tracker = VehicleTracker(baseline)
            pacer = FramePacer(self.speed_factor)
            opt_stats = BinStats()
            base_stats = BinStats()
            current_bin = 0
            pending_bin = None
            next_opt_time = warm   # pierwsze dostrojenie na początku okna pomiarowego (po rozgrzewce), potem co opt_interval

            self.log(f"Rozpoczynam ciągłą symulację {format_time_of_day(t0)} - {format_time_of_day(ws['t1'])} "
                     f"(wersja zoptymalizowana + bazowa)...")
            self.log(f"Układ świateł dla każdego przedziału zapisuję w: {layout_path}")

            def finalize():
                """Zapis końcowy: niepełny ostatni przedział, plik z układami, komunikat."""
                if opt_stats.vehicles or base_stats.vehicles:      # niepełny ostatni przedział
                    self.bin_signal.emit(current_bin, format_time_of_day(t0 + current_bin * BIN_SECONDS),
                                         opt_stats.summary(), base_stats.summary())
                write_layout()
                self.log(f"Zapisano układy świateł dla {len(bin_layouts)} przedziałów: {layout_path}")
                self.log(f"Czas działania: {format_duration(run_clock.elapsed())} (dostrajanie: {format_duration(tune_total[0])}, "
                         f"{tune_count[0]} razy, średnio {format_duration(tune_total[0] / max(tune_count[0], 1))})")

            while True:
                if self.control.checkpoint():
                    pacer.reset(live.simulation.getTime())
                live.simulationStep()
                baseline.simulationStep()
                t = live.simulation.getTime()

                while baseline_schedule and t >= baseline_schedule[0][0]:
                    apply_plan(baseline, baseline_schedule.pop(0)[1])
                    self.log(f"  (bazowa) zmiana układu z pliku o {format_time_of_day(t + clock_offset)}")

                live_res = live_tracker.update()
                base_res = base_tracker.update()
                if t > warm:                             # rozgrzewka nie wchodzi do statystyk
                    opt_stats.add_from(live_res)
                    base_stats.add_from(base_res)

                if t - warm >= (current_bin + 1) * BIN_SECONDS:
                    label = format_time_of_day(t0 + current_bin * BIN_SECONDS)
                    opt = opt_stats.summary()
                    base = base_stats.summary()
                    self.bin_signal.emit(current_bin, label, opt, base)
                    self.log(f"[{label}] zoptymalizowana: postój {opt[0]:.1f}s, ruch {opt[1]:.1f}s, {opt[2]:.1f} km/h | "
                             f"bazowa: postój {base[0]:.1f}s, ruch {base[1]:.1f}s, {base[2]:.1f} km/h")
                    opt_stats.reset()
                    base_stats.reset()
                    current_bin += 1
                    pending_bin = current_bin

                if pacer.due():
                    self.frame_signal.emit(build_frame(live, live_res, tls_ids, t + clock_offset),
                                           build_frame(baseline, base_res, tls_ids, t + clock_offset))
                pacer.throttle(t)

                if next_opt_time <= t < sim_end - 1:
                    next_opt_time += self.opt_interval
                    self.log(f"  -> dostrajam światła ({self.algo_name}) o {format_time_of_day(t + clock_offset)}...")

                    state_path = os.path.join(STATE_DIR, f"state_{int(t)}.xml")
                    live.simulation.saveState(state_path)

                    tune_clock = ActiveClock(self.control.paused_time)
                    try:
                        new_durations = self._tune(state_path, layout, dims, current_durations, lo_vec, hi_vec)
                    except StopRequested:
                        raise
                    except Exception as e:
                        self.log(f"     dostrajanie nie powiodło się: {type(e).__name__}: {e}")
                        new_durations = current_durations

                    dt_tune = tune_clock.elapsed()
                    tune_total[0] += dt_tune
                    tune_count[0] += 1
                    self.log(f"     czas dostrajania: {format_duration(dt_tune)}")

                    if new_durations is not current_durations:
                        current_durations = new_durations
                        apply_durations(layout, current_durations, live)
                        layout_changes.append((t + clock_offset,
                                               vector_to_durations(layout, current_durations, base_durations)))
                        if t - warm <= 1:
                            # dostrojenie na samym początku okna: obowiązuje już w pierwszym przedziale
                            bin_layouts[0] = vector_to_durations(layout, current_durations, base_durations)

                    try:
                        os.remove(state_path)
                    except OSError:
                        pass
                    pacer.reset(t)   # po dostrajaniu nie nadrabiamy zaległości w czasie rzeczywistym

                # układ obowiązujący na początku nowego przedziału (po ewentualnym dostrojeniu o tej samej godzinie)
                if pending_bin is not None:
                    if t0 + pending_bin * BIN_SECONDS < ws["t1"]:
                        bin_layouts.append(vector_to_durations(layout, current_durations, base_durations))
                        write_layout()
                    pending_bin = None

                if t >= sim_end:
                    self.log("Osiągnięto koniec okna godzin.")
                    break

            finalize()

        except StopRequested:
            if self._finish_requested.is_set() and finalize is not None:
                self.log("Zakończono na żądanie — zapisuję wyniki zebrane do tej pory.")
                try:
                    finalize()
                except Exception as e:
                    self.log(f"BŁĄD przy zapisie: {type(e).__name__}: {e}")
            else:
                self.log("Zatrzymano na żądanie (układy zapisane do tej pory są w pliku).")
        except traci.exceptions.FatalTraCIError as e:
            self.log(f"Połączenie z SUMO zostało przerwane: {e}")
        except Exception as e:
            self.log(f"BŁĄD: {type(e).__name__}: {e}")
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=False, cancel_futures=True)
            for conn in (live, baseline):
                if conn is not None:
                    close_conn(conn)
            self.finished_signal.emit()