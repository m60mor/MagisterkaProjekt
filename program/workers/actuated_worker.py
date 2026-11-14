"""Worker sygnalizacji akomodacyjnej: porównanie z wersją stałoczasową."""
from PySide6.QtCore import QThread, Signal

import traci

from config import NET_FILE, ACTUATED_ADD_FILE, ACT_PROGRAM_ID, SIM_SEED, BIN_SECONDS
from sumo_utils import (start_sumo, close_conn, write_actuated_additional, format_time_of_day,
                        read_program_snapshot, apply_cycle_shifts)
from layout_io import apply_plan, check_plan_against_net, build_run_plan
from run_control import RunControl, StopRequested
from simulation import VehicleTracker, FramePacer, BinStats, build_frame
from demand import generate_window_routes


class ActuatedWorker(QThread):
    """Symulacja z sygnalizacją akomodacyjną (detektory, przedłużanie zielonego) obok wersji stałoczasowej."""
    log_signal = Signal(str)
    bin_signal = Signal(int, str, object, object)
    frame_signal = Signal(object, object)      # (klatka akomodacyjnej, klatka stałoczasowej)
    summary_signal = Signal(object, object)    # statystyki z całego przebiegu
    finished_signal = Signal()

    def __init__(self, window_spec, params, speed_factor, tls_candidates):
        super().__init__()
        self.window_spec = window_spec
        self.params = params
        self.speed_factor = speed_factor
        self.tls_candidates = tls_candidates
        self.control = RunControl()

    def log(self, msg):
        self.log_signal.emit(str(msg))

    def request_stop(self):
        self.control.cancel()

    def run(self):
        act = None
        base = None
        try:
            ws = self.window_spec
            self.log(f"Okno godzin: {format_time_of_day(ws['t0'])}–{format_time_of_day(ws['t1'])}, "
                     f"rozgrzewka {ws['warmup'] / 60:.0f} min, mnożnik natężenia {ws['multiplier']:.2f}")
            traffic_seeds = ws.get("seeds", [42])
            if len(traffic_seeds) > 1:
                self.log(f"UWAGA: tryb akomodacyjny używa tylko pierwszego ziarna ruchu ({traffic_seeds[0]}), "
                         f"pozostałe ({traffic_seeds[1:]}) są pomijane.")
            scenario = generate_window_routes(ws["profile"], ws["t0"], ws["t1"],
                                              ws["warmup"], ws["multiplier"], self.log,
                                              seed=traffic_seeds[0])
            route_file = scenario["route_file"]
            sim_end, warm, clock_offset = scenario["end_time"], scenario["measure_from"], scenario["clock_offset"]
            t0 = ws["t0"]
            self.control.checkpoint()

            # 1) odczyt istniejących programów i zapis pliku z programem akomodacyjnym
            base_plan, base_schedule, base_shifts = None, [], {}
            setup = start_sumo(["sumo", "-n", NET_FILE, "-r", route_file, "--no-step-log"], "act_setup")
            try:
                known = set(setup.trafficlight.getIDList())
                tls_ids = [t for t in self.tls_candidates if t in known]
                if not tls_ids:
                    self.log("Nie znaleziono sygnalizacji sterujących ruchem samochodowym.")
                    return
                self.log(f"Skrzyżowania: {tls_ids}")

                # układ z pliku: staje się układem bazowym (wersja stałoczasowa) i podstawą programu akomodacyjnego
                plan = ws.get("plan")
                if plan is not None:
                    net_states, _ = read_program_snapshot(setup, tls_ids)
                    usable, errors, warnings = check_plan_against_net(plan, net_states, tls_ids)
                    for w_ in warnings:
                        self.log("UWAGA: " + w_)
                    if errors:
                        for e in errors:
                            self.log("BŁĄD układu świateł: " + e)
                        return
                    base_plan, base_schedule = build_run_plan(plan, usable, t0, ws["t1"], clock_offset)
                    apply_plan(setup, base_plan)     # fazy i czasy w pliku akomodacyjnym pochodzą z tego układu
                    base_shifts = {t: v for t, v in plan.offsets.items() if t in usable}
                    if base_shifts:
                        self.log(f"Przesunięcia cykli z pliku ({len(base_shifts)} sygnalizacji) dotyczą tylko wersji "
                                 f"stałoczasowej; program akomodacyjny nie używa przesunięć.")
                    self.log(f"Układ świateł z pliku: {plan.describe()}")
                    if base_schedule:
                        self.log(f"Układ z pliku zmienia się w oknie {len(base_schedule)} razy — śledzi to tylko wersja "
                                 f"stałoczasowa, program akomodacyjny opiera się na układzie z początku okna.")
                    if not plan.covers(t0, ws["t1"]):
                        self.log("UWAGA: okno wykracza poza zakres układu z pliku — dla brakujących godzin używam najbliższego przedziału.")
                self.log("Program akomodacyjny (fazy zielone dostają zakres min-max):")
                write_actuated_additional(tls_ids, setup, ACTUATED_ADD_FILE, self.params, self.log)
            finally:
                close_conn(setup)

            # 2) dwie symulacje z tym samym ziarnem: akomodacyjna i stałoczasowa
            act = start_sumo(["sumo", "-n", NET_FILE, "-r", route_file, "-a", ACTUATED_ADD_FILE,
                              "--no-step-log", "--seed", SIM_SEED], "act")
            base = start_sumo(["sumo", "-n", NET_FILE, "-r", route_file,
                               "--no-step-log", "--seed", SIM_SEED], "act_base")
            if base_plan:
                apply_plan(base, base_plan)
            if base_shifts:
                apply_cycle_shifts(base, base_shifts)

            wrong = []
            for tid in tls_ids:
                act.trafficlight.setProgram(tid, ACT_PROGRAM_ID)
                if act.trafficlight.getProgram(tid) != ACT_PROGRAM_ID:
                    wrong.append(tid)
            if wrong:
                self.log(f"UWAGA: nie udało się włączyć programu akomodacyjnego dla: {wrong}")
            else:
                self.log(f"Program akomodacyjny aktywny na {len(tls_ids)} sygnalizacjach.")

            act_tracker = VehicleTracker(act)
            base_tracker = VehicleTracker(base)
            pacer = FramePacer(self.speed_factor)
            act_bin, base_bin = BinStats(), BinStats()
            act_total, base_total = BinStats(), BinStats()
            current_bin = 0

            self.log("Rozpoczynam symulację (akomodacyjna + stałoczasowa)...")

            while True:
                try:
                    if self.control.checkpoint():
                        pacer.reset(act.simulation.getTime())
                except StopRequested:
                    self.log("Zatrzymano na żądanie.")
                    break
                act.simulationStep()
                base.simulationStep()
                t = act.simulation.getTime()

                while base_schedule and t >= base_schedule[0][0]:
                    apply_plan(base, base_schedule.pop(0)[1])
                    self.log(f"  (stałoczasowa) zmiana układu z pliku o {format_time_of_day(t + clock_offset)}")

                a_res = act_tracker.update()
                b_res = base_tracker.update()
                if t > warm:                             # rozgrzewka nie wchodzi do statystyk
                    act_bin.add_from(a_res)
                    act_total.add_from(a_res)
                    base_bin.add_from(b_res)
                    base_total.add_from(b_res)

                if t - warm >= (current_bin + 1) * BIN_SECONDS:
                    label = format_time_of_day(t0 + current_bin * BIN_SECONDS)
                    a, b = act_bin.summary(), base_bin.summary()
                    self.bin_signal.emit(current_bin, label, a, b)
                    self.log(f"[{label}] akomodacyjna: postój {a[0]:.1f}s, ruch {a[1]:.1f}s, {a[2]:.1f} km/h | "
                             f"stałoczasowa: postój {b[0]:.1f}s, ruch {b[1]:.1f}s, {b[2]:.1f} km/h")
                    act_bin.reset()
                    base_bin.reset()
                    current_bin += 1

                if pacer.due():
                    self.frame_signal.emit(build_frame(act, a_res, tls_ids, t + clock_offset),
                                           build_frame(base, b_res, tls_ids, t + clock_offset))
                pacer.throttle(t)

                if t >= sim_end:
                    self.log("Osiągnięto koniec okna godzin.")
                    break

            # niepełny ostatni przedział
            if act_bin.vehicles or base_bin.vehicles:
                self.bin_signal.emit(current_bin, format_time_of_day(t0 + current_bin * BIN_SECONDS),
                                     act_bin.summary(), base_bin.summary())
            self.summary_signal.emit(act_total.summary(), base_total.summary())

        except StopRequested:
            self.log("Zatrzymano na żądanie.")
        except traci.exceptions.FatalTraCIError as e:
            self.log(f"Połączenie z SUMO zostało przerwane: {e}")
        except Exception as e:
            self.log(f"BŁĄD: {type(e).__name__}: {e}")
        finally:
            for conn in (act, base):
                if conn is not None:
                    close_conn(conn)
            self.finished_signal.emit()