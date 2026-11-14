"""Worker trybu zwykłego: iteracyjna optymalizacja rojowa na pełnym oknie godzin."""
import os
import datetime
import multiprocessing as mp

import numpy as np
from PySide6.QtCore import QThread, Signal

from config import (NET_FILE, OUTPUT_DIR, EVAL_SEEDS, VALIDATION_SEEDS, MIN_GAIN)
from sumo_utils import (start_sumo, close_conn, build_tls_layout, build_baseline_vector, apply_cycle_shifts,
                        read_program_snapshot, vector_to_durations,
                        format_time_of_day, run_stamp)
from run_control import RunControl, StopRequested, make_pool, FinishableMixin, ActiveClock
from simulation import replay_simulation
from algorithms import ALGORITHMS, project_sum, describe_algo_params
from layout_io import save_layout_file, apply_plan, check_plan_against_net, build_run_plan
from demand import generate_window_scenarios
from report import build_report, write_text_report, format_duration
from workers.tasks import _batch_eval_task


class BatchOptimizationWorker(FinishableMixin, QThread):
    log_signal = Signal(str)
    progress_signal = Signal(int, int, float)
    frame_signal = Signal(object)
    finished_signal = Signal(object, float, float, float)

    def __init__(self, algo_name, n_particles, n_iterations, bound_lo, bound_hi,
                 show_best_each_iter, speed_factor, tls_candidates, window_spec=None,
                 noise=8.0, patience=8, n_processes=2, coordination="none", algo_params=None):
        super().__init__()
        # none = tylko czasy faz; both = czasy faz + przesunięcia cykli (stała długość cyklu); offsets = tylko przesunięcia
        self.coordination = coordination
        self.algo_name = algo_name
        self.cfg = {"n": n_particles, "iterations": n_iterations, "noise": noise,
                    "n_random": 1, "patience": patience}
        self.cfg.update(algo_params or {})        # parametry wybranego algorytmu z interfejsu
        self.bounds = (bound_lo, bound_hi)
        self.show_best_each_iter = show_best_each_iter
        self.speed_factor = speed_factor
        self.tls_candidates = tls_candidates
        self.window_spec = window_spec    # wymagane: profil natężenia, okno godzin, rozgrzewka, mnożnik, opcjonalnie plan
        self.n_processes = n_processes
        # zdarzenia współdzielone z procesami potomnymi: pauza i anulowanie działają też w trakcie symulacji
        self._ctx = mp.get_context("spawn")
        running = self._ctx.Event()
        running.set()
        self.control = RunControl(running, self._ctx.Event())
        self._init_finish()             # zakończenie na żądanie (przycisk „Zakończ”)
        self.best_so_far = None
        self._pool = None
        self._scenario = None
        self._layout = None
        self._base_plan = None
        self._schedule = []
        self._base_shifts = {}          # przesunięcia cykli z układu wczytanego z pliku
        self._base_durations = None
        self._dims_dur = 0
        self._off_tls = []
        self._cycle_groups = []
        self._base_dur_vec = None
        self._dur_lo = self._dur_hi = None

    def log(self, msg):
        self.log_signal.emit(str(msg))

    def run(self):
        result = None
        try:
            result = self._run()
        except StopRequested:
            if self._finish_requested.is_set():
                self.log("Zakończono na żądanie, zanim zebrano jakiekolwiek wyniki — nic nie zapisano.")
            elif self.best_so_far is not None:
                self.log(f"Anulowano. Najlepszy wynik do tej chwili: {self.best_so_far:.0f} (nie zapisano).")
            else:
                self.log("Anulowano — nic nie zapisano.")
        except Exception as e:
            self.log(f"BŁĄD: {type(e).__name__}: {e}")
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=False, cancel_futures=True)
        if result is None:
            self.finished_signal.emit(None, 0.0, 0.0, 0.0)
        else:
            self.finished_signal.emit(*result)

    def _setup_search(self, layout, baseline_dur, base_durations):
        """Buduje przestrzeń poszukiwań zależnie od trybu koordynacji.
        Zwraca (wektor startowy, dolne granice, górne granice, grupy współrzędnych skrzyżowań).
        Przesunięcie cyklu to współrzędna w sekundach z zakresu [0, długość cyklu z sieci]; przy stosowaniu
        brane jest modulo faktycznej długości cyklu."""
        lo = float(self.bounds[0])
        self._dims_dur = len(baseline_dur)
        self._base_dur_vec = np.array(baseline_dur, dtype=float)
        # granice per faza: dolna = minimum z okna, górna = większa z (maksimum z okna, wartość z sieci),
        # dzięki temu ustawienia bazowe nigdy nie są obcinane
        self._dur_lo = np.full(self._dims_dur, lo)
        self._dur_hi = np.maximum(float(self.bounds[1]), self._base_dur_vec)
        tuned = [(tid, st, len(ix)) for tid, (st, ix) in layout.items() if ix]
        self._off_tls = [tid for tid, _st, _n in tuned]
        # grupy do utrzymania stałej sumy faz zielonych (stała długość cyklu)
        self._cycle_groups = [(st, st + n, float(self._base_dur_vec[st:st + n].sum())) for _t, st, n in tuned]
        dur_groups = [(st, st + n) for _t, st, n in tuned]
        cycles = np.array([sum(base_durations[t]) for t in self._off_tls], dtype=float)
        off0 = np.clip(np.array([self._base_shifts.get(t, 0.0) for t in self._off_tls], dtype=float), 0.0, cycles)
        if self.coordination == "none":
            return self._base_dur_vec.copy(), self._dur_lo, self._dur_hi, dur_groups
        if self.coordination == "offsets":
            groups = [np.array([k]) for k in range(len(tuned))]
            return off0, np.zeros(len(off0)), cycles, groups
        groups = [np.concatenate([np.arange(st, st + n), [self._dims_dur + k]]) for k, (_t, st, n) in enumerate(tuned)]
        return (np.concatenate([self._base_dur_vec, off0]),
                np.concatenate([self._dur_lo, np.zeros(len(off0))]),
                np.concatenate([self._dur_hi, cycles]), groups)

    def _prepare(self, vec):
        """Wektor algorytmu -> (pełny wektor czasów faz albo None dla programu z sieci,
        {sygnalizacja: przesunięcie cyklu w s} albo None). W trybie 'both' sumy faz zielonych każdego
        skrzyżowania są rzutowane z powrotem na wartość bazową, więc długość cyklu się nie zmienia."""
        base_shifts = dict(self._base_shifts) or None
        if vec is None:
            return None, base_shifts
        vec = np.asarray(vec, dtype=float)
        if self.coordination == "none":
            return vec, base_shifts
        if self.coordination == "offsets":
            dur, off = self._base_dur_vec, vec
        else:
            dur = vec[:self._dims_dur].copy()
            for a, b, total in self._cycle_groups:
                dur[a:b] = project_sum(dur[a:b], self._dur_lo[a:b], self._dur_hi[a:b], total)
            off = vec[self._dims_dur:]
        full = vector_to_durations(self._layout, dur, self._base_durations)
        shifts = {}
        for k, tid in enumerate(self._off_tls):
            cycle = sum(full[tid])
            if cycle > 0:
                shifts[tid] = float(off[k]) % cycle
        return dur, shifts

    def _runs(self, seeds):
        """Liczba przebiegów, z których uśredniany jest wynik jednego kandydata."""
        return len(seeds) * len(self._scenario["route_files"])

    def _evaluate(self, vectors, seeds, use_schedule=False):
        """Pełne symulacje (wektor x ziarno) rozdzielane między procesy.
        Zwraca dla każdego wektora (średnia suma czasu oczekiwania, średnia prędkość) po ziarnach.
        Wektor None oznacza program z sieci (albo układ z pliku); use_schedule dodaje zmiany układu z pliku w oknie."""
        self.control.checkpoint()
        sc, layout = self._scenario, self._layout
        tasks = []
        for v in vectors:
            dur, shifts = self._prepare(v)
            for rf in sc["route_files"]:
                for seed in seeds:
                    tasks.append((dur, layout, rf, sc["end_time"], sc["measure_from"], seed, self._base_plan,
                                  (self._schedule if (use_schedule and v is None) else None), shifts))
        results = list(self._pool.map(_batch_eval_task, tasks))
        k = len(seeds) * len(sc["route_files"])
        return [(float(np.mean([r[0] for r in results[i * k:(i + 1) * k]])),
                 float(np.mean([r[1] for r in results[i * k:(i + 1) * k]])))
                for i in range(len(vectors))]

    def _run(self):
        ws = self.window_spec
        clock = ActiveClock(self._paused_total)      # czas całej optymalizacji (bez pauz)
        lap = ActiveClock(self._paused_total)        # odcinki: przygotowanie, wynik bazowy, trening, ...
        times = {}
        self.log(f"Okno godzin: {format_time_of_day(ws['t0'])}–{format_time_of_day(ws['t1'])}, "
                 f"rozgrzewka {ws['warmup'] / 60:.0f} min, mnożnik natężenia {ws['multiplier']:.2f}")
        scenario = generate_window_scenarios(ws["profile"], ws["t0"], ws["t1"],
                                             ws["warmup"], ws["multiplier"], self.log,
                                             seeds=ws.get("seeds", [42]))
        window_label = f"{format_time_of_day(ws['t0'])}-{format_time_of_day(ws['t1'])}"
        meta = {"window": window_label, "warmup_s": ws["warmup"], "multiplier": ws["multiplier"],
                "traffic_seeds": scenario["seeds"], "coordination": self.coordination}
        self._scenario = scenario
        self.control.checkpoint()

        plan = ws.get("plan")
        conn = start_sumo(["sumo", "-n", NET_FILE, "-r", scenario["route_file"], "--no-step-log"], "setup")
        try:
            known = set(conn.trafficlight.getIDList())
            car_relevant_tls = [t for t in self.tls_candidates if t in known]
            if not car_relevant_tls:
                self.log("Nie znaleziono sygnalizacji sterujących ruchem samochodowym.")
                return None
            self.log(f"Skrzyżowania: {car_relevant_tls}")

            if plan is not None:
                net_states, _ = read_program_snapshot(conn, car_relevant_tls)
                usable, errors, warnings = check_plan_against_net(plan, net_states, car_relevant_tls)
                for w_ in warnings:
                    self.log("UWAGA: " + w_)
                if errors:
                    for e in errors:
                        self.log("BŁĄD układu świateł: " + e)
                    return None
                self._base_plan, self._schedule = build_run_plan(plan, usable, ws["t0"], ws["t1"],
                                                                 scenario["clock_offset"])
                apply_plan(conn, self._base_plan)
                self._base_shifts = {t: v for t, v in plan.offsets.items() if t in usable}
                self.log(f"Układ świateł z pliku: {plan.describe()}")
                if not plan.covers(ws["t0"], ws["t1"]):
                    self.log("UWAGA: okno wykracza poza zakres układu z pliku — dla brakujących godzin używam najbliższego przedziału.")

            layout, dims = build_tls_layout(car_relevant_tls, self.log, conn, min_tunable=self.bounds[0])
            baseline_vector = build_baseline_vector(layout, car_relevant_tls, conn)
            states, base_durations = read_program_snapshot(conn, car_relevant_tls)
            if self.coordination != "none":
                # test: czy ustawianie przesunięcia cyklu przez TraCI działa w tej wersji SUMO
                probe = {t: 0.37 * sum(base_durations[t]) for t, (_s, ix) in layout.items() if ix}
                bad = apply_cycle_shifts(conn, probe)
                if bad:
                    self.log(f"UWAGA: test przesunięć cykli nie powiódł się dla: {bad}. Przesunięcia mogą nie działać "
                             "w tej wersji SUMO — jeśli oceny kandydatów będą identyczne, to jest przyczyna.")
                else:
                    self.log("Test przesunięć cykli (TraCI setPhase/setPhaseDuration): OK")
        finally:
            close_conn(conn)

        if dims == 0:
            self.log("Brak faz do optymalizacji (wszystkie sygnalizacje są akomodacyjne albo nie mają faz zielonych).")
            return None
        self._layout = layout
        self._base_durations = base_durations
        start_vector, lo_vec, hi_vec, groups = self._setup_search(layout, baseline_vector, base_durations)
        self.cfg["groups"] = groups

        def replay(vector, end_time):
            dur, shifts = self._prepare(vector)
            replay_simulation(dur, layout, car_relevant_tls, self.frame_signal.emit, self.speed_factor,
                              end_time=end_time, route_file=scenario["route_file"],
                              clock_offset=scenario["clock_offset"], control=self.control,
                              seed=EVAL_SEEDS[0], base_plan=self._base_plan, shifts=shifts)

        self.log(f"Wymiary przeszukiwania: {len(start_vector)} (skrzyżowań do strojenia: {len(groups)})")
        if self.coordination != "none":
            cycles = sorted({round(sum(base_durations[t]), 1) for t in self._off_tls})
            kind = ("czasy faz + przesunięcia cykli, stała długość cyklu" if self.coordination == "both"
                    else "tylko przesunięcia cykli")
            self.log(f"Koordynacja skrzyżowań ({kind}); długości cykli w sieci: {cycles} s")
            if len(cycles) > 1:
                self.log("UWAGA: sygnalizacje mają różne długości cykli — przesunięcia tracą sens, gdy cykle się "
                         "rozjeżdżają (koordynacja działa dobrze przy wspólnym cyklu).")
        self._pool = make_pool(self._ctx, self.n_processes, self.control)
        self.log(f"Procesy równoległe: {self.n_processes}; ziarna ruchu: {scenario['seeds']}, "
                 f"ziarna oceny: {EVAL_SEEDS}, ziarna walidacji: {VALIDATION_SEEDS} "
                 f"(przebiegów na kandydata: {self._runs(EVAL_SEEDS)})")
        report_settings = [
            ("Data i godzina uruchomienia", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            ("Algorytm", self.algo_name),
            ("Parametry algorytmu", describe_algo_params(self.algo_name, self.cfg)),
            ("Liczba osobników", self.cfg["n"]),
            ("Liczba iteracji (maks.)", self.cfg["iterations"]),
            ("Cierpliwość", self.cfg["patience"]),
            ("Rozrzut początkowy [s]", self.cfg["noise"]),
            ("Procesy równoległe", self.n_processes),
            ("Okno godzin", window_label),
            ("Rozgrzewka", f"{ws['warmup'] / 60:.0f} min"),
            ("Mnożnik natężenia", f"{ws['multiplier']:.2f}"),
            ("Ziarna ruchu", scenario["seeds"]),
            ("Ziarna oceny", EVAL_SEEDS),
            ("Ziarna walidacji", VALIDATION_SEEDS),
            ("Przebiegów na kandydata", self._runs(EVAL_SEEDS)),
            ("Koordynacja skrzyżowań", self.coordination),
            ("Zakres czasu fazy [s]", f"{self.bounds[0]:g} - {self.bounds[1]:g}"),
            ("Wymiary przeszukiwania", len(start_vector)),
            ("Próg poprawy (MIN_GAIN)", f"{MIN_GAIN * 100:.0f}%"),
            ("Układ bazowy", plan.describe() if plan is not None else "programy świateł z sieci"),
        ]

        # program z sieci (albo układ z pliku) oraz te same ustawienia zastosowane przez TraCI (kontrola spójności)
        times["przygotowanie"] = lap.lap()
        self.log("Liczę wynik bazowy...")
        (static_wait, static_speed), (control_wait, _) = self._evaluate([None, start_vector], EVAL_SEEDS)
        if self._schedule:
            self.log(f"Układ z pliku zmienia się w oknie {len(self._schedule)} razy — wynik bazowy uwzględnia te zmiany, "
                     f"a kandydaci mają jeden układ na całe okno.")
            (baseline_wait, baseline_speed), = self._evaluate([None], EVAL_SEEDS, use_schedule=True)
        else:
            baseline_wait, baseline_speed = static_wait, static_speed
        self.log(f"Bazowy całkowity czas oczekiwania (średnia z {self._runs(EVAL_SEEDS)} przebiegów): {baseline_wait:.3f}")
        start_score = baseline_wait
        if static_wait and abs(control_wait / static_wait - 1) > 0.01:
            self.log(f"UWAGA: ustawienia bazowe zastosowane przez TraCI dają inny wynik ({control_wait:.0f}, "
                     f"{(control_wait / static_wait - 1) * 100:+.1f}% względem programu bazowego).")
            if not self._schedule:
                self.log("Kandydaci są porównywani z wynikiem kontrolnym.")
                start_score = control_wait
        else:
            self.log(f"Kontrola spójności: ustawienia bazowe zastosowane przez TraCI dają ten sam wynik "
                     f"co program bazowy bez zmian w oknie ({control_wait:.0f} vs {static_wait:.0f}).")
        self.best_so_far = start_score
        ref = start_score if start_score else 1.0
        self.progress_signal.emit(0, self.cfg["iterations"], start_score)    # iteracja 0 = wynik początkowy
        times["wynik bazowy"] = lap.lap()
        self.log(f"Czas: przygotowanie {format_duration(times['przygotowanie'])}, wynik bazowy {format_duration(times['wynik bazowy'])}.")
        iter_clock = ActiveClock(self._paused_total)       # czas pojedynczych iteracji (bez odtwarzania w podglądzie)
        train_elapsed, replay_total = [0.0], [0.0]

        iter_scores = []
        state = {"iters": 0, "warned": False}
        report_rows = []
        last_best = {"score": float(start_score), "vector": np.array(start_vector, dtype=float)}

        def evaluate_batch(vectors):
            out = [r[0] for r in self._evaluate(vectors, EVAL_SEEDS)]
            iter_scores.extend(out)
            return out

        last_shown_score = [start_score]

        def on_iteration(it, total, score, best_vector):
            dt = iter_clock.lap()
            train_elapsed[0] += dt
            state["iters"] = it
            self.best_so_far = score
            last_best["score"], last_best["vector"] = float(score), np.array(best_vector, dtype=float)
            self.progress_signal.emit(it, total, score)
            line = (f"[{self.algo_name}] Iteracja {it}/{total} — najlepszy wynik: {score:.0f} "
                    f"({(score / ref - 1) * 100:+.1f}% względem bazowego)")
            row = {"it": it, "best": float(score), "change": (score / ref - 1) * 100,
                   "min": None, "mean": None, "max": None, "better": 0, "n": 0,
                   "dt": dt, "elapsed": train_elapsed[0]}
            if iter_scores:
                sc = np.array(iter_scores)
                row.update(min=float(sc.min()), mean=float(sc.mean()), max=float(sc.max()),
                           better=int((sc < start_score).sum()), n=len(sc))
                line += (f" | oceny w iteracji: min {sc.min():.0f}, śr. {sc.mean():.0f}, maks {sc.max():.0f}"
                         f" | lepszych od bazowego: {int((sc < start_score).sum())}/{len(sc)}")
                if len(sc) >= 3 and np.ptp(sc) == 0 and not state["warned"]:
                    state["warned"] = True
                    self.log("UWAGA: wszystkie oceny w tej iteracji są identyczne — zmiana czasów faz nie wpływa "
                             "na wynik. Sprawdź, czy sygnalizacje są stałoczasowe i czy ruch przejeżdża przez te skrzyżowania.")
                iter_scores.clear()
            line += f" | czas iteracji: {format_duration(dt)} (od startu treningu: {format_duration(train_elapsed[0])})"
            report_rows.append(row)
            self.log(line)
            if self.show_best_each_iter and score < last_shown_score[0]:
                last_shown_score[0] = score
                self.log("  -> odtwarzam aktualnie najlepszy wynik w podglądzie...")
                rp = ActiveClock(self._paused_total)
                replay(best_vector, scenario["preview_end"])
                replay_total[0] += rp.elapsed()
            iter_clock.start()          # następna iteracja liczona od tego momentu (bez odtwarzania)

        self._phase = "search"
        interrupted = False
        try:
            best_vector, best_score = ALGORITHMS[self.algo_name](
                evaluate_batch, len(start_vector), (lo_vec, hi_vec), start_vector, start_score, self.cfg, on_iteration)
        except StopRequested:
            if not self._finish_requested.is_set():
                raise
            # zakończenie na żądanie: bierzemy najlepszy wynik z ukończonych iteracji
            best_vector, best_score = last_best["vector"], last_best["score"]
            interrupted = True
        times["trening"] = lap.lap()
        times["odtwarzanie"] = replay_total[0]
        self.log(f"Trening trwał {format_duration(times['trening'])} ({state['iters']} iteracji, średnio "
                 f"{format_duration(train_elapsed[0] / max(state['iters'], 1))} na iterację"
                 f"{', w tym odtwarzanie w podglądzie ' + format_duration(replay_total[0]) if replay_total[0] else ''}).")
        self._begin_final_phase()       # po zakończeniu na żądanie tworzy nową pulę, żeby dokończyć walidację i zapis

        if interrupted:
            self.log(f"Zakończono na żądanie po {state['iters']} iteracjach — przyjmuję najlepszy dotychczasowy "
                     f"wynik ({best_score:.0f}) i przechodzę do walidacji i zapisu.")
        elif state["iters"] < self.cfg["iterations"]:
            self.log(f"Zatrzymano wcześniej po {state['iters']} iteracjach: najlepszy wynik nie poprawiał się "
                     f"(parametr „Cierpliwość”: {self.cfg['patience']}).")

        # warunek przyjęcia: lepszy od ustawień bieżących o co najmniej MIN_GAIN i potwierdzony na nowych ziarnach
        final_vector, final_score = start_vector, start_score
        accepted = False
        decision = (f"poprawa poniżej progu {MIN_GAIN * 100:.0f}% - zostają ustawienia bazowe "
                    f"(walidacji nie wykonano)")
        if best_score >= start_score * (1 - MIN_GAIN):
            self.log(f"Najlepszy wynik ({best_score:.0f}) nie jest lepszy od bazowego ({start_score:.0f}) "
                     f"o co najmniej {MIN_GAIN * 100:.0f}%, więc zostają ustawienia bazowe. "
                     "Spróbuj większej liczby osobników/iteracji, mniejszego rozrzutu początkowego lub innego algorytmu.")
        else:
            self.log(f"Walidacja na nowych ziarnach {VALIDATION_SEEDS}...")
            if self._schedule:
                (ctrl_v, _), = self._evaluate([None], VALIDATION_SEEDS, use_schedule=True)
                (best_v, _), = self._evaluate([best_vector], VALIDATION_SEEDS)
            else:
                (ctrl_v, _), (best_v, _) = self._evaluate([start_vector, best_vector], VALIDATION_SEEDS)
            if best_v < ctrl_v * (1 - MIN_GAIN):
                self.log(f"Zmiana potwierdzona na nowych ziarnach ({best_v:.0f} vs {ctrl_v:.0f}) — przyjmuję.")
                final_vector, final_score = best_vector, best_score
                accepted = True
                decision = (f"walidacja na ziarnach {VALIDATION_SEEDS}: bazowy {ctrl_v:.0f}, najlepszy {best_v:.0f} "
                            f"({(best_v / ctrl_v - 1) * 100:+.1f}%) - zmiana przyjęta")
            else:
                self.log(f"Zmiana odrzucona po walidacji ({best_v:.0f} vs {ctrl_v:.0f}) — zostają ustawienia bazowe.")
                decision = (f"walidacja na ziarnach {VALIDATION_SEEDS}: bazowy {ctrl_v:.0f}, najlepszy {best_v:.0f} "
                            f"({(best_v / ctrl_v - 1) * 100:+.1f}%) - zmiana odrzucona, zostają ustawienia bazowe")

        times["walidacja"] = lap.lap()
        final_vector = np.round(final_vector, 1)
        final_durations, final_shifts = self._prepare(final_vector)
        self.log(f"Wybrane ustawienia ({self.algo_name}): {final_score:.3f}")
        run_dir = os.path.join(OUTPUT_DIR, run_stamp())    # np. tls_settings/2026-11-08_14-30-12
        layout_path = os.path.join(run_dir, "uklad_zwykly.json")
        save_layout_file(layout_path, "zwykly", window_label, states,
                         [(ws["t0"], ws["t1"], vector_to_durations(layout, final_durations, base_durations))],
                         f"optymalizacja rojowa ({self.algo_name}), tryb zwykły", meta=meta, offsets=final_shifts)
        self.log(f"Zapisano układ świateł dla okna {window_label}: {layout_path}")

        # raport tekstowy w tym samym folderze; zapisywany od razu, a po ocenie końcowej uzupełniany
        report_path = os.path.join(run_dir, "statystyki_optymalizacji.txt")
        report_notes = ["Wyniki to łączny czas oczekiwania pojazdów w oknie (mniej = lepiej), średnia z "
                        f"{self._runs(EVAL_SEEDS)} przebiegów. Kolumny Min, Średnia i Maks opisują oceny wszystkich "
                        "kandydatów w danej iteracji."]
        if interrupted:
            report_notes.append(f"Zakończono na żądanie po {state['iters']} z {self.cfg['iterations']} iteracji: "
                                "wynik pochodzi z najlepszego rozwiązania dotychczas znalezionego.")
        elif state["iters"] < self.cfg["iterations"]:
            report_notes.append(f"Zatrzymano wcześniej po {state['iters']} iteracjach: najlepszy wynik nie poprawiał się "
                                f"(cierpliwość: {self.cfg['patience']}).")
        report_results = [
            ("Najlepszy wynik z treningu", f"{best_score:.0f} ({(best_score / ref - 1) * 100:+.1f}% względem bazowego)"),
            ("Decyzja", decision),
            ("Wybrane ustawienia", "zoptymalizowane" if accepted else "bazowe"),
            ("Wynik wybranych ustawień (ziarna oceny)", f"{final_score:.0f}"),
            ("Plik układu świateł", layout_path),
        ]

        def timing_pairs():
            dts = [r["dt"] for r in report_rows if r.get("dt") is not None]
            pairs = [("Całkowity czas optymalizacji (bez pauz)", format_duration(clock.elapsed()))]
            for key, label in (("przygotowanie", "Przygotowanie (trasy, odczyt programów)"),
                               ("wynik bazowy", "Wynik bazowy"), ("trening", "Trening (wszystkie iteracje)")):
                if key in times:
                    pairs.append((label, format_duration(times[key])))
            if dts:
                pairs.append(("Czas iteracji: średni / najkrótszy / najdłuższy",
                              f"{format_duration(sum(dts) / len(dts))} / {format_duration(min(dts))} / {format_duration(max(dts))}"))
            if times.get("odtwarzanie"):
                pairs.append(("Odtwarzanie w podglądzie (wliczone w trening)", format_duration(times["odtwarzanie"])))
            for key, label in (("walidacja", "Decyzja i walidacja"), ("ocena końcowa", "Ocena końcowa")):
                if key in times:
                    pairs.append((label, format_duration(times[key])))
            return pairs

        def write_report():
            write_text_report(report_path, build_report(
                f"Statystyki optymalizacji rojowej ({self.algo_name}), tryb zwykły",
                report_settings, start_score, report_rows, report_notes, report_results, timings=timing_pairs()))

        write_report()
        self.log(f"Zapisano statystyki optymalizacji: {report_path}")

        (opt_wait, opt_speed), = self._evaluate([final_vector], EVAL_SEEDS)
        self.log(f"Zoptymalizowany czas oczekiwania (średnia z {self._runs(EVAL_SEEDS)} przebiegów): {opt_wait:.3f}, "
                 f"prędkość: {opt_speed * 3.6:.3f} km/h (bazowa: {baseline_speed * 3.6:.3f} km/h)")
        times["ocena końcowa"] = lap.lap()
        change_txt = f" ({(opt_wait / baseline_wait - 1) * 100:+.1f}% względem bazowego)" if baseline_wait else ""
        report_results.append((f"Czas oczekiwania wybranych ustawień (średnia z {self._runs(EVAL_SEEDS)} przebiegów)",
                               f"{opt_wait:.0f}{change_txt}"))
        report_results.append(("Średnia prędkość",
                               f"wybrane {opt_speed * 3.6:.2f} km/h, bazowe {baseline_speed * 3.6:.2f} km/h"))
        write_report()
        self.log(f"Czas optymalizacji: łącznie {format_duration(clock.elapsed())} (przygotowanie "
                 f"{format_duration(times['przygotowanie'])}, wynik bazowy {format_duration(times['wynik bazowy'])}, trening "
                 f"{format_duration(times['trening'])}, walidacja {format_duration(times['walidacja'])}, ocena końcowa "
                 f"{format_duration(times['ocena końcowa'])}); bez końcowego odtwarzania w podglądzie.")
        if self._finish_requested.is_set():
            self.log("Pominięto odtwarzanie finalnej symulacji w podglądzie (zakończono na żądanie).")
        else:
            self.log("Odtwarzam finalną symulację w podglądzie...")
            replay(final_vector, scenario["end_time"])
        return final_vector, final_score, opt_wait, opt_speed