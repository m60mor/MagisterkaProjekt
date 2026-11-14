"""Worker: optymalizacja parametrów sygnalizacji akomodacyjnej algorytmem rojowym.

Szukane są jedne parametry dla całej sieci (min/maks. zielone, min. bezwzględne zielone, max-gap,
detector-gap, passing-time). Każdy kandydat to osobny program akomodacyjny zapisany do pliku
i oceniony w pełnych symulacjach okna godzin (ten sam schemat co w trybie zwykłym: ziarna oceny,
próg MIN_GAIN, walidacja na nowych ziarnach).
"""
import os
import json
import datetime
import multiprocessing as mp

import numpy as np
from PySide6.QtCore import QThread, Signal

from config import (NET_FILE, OUTPUT_DIR, EVAL_SEEDS, VALIDATION_SEEDS, MIN_GAIN,
                    ACT_PARAM_BOUNDS, ACT_TMP_DIR)
from sumo_utils import (start_sumo, close_conn, read_program_snapshot, is_actuatable_phase,
                        format_time_of_day, run_stamp)
from run_control import RunControl, StopRequested, make_pool, FinishableMixin, ActiveClock
from algorithms import ALGORITHMS, describe_algo_params
from layout_io import apply_plan, check_plan_against_net, build_run_plan
from demand import generate_window_scenarios
from report import build_report, write_text_report, format_duration
from workers.tasks import _actuated_eval_task, _batch_eval_task

SCALE = 100.0    # wektor poszukiwań: każdy parametr w % swojego zakresu (0-100), więc rozrzut jest porównywalny


def _fmt(params):
    return ", ".join(f"{k}={v:g}" for k, v in params.items())


class ActuatedOptimizationWorker(FinishableMixin, QThread):
    log_signal = Signal(str)
    progress_signal = Signal(int, int, float)
    finished_signal = Signal(object)          # słownik parametrów (bez zmian, jeśli nie znaleziono lepszych) albo None

    def __init__(self, algo_name, n_individuals, n_iterations, n_processes, noise, patience,
                 start_params, window_spec, tls_candidates, algo_params=None):
        super().__init__()
        self.algo_name = algo_name
        self.cfg = {"n": n_individuals, "iterations": n_iterations, "noise": noise,
                    "n_random": 1, "patience": patience}
        self.cfg.update(algo_params or {})        # parametry wybranego algorytmu z interfejsu
        self.n_processes = n_processes
        self.start_params = start_params
        self.window_spec = window_spec
        self.tls_candidates = tls_candidates
        self._ctx = mp.get_context("spawn")
        running = self._ctx.Event()
        running.set()
        self.control = RunControl(running, self._ctx.Event())
        self._init_finish()             # zakończenie na żądanie (przycisk „Zakończ”)
        self.best_so_far = None
        self._pool = None
        self._scenario = None
        self._programs = {}
        self._base_plan = None
        self._base_shifts = {}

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
        self.finished_signal.emit(result)

    # ---------- wektor <-> parametry ----------

    @staticmethod
    def _to_params(x):
        return {key: round(lo + float(np.clip(v, 0.0, SCALE)) / SCALE * (hi - lo), 2)
                for v, (key, lo, hi) in zip(x, ACT_PARAM_BOUNDS)}

    @staticmethod
    def _to_vector(params):
        return np.clip(np.array([(float(params[key]) - lo) / (hi - lo) * SCALE
                                 for key, lo, hi in ACT_PARAM_BOUNDS]), 0.0, SCALE)

    # ---------- oceny ----------

    def _evaluate(self, vectors, seeds):
        """Pełne symulacje (kandydat x plik tras x ziarno) rozdzielane między procesy.
        Wynik kandydata = średni sumaryczny czas oczekiwania ze wszystkich przebiegów."""
        self.control.checkpoint()
        sc = self._scenario
        tasks = []
        for v in vectors:
            params = self._to_params(v)
            for rf in sc["route_files"]:
                for seed in seeds:
                    tasks.append((params, self._programs, rf, sc["end_time"], sc["measure_from"], seed, ACT_TMP_DIR))
        results = list(self._pool.map(_actuated_eval_task, tasks))
        k = len(seeds) * len(sc["route_files"])
        return [float(np.mean([r[0] for r in results[i * k:(i + 1) * k]])) for i in range(len(vectors))]

    def _fixed_time_baseline(self, seeds):
        """Wynik wersji stałoczasowej (program z sieci albo układ z pliku) — tylko do porównania."""
        sc = self._scenario
        tasks = [(None, None, rf, sc["end_time"], sc["measure_from"], seed, self._base_plan, None,
                  (self._base_shifts or None))
                 for rf in sc["route_files"] for seed in seeds]
        results = list(self._pool.map(_batch_eval_task, tasks))
        return float(np.mean([r[0] for r in results]))

    # ---------- przebieg ----------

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
        self._scenario = scenario
        window_label = f"{format_time_of_day(ws['t0'])}-{format_time_of_day(ws['t1'])}"
        self.control.checkpoint()

        plan = ws.get("plan")
        conn = start_sumo(["sumo", "-n", NET_FILE, "-r", scenario["route_file"], "--no-step-log"], "actopt_setup")
        try:
            known = set(conn.trafficlight.getIDList())
            tls_ids = [t for t in self.tls_candidates if t in known]
            if not tls_ids:
                self.log("Nie znaleziono sygnalizacji sterujących ruchem samochodowym.")
                return None
            self.log(f"Skrzyżowania: {tls_ids}")

            if plan is not None:
                net_states, _ = read_program_snapshot(conn, tls_ids)
                usable, errors, warnings = check_plan_against_net(plan, net_states, tls_ids)
                for w_ in warnings:
                    self.log("UWAGA: " + w_)
                if errors:
                    for e in errors:
                        self.log("BŁĄD układu świateł: " + e)
                    return None
                self._base_plan, schedule = build_run_plan(plan, usable, ws["t0"], ws["t1"],
                                                           scenario["clock_offset"])
                apply_plan(conn, self._base_plan)
                self._base_shifts = {t: v for t, v in plan.offsets.items() if t in usable}
                self.log(f"Układ świateł z pliku: {plan.describe()}")
                if schedule:
                    self.log("UWAGA: układ z pliku zmienia się w oknie — oceny używają układu z początku okna.")
            states, durations = read_program_snapshot(conn, tls_ids)
        finally:
            close_conn(conn)

        self._programs = {tid: list(zip(states[tid], durations[tid])) for tid in tls_ids}
        n_act = sum(1 for phases in self._programs.values() for st, _d in phases if is_actuatable_phase(st))
        if n_act == 0:
            self.log("Brak faz zielonych, które mogłyby być akomodacyjne.")
            return None
        self.log(f"Faz akomodacyjnych: {n_act}; algorytm: {self.algo_name}")

        self._pool = make_pool(self._ctx, self.n_processes, self.control)
        self.log(f"Procesy równoległe: {self.n_processes}; ziarna ruchu: {scenario['seeds']}, "
                 f"ziarna oceny: {EVAL_SEEDS}, ziarna walidacji: {VALIDATION_SEEDS} "
                 f"(przebiegów na kandydata: {len(EVAL_SEEDS) * len(scenario['route_files'])})")

        report_settings = [
            ("Data i godzina uruchomienia", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            ("Algorytm", self.algo_name),
            ("Parametry algorytmu", describe_algo_params(self.algo_name, self.cfg)),
            ("Liczba osobników", self.cfg["n"]),
            ("Liczba iteracji (maks.)", self.cfg["iterations"]),
            ("Cierpliwość", self.cfg["patience"]),
            ("Rozrzut początkowy [% zakresu]", self.cfg["noise"]),
            ("Procesy równoległe", self.n_processes),
            ("Okno godzin", window_label),
            ("Rozgrzewka", f"{ws['warmup'] / 60:.0f} min"),
            ("Mnożnik natężenia", f"{ws['multiplier']:.2f}"),
            ("Ziarna ruchu", scenario["seeds"]),
            ("Ziarna oceny", EVAL_SEEDS),
            ("Ziarna walidacji", VALIDATION_SEEDS),
            ("Przebiegów na kandydata", len(EVAL_SEEDS) * len(scenario["route_files"])),
            ("Próg poprawy (MIN_GAIN)", f"{MIN_GAIN * 100:.0f}%"),
            ("Parametry startowe", _fmt(self.start_params)),
            ("Układ bazowy", plan.describe() if plan is not None else "programy świateł z sieci"),
        ]
        x0 = self._to_vector(self.start_params)
        times["przygotowanie"] = lap.lap()
        self.log("Liczę wynik bazowy...")
        fixed = self._fixed_time_baseline(EVAL_SEEDS)
        start_score, = self._evaluate([x0], EVAL_SEEDS)
        rel = f" ({(start_score / fixed - 1) * 100:+.1f}% względem stałoczasowej)" if fixed else ""
        self.log(f"Stałoczasowa (bazowa): {fixed:.0f}; akomodacyjna z obecnymi parametrami "
                 f"({_fmt(self._to_params(x0))}): {start_score:.0f}{rel}")
        times["wynik bazowy"] = lap.lap()
        self.log(f"Czas: przygotowanie {format_duration(times['przygotowanie'])}, wynik bazowy {format_duration(times['wynik bazowy'])}.")
        iter_clock = ActiveClock(self._paused_total)       # czas pojedynczych iteracji
        train_elapsed = [0.0]
        self.best_so_far = start_score
        ref = start_score if start_score else 1.0

        iter_scores = []
        iters_done = [0]
        last_best = {"score": float(start_score), "vector": np.array(x0, dtype=float)}
        report_rows = []
        report_params = []

        def evaluate_batch(vectors):
            out = self._evaluate(vectors, EVAL_SEEDS)
            iter_scores.extend(out)
            return out

        def on_iteration(it, total, score, best_vec):
            dt = iter_clock.lap()
            train_elapsed[0] += dt
            self.best_so_far = score
            iters_done[0] = it
            last_best["score"], last_best["vector"] = float(score), np.array(best_vec, dtype=float)
            self.progress_signal.emit(it, total, score)
            line = (f"[{self.algo_name}] Iteracja {it}/{total} — najlepszy wynik: {score:.0f} "
                    f"({(score / ref - 1) * 100:+.1f}% względem startowego)")
            row = {"it": it, "best": float(score), "change": (score / ref - 1) * 100,
                   "min": None, "mean": None, "max": None, "better": 0, "n": 0,
                   "dt": dt, "elapsed": train_elapsed[0]}
            if iter_scores:
                sc = np.array(iter_scores)
                row.update(min=float(sc.min()), mean=float(sc.mean()), max=float(sc.max()),
                           better=int((sc < start_score).sum()), n=len(sc))
                line += (f" | oceny w iteracji: min {sc.min():.0f}, śr. {sc.mean():.0f}, maks {sc.max():.0f}"
                         f" | lepszych od startowego: {int((sc < start_score).sum())}/{len(sc)}")
                iter_scores.clear()
            line += f" | czas iteracji: {format_duration(dt)} (od startu treningu: {format_duration(train_elapsed[0])})"
            report_rows.append(row)
            report_params.append(f"Iteracja {it}: " + _fmt(self._to_params(best_vec)))
            self.log(line)
            self.log("     parametry: " + _fmt(self._to_params(best_vec)))

        dims = len(x0)
        self._phase = "search"
        interrupted = False
        try:
            best_vec, best_score = ALGORITHMS[self.algo_name](
                evaluate_batch, dims, (np.zeros(dims), np.full(dims, SCALE)), x0, start_score, self.cfg, on_iteration)
        except StopRequested:
            if not self._finish_requested.is_set():
                raise
            # zakończenie na żądanie: bierzemy najlepszy wynik z ukończonych iteracji
            best_vec, best_score = last_best["vector"], last_best["score"]
            interrupted = True
        times["trening"] = lap.lap()
        self.log(f"Trening trwał {format_duration(times['trening'])} ({iters_done[0]} iteracji, średnio "
                 f"{format_duration(train_elapsed[0] / max(iters_done[0], 1))} na iterację).")
        self._begin_final_phase()       # po zakończeniu na żądanie tworzy nową pulę, żeby dokończyć walidację i zapis
        if interrupted:
            self.log(f"Zakończono na żądanie po {iters_done[0]} iteracjach — przyjmuję najlepszy dotychczasowy "
                     f"wynik ({best_score:.0f}) i przechodzę do walidacji i zapisu.")

        # warunek przyjęcia: lepszy od parametrów startowych o co najmniej MIN_GAIN i potwierdzony na nowych ziarnach
        final_vec, final_score, accepted = x0, start_score, False
        if best_score >= start_score * (1 - MIN_GAIN):
            self.log(f"Najlepszy wynik ({best_score:.0f}) nie jest lepszy od startowego ({start_score:.0f}) "
                     f"o co najmniej {MIN_GAIN * 100:.0f}%, więc zostają parametry startowe.")
            decision = (f"poprawa poniżej progu {MIN_GAIN * 100:.0f}% - zostają parametry startowe "
                        f"(walidacji nie wykonano)")
        else:
            self.log(f"Walidacja na nowych ziarnach {VALIDATION_SEEDS}...")
            ctrl_v, best_v = self._evaluate([x0, best_vec], VALIDATION_SEEDS)
            if best_v < ctrl_v * (1 - MIN_GAIN):
                self.log(f"Zmiana potwierdzona na nowych ziarnach ({best_v:.0f} vs {ctrl_v:.0f}) — przyjmuję.")
                final_vec, final_score, accepted = best_vec, best_score, True
                decision = (f"walidacja na ziarnach {VALIDATION_SEEDS}: startowe {ctrl_v:.0f}, najlepsze {best_v:.0f} "
                            f"({(best_v / ctrl_v - 1) * 100:+.1f}%) - zmiana przyjęta")
            else:
                self.log(f"Zmiana odrzucona po walidacji ({best_v:.0f} vs {ctrl_v:.0f}) — zostają parametry startowe.")
                decision = (f"walidacja na ziarnach {VALIDATION_SEEDS}: startowe {ctrl_v:.0f}, najlepsze {best_v:.0f} "
                            f"({(best_v / ctrl_v - 1) * 100:+.1f}%) - zmiana odrzucona, zostają parametry startowe")

        times["walidacja"] = lap.lap()
        if accepted:
            final_params = self._to_params(final_vec)
        else:
            final_params = {k: round(float(self.start_params[k]), 2) for k, _lo, _hi in ACT_PARAM_BOUNDS}
        self.log(f"Wybrane parametry ({self.algo_name}): {_fmt(final_params)}")

        run_dir = os.path.join(OUTPUT_DIR, run_stamp())
        os.makedirs(run_dir, exist_ok=True)
        path = os.path.join(run_dir, "parametry_akomodacyjne.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"format": "sumo_optimizer_actuated_params", "version": 1,
                       "algorithm": self.algo_name, "window": window_label,
                       "traffic_seeds": scenario["seeds"], "accepted": accepted,
                       "params": final_params, "start_params": {k: float(v) for k, v in self.start_params.items()},
                       "scores": {"fixed_time": fixed, "start": start_score, "final": final_score}},
                      f, indent=1, ensure_ascii=False)
        self.log(f"Zapisano parametry: {path}")

        # raport tekstowy w tym samym folderze; zapisywany od razu, a po ocenie końcowej uzupełniany
        report_path = os.path.join(run_dir, "statystyki_optymalizacji.txt")
        report_notes = ["Wyniki to łączny czas oczekiwania pojazdów w oknie (mniej = lepiej), średnia z "
                        f"{len(EVAL_SEEDS) * len(scenario['route_files'])} przebiegów. Kolumny Min, Średnia i Maks "
                        "opisują oceny wszystkich kandydatów w danej iteracji."]
        if interrupted:
            report_notes.append(f"Zakończono na żądanie po {iters_done[0]} z {self.cfg['iterations']} iteracji: "
                                "wynik pochodzi z najlepszego rozwiązania dotychczas znalezionego.")
        report_results = [
            ("Wynik stałoczasowej (bazowej)", f"{fixed:.0f}"),
            ("Wynik akomodacyjnej z parametrami startowymi", f"{start_score:.0f}"),
            ("Najlepszy wynik z treningu", f"{best_score:.0f} ({(best_score / ref - 1) * 100:+.1f}% względem startowego)"),
            ("Decyzja", decision),
            ("Wybrane parametry", _fmt(final_params)),
            ("Plik parametrów", path),
        ]

        def timing_pairs():
            dts = [r["dt"] for r in report_rows if r.get("dt") is not None]
            pairs = [("Całkowity czas optymalizacji (bez pauz)", format_duration(clock.elapsed()))]
            for key, label in (("przygotowanie", "Przygotowanie (trasy, odczyt programów)"),
                               ("wynik bazowy", "Wynik bazowy (stałoczasowa i startowa)"), ("trening", "Trening (wszystkie iteracje)")):
                if key in times:
                    pairs.append((label, format_duration(times[key])))
            if dts:
                pairs.append(("Czas iteracji: średni / najkrótszy / najdłuższy",
                              f"{format_duration(sum(dts) / len(dts))} / {format_duration(min(dts))} / {format_duration(max(dts))}"))
            for key, label in (("walidacja", "Decyzja i walidacja"), ("ocena końcowa", "Ocena końcowa")):
                if key in times:
                    pairs.append((label, format_duration(times[key])))
            return pairs

        def write_report():
            write_text_report(report_path, build_report(
                f"Statystyki optymalizacji parametrów akomodacyjnych ({self.algo_name})",
                report_settings, start_score, report_rows, report_notes, report_results,
                extras=report_params, extras_title="Najlepsze parametry po każdej iteracji",
                baseline_label="Wynik startowy akomodacyjnej (iteracja 0)", timings=timing_pairs()))

        write_report()
        self.log(f"Zapisano statystyki optymalizacji: {report_path}")

        final_eval, = self._evaluate([final_vec], EVAL_SEEDS)
        times["ocena końcowa"] = lap.lap()
        rel = f" ({(final_eval / fixed - 1) * 100:+.1f}% względem stałoczasowej)" if fixed else ""
        self.log(f"Wynik końcowy akomodacyjnej (średnia z {len(EVAL_SEEDS) * len(scenario['route_files'])} przebiegów): "
                 f"{final_eval:.0f}{rel}")
        report_results.append((f"Wynik końcowy akomodacyjnej (średnia z {len(EVAL_SEEDS) * len(scenario['route_files'])} przebiegów)",
                               f"{final_eval:.0f}{rel}"))
        write_report()
        self.log(f"Czas optymalizacji: łącznie {format_duration(clock.elapsed())} (przygotowanie "
                 f"{format_duration(times['przygotowanie'])}, wynik bazowy {format_duration(times['wynik bazowy'])}, trening "
                 f"{format_duration(times['trening'])}, walidacja {format_duration(times['walidacja'])}, ocena końcowa "
                 f"{format_duration(times['ocena końcowa'])}).")
        return final_params