"""Zadania wykonywane w osobnych procesach (ProcessPoolExecutor, tryb spawn).

Celowo bez importów Qt: każdy proces potomny importuje ten moduł od zera,
więc im lżejszy, tym szybszy start puli.
"""
import os
import time

from config import NET_FILE, ACT_PROGRAM_ID
from sumo_utils import start_sumo, close_conn, apply_durations, write_actuated_from_programs
from layout_io import apply_plan
from run_control import get_worker_control
from simulation import run_simulation


def _batch_eval_task(args):
    """Wykonywana w osobnym procesie: pełna symulacja kandydata z danym ziarnem.
    Zwraca (suma czasu oczekiwania, śr. prędkość w m/s)."""
    vector, layout, route_file, end_time, measure_from, seed, base_plan, schedule, shifts = args
    return run_simulation(vector, layout, route_file=route_file, end_time=end_time,
                          measure_from=measure_from, control=get_worker_control(), seed=seed,
                          base_plan=base_plan, schedule=schedule, shifts=shifts)


def _eval_task(args):
    """Wykonywana w osobnym procesie: jedna krótka symulacja od zapisanego stanu.
    Zwraca liczbę sekund stania pojazdów w oknie oceny."""
    candidate, layout, route_file, state_path, seed, window, base_plan = args
    cmd = ["sumo", "-n", NET_FILE, "-r", route_file, "--no-step-log",
           "--seed", str(seed), "--load-state", state_path]
    conn = start_sumo(cmd, "eval")
    try:
        if base_plan:
            apply_plan(conn, base_plan)
        apply_durations(layout, candidate, conn)
        stopped = 0
        control = get_worker_control()
        for _ in range(window):
            if control is not None:
                control.checkpoint()
            conn.simulationStep()
            for veh_id in conn.vehicle.getIDList():
                if conn.vehicle.getSpeed(veh_id) <= 0.1:
                    stopped += 1
        return float(stopped)
    finally:
        close_conn(conn)


def _actuated_eval_task(args):
    """Wykonywana w osobnym procesie: pełna symulacja z programem akomodacyjnym o zadanych parametrach.
    Zwraca (suma czasu oczekiwania, śr. prędkość w m/s)."""
    params, programs, route_file, end_time, measure_from, seed, tmp_dir = args
    os.makedirs(tmp_dir, exist_ok=True)
    path = os.path.join(tmp_dir, f"act_{os.getpid()}_{time.time_ns()}.add.xml")
    write_actuated_from_programs(programs, path, params)
    try:
        return run_simulation(None, None, route_file=route_file, end_time=end_time, measure_from=measure_from,
                              control=get_worker_control(), seed=seed,
                              add_file=path, program_id=ACT_PROGRAM_ID, tls_ids=list(programs))
    finally:
        try:
            os.remove(path)
        except OSError:
            pass