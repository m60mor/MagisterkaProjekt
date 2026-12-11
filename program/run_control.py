"""Wstrzymywanie i anulowanie pracy wątku roboczego oraz procesów potomnych."""
import time
import threading
from concurrent.futures import ProcessPoolExecutor


class StopRequested(Exception):
    """Zgłaszany w wątku roboczym po anulowaniu."""


class RunControl:
    """Wstrzymywanie i anulowanie pracy wątku roboczego. GUI wywołuje pause/resume/cancel,
    a wątek roboczy w kilku miejscach wywołuje checkpoint()."""

    def __init__(self, running=None, cancelled=None):
        # zdarzenia z multiprocessing pozwalają wstrzymywać i anulować także procesy potomne
        if running is None:
            running = threading.Event()
            running.set()
        if cancelled is None:
            cancelled = threading.Event()
        self._running, self._cancelled = running, cancelled
        self._paused_total = 0.0          # łączny czas pauzy [s], żeby pomiary czasu go pomijały
        self._pause_started = None

    def shared_events(self):
        return self._running, self._cancelled

    def pause(self):
        if self._running.is_set() and self._pause_started is None:
            self._pause_started = time.monotonic()
        self._running.clear()

    def _end_pause(self):
        if self._pause_started is not None:
            self._paused_total += time.monotonic() - self._pause_started
            self._pause_started = None

    def resume(self):
        self._end_pause()
        self._running.set()

    def cancel(self):
        self._cancelled.set()
        self._end_pause()
        self._running.set()        # budzi wątek, który czeka na wznowienie

    def paused_time(self):
        """Łączny czas spędzony w pauzie [s] (z trwającą pauzą włącznie)."""
        extra = time.monotonic() - self._pause_started if self._pause_started is not None else 0.0
        return self._paused_total + extra

    @property
    def paused(self):
        return not self._running.is_set()

    def checkpoint(self):
        """Blokuje na czas pauzy, a po anulowaniu zgłasza StopRequested.
        Zwraca True, jeśli była pauza (wtedy warto wyzerować licznik tempa podglądu)."""
        was_paused = False
        while not self._running.is_set():
            was_paused = True
            self._running.wait(0.1)
        if self._cancelled.is_set():
            raise StopRequested()
        return was_paused


_WORKER_CONTROL = None      # RunControl w procesie potomnym (ustawiany przez _init_worker)


def _init_worker(running, cancelled):
    global _WORKER_CONTROL
    _WORKER_CONTROL = RunControl(running, cancelled)


def get_worker_control():
    """Zawsze używaj tej funkcji zamiast `from run_control import _WORKER_CONTROL`
    (import zmiennej skopiowałby wartość None z chwili importu)."""
    return _WORKER_CONTROL


class ActiveClock:
    """Zegar mierzący czas pracy bez czasu pauzy. paused_total_fn zwraca łączny czas pauzy do tej pory
    (np. RunControl.paused_time). start() rozpoczyna odcinek, lap() zwraca jego długość i zaczyna następny."""

    def __init__(self, paused_total_fn):
        self._paused = paused_total_fn
        self.start()

    def start(self):
        self.t0, self.p0 = time.monotonic(), self._paused()

    def elapsed(self):
        return (time.monotonic() - self.t0) - (self._paused() - self.p0)

    def lap(self):
        now, paused = time.monotonic(), self._paused()
        dt = (now - self.t0) - (paused - self.p0)
        self.t0, self.p0 = now, paused
        return dt


def make_pool(ctx, n_processes, control):
    """Pula procesów, której zadania reagują na pauzę i anulowanie z procesu głównego."""
    return ProcessPoolExecutor(max_workers=n_processes, mp_context=ctx,
                               initializer=_init_worker, initargs=control.shared_events())


class FinishableMixin:
    """Zakończenie na żądanie dla workerów optymalizacji: przerywa trening natychmiast (także w trakcie
    iteracji), ale pozwala dokończyć decyzję o przyjęciu, walidację i zapis wyników z najlepszego
    dotychczasowego rozwiązania. Wymaga atrybutów: control, _pool, _ctx, n_processes i metody log().
    Fazy: setup -> search -> final; w fazie final zakończenie jest już w toku, więc prośba jest ignorowana."""

    def _init_finish(self):
        self._finish_requested = threading.Event()
        self._finish_lock = threading.Lock()
        self._phase = "setup"
        self._abort = False
        self._paused_acc = 0.0          # czas pauzy z poprzednich obiektów RunControl (po wymianie przy zakończeniu)

    def _paused_total(self):
        """Łączny czas pauzy w tym workerze; do ActiveClock."""
        return self._paused_acc + self.control.paused_time()

    def request_finish(self):
        with self._finish_lock:
            if self._phase == "final":
                self.log("Optymalizacja już się kończy — wyniki zostaną zapisane.")
                return False
            self._finish_requested.set()
            self.control.cancel()
            return True

    def request_abort(self):
        """Natychmiastowe przerwanie, także w trakcie walidacji i obliczeń końcowych."""
        with self._finish_lock:
            self._abort = True
            self.control.cancel()

    def _begin_final_phase(self):
        """Po treningu. Jeśli zażądano zakończenia, dotychczasowe zdarzenia sterujące są już anulowane,
        więc tworzy nowe i nową pulę procesów, żeby dokończyć walidację i zapis."""
        with self._finish_lock:
            self._phase = "final"
            if self._finish_requested.is_set():
                if self._pool is not None:
                    self._pool.shutdown(wait=False, cancel_futures=True)
                self._paused_acc += self.control.paused_time()
                running = self._ctx.Event()
                running.set()
                self.control = RunControl(running, self._ctx.Event())
                if self._abort:
                    self.control.cancel()
                self._pool = make_pool(self._ctx, self.n_processes, self.control)