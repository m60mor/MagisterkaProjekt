"""Okno główne: zakładki Optymalizacja Rojowa, Optymalizacja Akomodacyjna oraz Mapa i blokady."""
import os
import math

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QSpinBox, QDoubleSpinBox,
    QPushButton, QTextEdit, QCheckBox, QGroupBox, QFormLayout, QTabWidget, QTableWidgetItem,
    QLabel, QMessageBox, QFileDialog, QStackedWidget, QSplitter, QScrollArea, QTableWidget, QAbstractItemView,
    QHeaderView, QTimeEdit
)
from PySide6.QtCore import Qt, QTime

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from config import BIN_SECONDS, OUTPUT_DIR, SCRIPT_DIR, NET_FILE
from sumo_utils import format_time_of_day
from scenario import Scenario, KIND_BLOCK, KIND_NARROW, KIND_LABELS, save_scenario, load_scenario
from algorithms import ALGORITHMS
from layout_io import load_layout_files, collect_layout_paths
from workers.batch_worker import BatchOptimizationWorker
from workers.continuous_worker import ContinuousWorker
from workers.actuated_worker import ActuatedWorker
from workers.actuated_opt_worker import ActuatedOptimizationWorker
from workers.map_worker import MapSimulationWorker
from gui.net_view import NetworkView
from gui.demand_panel import DemandPanel
from gui.algo_params import AlgoParamsPanel
from gui.tables import make_time_table, reset_time_table, make_speed_combo


class MainWindow(QMainWindow):
    def __init__(self, geom):
        super().__init__()
        self.geom = geom
        self.batch_worker = None
        self.continuous_worker = None
        self.actuated_worker = None
        self.actopt_worker = None
        self._swarm_active = False
        self._swarm_running_mode = None
        self._act_active = False
        self._act_opt_active = False
        self.map_worker = None
        self._map_active = False
        self.map_scenario = Scenario()
        self.map_selected = None
        self.layout_plan = None
        self._plan_labels = []
        self._plan_clear_buttons = []
        self.setWindowTitle("Optymalizacja sygnalizacji świetlnej — SUMO")
        self.resize(1500, 980)

        central = QWidget()
        self.setCentralWidget(central)
        outer_layout = QVBoxLayout(central)

        self.tabs = QTabWidget()
        outer_layout.addWidget(self.tabs)
        self.tabs.addTab(self._build_swarm_tab(), "Optymalizacja Rojowa")
        self.tabs.addTab(self._build_actuated_tab(), "Optymalizacja Akomodacyjna")
        self.tabs.addTab(self._build_map_tab(), "Mapa i blokady")

        # dane o natężeniu wczytane w jednej zakładce są od razu dostępne w drugiej
        self.swarm_demand.profile_loaded.connect(self.act_demand.set_profile)
        self.act_demand.profile_loaded.connect(self.swarm_demand.set_profile)
        for src in (self.swarm_demand, self.act_demand):
            src.profile_loaded.connect(self.map_demand.set_profile)
        self.map_demand.profile_loaded.connect(self.swarm_demand.set_profile)
        self.map_demand.profile_loaded.connect(self.act_demand.set_profile)
        self._on_swarm_mode_changed()

    # ---------------- Optymalizacja Rojowa ----------------

    def _build_swarm_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Tryb optymalizacji:"))
        self.swarm_mode_combo = QComboBox()
        self.swarm_mode_combo.addItem("Zwykły — iteracje i czas oczekiwania", "normal")
        self.swarm_mode_combo.addItem("Ciągły — dostrajanie w tabeli czasu", "continuous")
        self.swarm_mode_combo.currentIndexChanged.connect(self._on_swarm_mode_changed)
        mode_row.addWidget(self.swarm_mode_combo, 1)
        layout.addLayout(mode_row)

        # --- parametry wspólne i zależne od trybu ---
        controls_box = QGroupBox("Parametry optymalizacji")
        form = QFormLayout()
        self.swarm_form = form

        self.algo_combo = QComboBox()
        self.algo_combo.addItems(ALGORITHMS.keys())
        self.swarm_algo_params = AlgoParamsPanel(self.algo_combo)     # przycisk otwierający modalne okno parametrów
        algo_row = QHBoxLayout()
        algo_row.addWidget(self.algo_combo, 1)
        algo_row.addWidget(self.swarm_algo_params)
        form.addRow("Algorytm:", algo_row)

        self.swarm_n_spin = QSpinBox()
        self.swarm_n_spin.setRange(2, 100)
        form.addRow("Liczba osobników:", self.swarm_n_spin)

        self.swarm_iter_spin = QSpinBox()
        self.swarm_iter_spin.setRange(1, 200)
        form.addRow("Liczba iteracji:", self.swarm_iter_spin)

        self.swarm_processes_spin = QSpinBox()
        max_proc = os.cpu_count() or 4
        self.swarm_processes_spin.setRange(1, max_proc)
        self.swarm_processes_spin.setValue(max(1, max_proc - 2))   # zostaw rdzenie dla podglądu i okna
        self.swarm_processes_spin.setToolTip("Ile symulacji liczy się jednocześnie (każdy kandydat na 2 ziarnach).")
        form.addRow("Procesy równoległe:", self.swarm_processes_spin)

        self.bound_lo_spin = QDoubleSpinBox()
        self.bound_lo_spin.setRange(1, 300)
        self.bound_lo_spin.setValue(10)
        form.addRow("Min. czas fazy (s):", self.bound_lo_spin)

        self.bound_hi_spin = QDoubleSpinBox()
        self.bound_hi_spin.setRange(1, 300)
        self.bound_hi_spin.setValue(60)
        form.addRow("Maks. czas fazy (s):", self.bound_hi_spin)

        self.noise_spin = QDoubleSpinBox()
        self.noise_spin.setRange(0.5, 30.0)
        self.noise_spin.setSuffix(" s")
        self.noise_spin.setToolTip("O ile sekund wolno zmienić fazy na losowo wybranych skrzyżowaniach w populacji startowej.")
        form.addRow("Rozrzut początkowy:", self.noise_spin)

        self.swarm_speed_combo = make_speed_combo(60)
        form.addRow("Tempo podglądu:", self.swarm_speed_combo)

        # tylko tryb zwykły
        self.patience_spin = QSpinBox()
        self.patience_spin.setRange(0, 100)
        self.patience_spin.setValue(8)
        self.patience_spin.setToolTip("Po ilu iteracjach bez poprawy zatrzymać optymalizację (0 = nigdy).")
        form.addRow("Cierpliwość (iteracje bez poprawy):", self.patience_spin)

        self.show_best_checkbox = QCheckBox("Odtwarzaj najlepszy wynik w podglądzie po każdej poprawie")
        self.show_best_checkbox.setChecked(True)
        form.addRow("", self.show_best_checkbox)

        self.coord_combo = QComboBox()
        self.coord_combo.addItem("Tylko czasy faz", "none")
        self.coord_combo.addItem("Czasy faz + przesunięcia cykli", "both")
        self.coord_combo.addItem("Tylko przesunięcia cykli", "offsets")
        self.coord_combo.setToolTip(
            "Koordynacja skrzyżowań (zielona fala). Przesunięcie cyklu = w której sekundzie swojego cyklu jest "
            "sygnalizacja na starcie symulacji.\n"
            "• Czasy faz + przesunięcia: długość cyklu każdego skrzyżowania zostaje stała (zmienia się tylko podział "
            "zielonego), żeby przesunięcia nie rozjeżdżały się w czasie.\n"
            "• Tylko przesunięcia: czasy faz bez zmian (np. po wczytaniu układu z wcześniejszej optymalizacji).\n"
            "Koordynacja ma sens przy wspólnym cyklu skrzyżowań.")
        form.addRow("Koordynacja skrzyżowań:", self.coord_combo)

        # tylko tryb ciągły
        self.opt_interval_spin = QSpinBox()
        self.opt_interval_spin.setRange(60, 7200)
        self.opt_interval_spin.setValue(900)
        self.opt_interval_spin.setSuffix(" s")
        form.addRow("Co ile dostrajać światła:", self.opt_interval_spin)

        self.eval_window_spin = QSpinBox()
        self.eval_window_spin.setRange(10, 900)
        self.eval_window_spin.setValue(300)
        self.eval_window_spin.setSuffix(" s")
        form.addRow("Okno oceny kandydata:", self.eval_window_spin)

        controls_box.setLayout(form)
        self._mode_widgets = {"normal": [self.patience_spin, self.show_best_checkbox, self.coord_combo],
                              "continuous": [self.opt_interval_spin, self.eval_window_spin]}

        self.swarm_demand = DemandPanel()
        top_row = QHBoxLayout()
        top_row.addWidget(controls_box, 2)
        top_row.addWidget(self.swarm_demand, 3)
        layout.addLayout(top_row)

        # --- układ świateł z pliku (opcjonalny): zastępuje programy z sieci jako układ bazowy ---
        layout.addLayout(self._make_plan_row())

        # --- przyciski ---
        buttons_row = QHBoxLayout()
        self.swarm_start_button = QPushButton("Uruchom optymalizację")
        self.swarm_start_button.clicked.connect(self.start_swarm)
        buttons_row.addWidget(self.swarm_start_button, 3)
        self.swarm_pause_button = QPushButton("Wstrzymaj")
        self.swarm_pause_button.clicked.connect(self.pause_swarm_clicked)
        buttons_row.addWidget(self.swarm_pause_button, 1)
        self.swarm_finish_button = QPushButton("Zakończ")
        self.swarm_finish_button.setToolTip("Przerywa trening od razu, wybiera najlepszy dotychczasowy wynik i zapisuje go tak jak "
                                            "wyniki końcowe (z walidacją i raportem; w trybie ciągłym zapisuje zebrane układy).")
        self.swarm_finish_button.clicked.connect(self.finish_swarm_clicked)
        buttons_row.addWidget(self.swarm_finish_button, 1)
        layout.addLayout(buttons_row)

        # --- strona trybu zwykłego: podgląd + wykres iteracja/czas oczekiwania ---
        page_normal = QWidget()
        pl = QHBoxLayout(page_normal)
        pl.setContentsMargins(0, 0, 0, 0)
        self.batch_view = NetworkView(self.geom, "Podgląd symulacji")
        self.batch_view.set_tls(self.geom.car_tls_ids)
        self.batch_figure = Figure(figsize=(5, 3))
        self.batch_canvas = FigureCanvasQTAgg(self.batch_figure)
        self.batch_ax = self.batch_figure.add_subplot(111)
        self._reset_batch_chart()
        pl.addWidget(self.batch_view, 3)
        pl.addWidget(self.batch_canvas, 2)

        # --- strona trybu ciągłego: dwa widoki + tabela czasu ---
        page_cont = QWidget()
        cl = QVBoxLayout(page_cont)
        cl.setContentsMargins(0, 0, 0, 0)
        self.opt_view = NetworkView(self.geom, "Zoptymalizowana")
        self.base_view = NetworkView(self.geom, "Bazowa")
        for v in (self.opt_view, self.base_view):
            v.set_tls(self.geom.car_tls_ids)
        self.opt_view.viewChanged.connect(self.base_view.set_view)
        self.base_view.viewChanged.connect(self.opt_view.set_view)
        views_row = QHBoxLayout()
        views_row.addWidget(self.opt_view)
        views_row.addWidget(self.base_view)
        cl.addLayout(views_row, 3)
        self.day_table = make_time_table("Optym.", "Bazowa")
        cl.addWidget(self.day_table, 2)

        self.swarm_stack = QStackedWidget()
        self.swarm_stack.addWidget(page_normal)
        self.swarm_stack.addWidget(page_cont)
        layout.addWidget(self.swarm_stack, 1)

        self.swarm_log_output = QTextEdit()
        self.swarm_log_output.setReadOnly(True)
        self.swarm_log_output.setMaximumHeight(120)
        layout.addWidget(self.swarm_log_output)

        self.swarm_demand.changed.connect(self._refresh_swarm_buttons)
        return widget

    def _make_plan_row(self, clear_text="Wyczyść", compact=False):
        """Wiersz wczytywania układu świateł z pliku. Układ jest wspólny dla wszystkich zakładek.
        compact: układ pionowy do wąskiego panelu bocznego."""
        title = QLabel("Układ świateł z pliku:")
        load = QPushButton("Wczytaj plik(i)…")
        load.setToolTip("Plik zapisany przez aplikację (uklad_zwykly.json / uklad_ciagly.json) albo jeden "
                        "lub kilka plików pojedynczych sygnalizacji. Staje się układem bazowym.")
        load.clicked.connect(self.load_layout_clicked)
        folder = QPushButton("Wczytaj folder…")
        folder.setToolTip("Folder uruchomienia z tls_settings (np. 2026-11-08_14-30-12). Jeśli jest w nim plik "
                          "uklad_*.json, zostanie użyty on; w przeciwnym razie wszystkie pliki sygnalizacji.")
        folder.clicked.connect(self.load_layout_folder_clicked)
        clear = QPushButton(clear_text)
        clear.clicked.connect(self.clear_layout_clicked)
        label = QLabel("")
        if compact:
            label.setWordWrap(True)
            row = QVBoxLayout()
            row.addWidget(title)
            buttons = QHBoxLayout()
            for b in (load, folder, clear):
                buttons.addWidget(b)
            row.addLayout(buttons)
            row.addWidget(label)
        else:
            row = QHBoxLayout()
            for w in (title, load, folder, clear):
                row.addWidget(w)
            row.addWidget(label, 1)
        self._plan_clear_buttons.append(clear)
        self._plan_labels.append(label)
        self._show_layout_plan()
        return row

    def _show_layout_plan(self):
        for label in self._plan_labels:
            if self.layout_plan is None:
                label.setText("brak — bazą są programy świateł z sieci")
                label.setToolTip("")
            else:
                label.setText(self.layout_plan.describe())
                label.setToolTip("Układ z pliku jest układem bazowym: od niego startuje optymalizacja (tryb rojowy) "
                                 "albo z niego powstaje wersja stałoczasowa i program akomodacyjny.")
        for button in self._plan_clear_buttons:
            button.setEnabled(self.layout_plan is not None)
        worker = getattr(self, "map_worker", None)
        if worker is not None and worker.isRunning():
            worker.set_plan(self.layout_plan)       # zmiana układu w trakcie symulacji na mapie

    def _start_dir(self):
        return OUTPUT_DIR if os.path.isdir(OUTPUT_DIR) else ""

    def load_layout_clicked(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Wczytaj układ świateł", self._start_dir(),
                                                "Układ świateł (*.json)")
        if not paths:
            return
        try:
            self.layout_plan = load_layout_files(paths)
        except Exception as e:
            QMessageBox.warning(self, "Nie można wczytać układu świateł", f"{type(e).__name__}: {e}")
            return
        self._show_layout_plan()

    def load_layout_folder_clicked(self):
        folder = QFileDialog.getExistingDirectory(self, "Wczytaj folder z układem świateł", self._start_dir())
        if not folder:
            return
        try:
            self.layout_plan = load_layout_files(collect_layout_paths(folder))
        except Exception as e:
            QMessageBox.warning(self, "Nie można wczytać układu świateł", f"{type(e).__name__}: {e}")
            return
        self._show_layout_plan()

    def clear_layout_clicked(self):
        self.layout_plan = None
        self._show_layout_plan()

    def _set_field_visible(self, field, visible):
        field.setVisible(visible)
        label = self.swarm_form.labelForField(field)
        if label is not None:
            label.setVisible(visible)

    def _on_swarm_mode_changed(self, *_args):
        mode = self.swarm_mode_combo.currentData()
        self.swarm_stack.setCurrentIndex(0 if mode == "normal" else 1)
        for m, widgets in self._mode_widgets.items():
            for w in widgets:
                self._set_field_visible(w, m == mode)
        # domyślne budżety i rozrzut różnią się między trybami
        if mode == "normal":
            self.swarm_n_spin.setValue(10)
            self.swarm_iter_spin.setValue(15)
            self.noise_spin.setValue(8.0)
        else:
            self.swarm_n_spin.setValue(6)
            self.swarm_iter_spin.setValue(3)
            self.noise_spin.setValue(5.0)
        self._refresh_swarm_buttons()

    def _refresh_swarm_buttons(self, *_args):
        running = self._swarm_active
        self.swarm_mode_combo.setEnabled(not running)
        self.swarm_start_button.setEnabled(self.swarm_demand.valid() and not running)
        self.swarm_pause_button.setEnabled(running)
        self.swarm_finish_button.setEnabled(running)
        if not running:
            self.swarm_pause_button.setText("Wstrzymaj")

    def swarm_log(self, msg):
        self.swarm_log_output.append(msg)

    def _swarm_worker(self):
        return self.batch_worker if self._swarm_running_mode == "normal" else self.continuous_worker

    def start_swarm(self):
        if self._busy():
            return
        spec = self.swarm_demand.spec()
        if spec is None:
            QMessageBox.warning(self, "Brak danych o natężeniu",
                                "Wczytaj dane o natężeniu ruchu i wybierz dozwolone okno godzin.")
            return
        mode = self.swarm_mode_combo.currentData()
        spec["plan"] = self.layout_plan
        self.swarm_log_output.clear()
        self._swarm_active = True
        self._swarm_running_mode = mode
        self._refresh_swarm_buttons()
        if mode == "normal":
            self._start_batch(spec)
        else:
            self._start_continuous(spec)

    def _start_batch(self, spec):
        self._reset_batch_chart()
        self.batch_view.clear_frame()
        self.batch_worker = BatchOptimizationWorker(
            algo_name=self.algo_combo.currentText(),
            n_particles=self.swarm_n_spin.value(),
            n_iterations=self.swarm_iter_spin.value(),
            bound_lo=self.bound_lo_spin.value(),
            bound_hi=self.bound_hi_spin.value(),
            show_best_each_iter=self.show_best_checkbox.isChecked(),
            speed_factor=self.swarm_speed_combo.currentData(),
            tls_candidates=list(self.geom.car_tls_ids),
            window_spec=spec,
            noise=self.noise_spin.value(),
            patience=self.patience_spin.value(),
            n_processes=self.swarm_processes_spin.value(),
            coordination=self.coord_combo.currentData(),
            algo_params=self.swarm_algo_params.values(),
        )
        self.batch_worker.log_signal.connect(self.swarm_log)
        self.batch_worker.progress_signal.connect(self.update_batch_chart)
        self.batch_worker.frame_signal.connect(self.batch_view.set_frame)
        self.batch_worker.finished_signal.connect(self.batch_finished)
        self.batch_worker.start()

    def _start_continuous(self, spec):
        n_bins = int(math.ceil((spec["t1"] - spec["t0"]) / BIN_SECONDS))
        reset_time_table(self.day_table, n_bins, spec["t0"])
        self.opt_view.clear_frame()
        self.base_view.clear_frame()
        self.continuous_worker = ContinuousWorker(
            algo_name=self.algo_combo.currentText(),
            n_individuals=self.swarm_n_spin.value(),
            n_iterations=self.swarm_iter_spin.value(),
            n_processes=self.swarm_processes_spin.value(),
            opt_interval=self.opt_interval_spin.value(),
            eval_window=self.eval_window_spin.value(),
            noise=self.noise_spin.value(),
            bound_lo=self.bound_lo_spin.value(),
            bound_hi=self.bound_hi_spin.value(),
            speed_factor=self.swarm_speed_combo.currentData(),
            tls_candidates=list(self.geom.car_tls_ids),
            window_spec=spec,
            algo_params=self.swarm_algo_params.values(),
        )
        self.continuous_worker.log_signal.connect(self.swarm_log)
        self.continuous_worker.bin_signal.connect(self.update_day_table)
        self.continuous_worker.frame_signal.connect(self.update_continuous_views)
        self.continuous_worker.finished_signal.connect(self.continuous_finished)
        self.continuous_worker.start()

    def pause_swarm_clicked(self):
        self._toggle_pause(self._swarm_worker(), self.swarm_pause_button, self.swarm_log)

    def finish_swarm_clicked(self):
        worker = self._swarm_worker()
        if worker is not None and worker.isRunning():
            self.swarm_log("Kończenie: przerywam i zapisuję najlepszy dotychczasowy wynik...")
            self.swarm_finish_button.setEnabled(False)
            worker.request_finish()

    def _reset_batch_chart(self):
        self.batch_scores_x, self.batch_scores_y = [], []
        self.batch_ax.clear()
        self.batch_ax.set_xlabel("Iteracja")
        self.batch_ax.set_ylabel("Całk. czas oczekiwania")
        try:
            self.batch_figure.tight_layout()
        except Exception:
            pass
        self.batch_canvas.draw()

    def update_batch_chart(self, it, total, score):
        self.batch_scores_x.append(it)
        self.batch_scores_y.append(score)
        self.batch_ax.clear()
        self.batch_ax.plot(self.batch_scores_x, self.batch_scores_y, marker="o")
        if self.batch_scores_x and self.batch_scores_x[0] == 0:
            # iteracja 0 = wynik początkowy (ustawienia bazowe); linia przerywana ułatwia ocenę poprawy
            self.batch_ax.axhline(self.batch_scores_y[0], color="gray", linestyle="--", linewidth=1)
            self.batch_ax.plot([0], [self.batch_scores_y[0]], marker="s", color="tab:red", linestyle="none",
                               label="start (iteracja 0)")
            self.batch_ax.legend(fontsize=8)
        self.batch_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        self.batch_ax.set_xlabel("Iteracja")
        self.batch_ax.set_ylabel("Całk. czas oczekiwania")
        try:
            self.batch_figure.tight_layout()
        except Exception:
            pass
        self.batch_canvas.draw()

    def batch_finished(self, best_vector, best_score, opt_wait, opt_speed):
        if best_vector is not None:
            self.swarm_log(f"\n--- Zakończono ---\nWybrany wynik: {best_score:.3f}")
        self._swarm_active = False
        self._refresh_swarm_buttons()

    def update_continuous_views(self, opt_frame, base_frame):
        self.opt_view.set_frame(opt_frame)
        self.base_view.set_frame(base_frame)

    def update_day_table(self, bin_index, label, opt, base):
        if 0 <= bin_index < self.day_table.rowCount():
            for col_offset, values in ((1, opt), (4, base)):
                for k, value in enumerate(values):
                    self.day_table.setItem(bin_index, col_offset + k, QTableWidgetItem(f"{value:.1f}"))
            self.day_table.scrollToItem(self.day_table.item(bin_index, 0))

    def continuous_finished(self):
        self.swarm_log("Zakończono tryb ciągły.")
        self._swarm_active = False
        self._refresh_swarm_buttons()

    def _toggle_pause(self, worker, button, log):
        """Wstrzymuje albo wznawia pracę wątku roboczego."""
        if worker is None or not worker.isRunning():
            return
        if worker.control.paused:
            worker.control.resume()
            button.setText("Wstrzymaj")
            log("Wznowiono.")
        else:
            worker.control.pause()
            button.setText("Wznów")
            log("Wstrzymano.")

    def _busy(self):
        """Tylko jeden tryb naraz (traci.start nie jest bezpieczne wątkowo)."""
        if any(w is not None and w.isRunning()
               for w in (self.batch_worker, self.continuous_worker, self.actuated_worker, self.actopt_worker,
                         self.map_worker)):
            QMessageBox.information(self, "Zajęte", "Inny tryb jest w trakcie działania. "
                                                    "Poczekaj na jego zakończenie albo go zatrzymaj.")
            return True
        return False

    # ---------------- Optymalizacja Akomodacyjna ----------------

    def _build_actuated_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        controls_box = QGroupBox("Parametry sygnalizacji akomodacyjnej")
        cols = QHBoxLayout()
        left, right = QFormLayout(), QFormLayout()

        self.act_speed_combo = make_speed_combo(60)
        left.addRow("Tempo podglądu:", self.act_speed_combo)

        self.act_min_pct_spin = QDoubleSpinBox()
        self.act_min_pct_spin.setRange(10, 100)
        self.act_min_pct_spin.setValue(40)
        self.act_min_pct_spin.setSuffix(" %")
        left.addRow("Min. zielone (% fazy z sieci):", self.act_min_pct_spin)

        self.act_max_pct_spin = QDoubleSpinBox()
        self.act_max_pct_spin.setRange(100, 500)
        self.act_max_pct_spin.setValue(150)
        self.act_max_pct_spin.setSuffix(" %")
        left.addRow("Maks. zielone (% fazy z sieci):", self.act_max_pct_spin)

        self.act_floor_spin = QDoubleSpinBox()
        self.act_floor_spin.setRange(1, 60)
        self.act_floor_spin.setValue(5)
        self.act_floor_spin.setSuffix(" s")
        right.addRow("Min. bezwzględne zielone:", self.act_floor_spin)

        self.act_max_gap_spin = QDoubleSpinBox()
        self.act_max_gap_spin.setRange(0.5, 15)
        self.act_max_gap_spin.setValue(3.0)
        self.act_max_gap_spin.setSuffix(" s")
        right.addRow("Maks. odstęp pojazdów (max-gap):", self.act_max_gap_spin)

        self.act_detector_gap_spin = QDoubleSpinBox()
        self.act_detector_gap_spin.setRange(0.5, 15)
        self.act_detector_gap_spin.setValue(2.0)
        self.act_detector_gap_spin.setSuffix(" s")
        right.addRow("Odległość detektora (detector-gap):", self.act_detector_gap_spin)

        self.act_passing_time_spin = QDoubleSpinBox()
        self.act_passing_time_spin.setRange(0.5, 15)
        self.act_passing_time_spin.setValue(2.0)
        self.act_passing_time_spin.setSuffix(" s")
        right.addRow("Czas przejazdu detektora (passing-time):", self.act_passing_time_spin)

        cols.addLayout(left)
        cols.addLayout(right)
        controls_box.setLayout(cols)

        self.act_demand = DemandPanel()
        top_row = QHBoxLayout()
        top_row.addWidget(controls_box, 2)
        top_row.addWidget(self.act_demand, 3)
        layout.addLayout(top_row)

        layout.addLayout(self._make_plan_row())

        info = QLabel("Zielone jest przedłużane, dopóki detektory przed sygnalizatorem widzą kolejne pojazdy w odstępie "
                      "nie większym niż max-gap, ale nie krócej niż min. i nie dłużej niż maks. Gdy ruchu brak, faza "
                      "kończy się wcześniej. Fazy i kolejność są takie same jak w sieci (albo we wczytanym układzie z pliku), bez algorytmów rojowych.")
        info.setWordWrap(True)
        layout.addWidget(info)

        # --- optymalizacja parametrów algorytmem rojowym ---
        opt_box = QGroupBox("Optymalizacja parametrów rojem (min/maks. zielone, min. bezwzględne, max-gap, detector-gap, passing-time)")
        opt_row = QHBoxLayout()
        opt_left, opt_right = QFormLayout(), QFormLayout()

        self.actopt_algo_combo = QComboBox()
        self.actopt_algo_combo.addItems(ALGORITHMS.keys())
        self.actopt_algo_params = AlgoParamsPanel(self.actopt_algo_combo)
        actopt_algo_row = QHBoxLayout()
        actopt_algo_row.addWidget(self.actopt_algo_combo, 1)
        actopt_algo_row.addWidget(self.actopt_algo_params)
        opt_left.addRow("Algorytm:", actopt_algo_row)

        self.actopt_n_spin = QSpinBox()
        self.actopt_n_spin.setRange(2, 100)
        self.actopt_n_spin.setValue(8)
        opt_left.addRow("Liczba osobników:", self.actopt_n_spin)

        self.actopt_iter_spin = QSpinBox()
        self.actopt_iter_spin.setRange(1, 200)
        self.actopt_iter_spin.setValue(10)
        opt_left.addRow("Liczba iteracji:", self.actopt_iter_spin)

        self.actopt_processes_spin = QSpinBox()
        max_proc = os.cpu_count() or 4
        self.actopt_processes_spin.setRange(1, max_proc)
        self.actopt_processes_spin.setValue(max(1, max_proc - 2))
        opt_right.addRow("Procesy równoległe:", self.actopt_processes_spin)

        self.actopt_noise_spin = QDoubleSpinBox()
        self.actopt_noise_spin.setRange(1.0, 50.0)
        self.actopt_noise_spin.setValue(15.0)
        self.actopt_noise_spin.setSuffix(" %")
        self.actopt_noise_spin.setToolTip("Rozrzut populacji startowej wokół parametrów z pól powyżej, w % zakresu każdego parametru.")
        opt_right.addRow("Rozrzut początkowy:", self.actopt_noise_spin)

        self.actopt_patience_spin = QSpinBox()
        self.actopt_patience_spin.setRange(0, 100)
        self.actopt_patience_spin.setValue(5)
        self.actopt_patience_spin.setToolTip("Po ilu iteracjach bez poprawy zatrzymać optymalizację (0 = nigdy).")
        opt_right.addRow("Cierpliwość:", self.actopt_patience_spin)

        opt_row.addLayout(opt_left)
        opt_row.addLayout(opt_right)
        opt_buttons = QVBoxLayout()
        self.actopt_start_button = QPushButton("Optymalizuj parametry")
        self.actopt_start_button.setToolTip("Start = parametry z pól powyżej. Po zakończeniu pola zostaną ustawione na znalezione "
                                            "wartości (jeśli są wyraźnie lepsze i potwierdzone na nowych ziarnach).")
        self.actopt_start_button.clicked.connect(self.start_actuated_opt)
        opt_buttons.addWidget(self.actopt_start_button)
        self.actopt_pause_button = QPushButton("Wstrzymaj")
        self.actopt_pause_button.clicked.connect(self.pause_actuated_opt_clicked)
        opt_buttons.addWidget(self.actopt_pause_button)
        self.actopt_finish_button = QPushButton("Zakończ")
        self.actopt_finish_button.setToolTip("Przerywa optymalizację od razu i zapisuje najlepszy dotychczasowy wynik "
                                             "(z walidacją i raportem).")
        self.actopt_finish_button.clicked.connect(self.finish_actuated_opt)
        opt_buttons.addWidget(self.actopt_finish_button)
        opt_row.addLayout(opt_buttons)
        opt_box.setLayout(opt_row)
        layout.addWidget(opt_box)

        buttons_row = QHBoxLayout()
        self.act_start_button = QPushButton("Uruchom symulację")
        self.act_start_button.clicked.connect(self.start_actuated)
        buttons_row.addWidget(self.act_start_button, 3)
        self.act_pause_button = QPushButton("Wstrzymaj")
        self.act_pause_button.clicked.connect(self.pause_actuated_clicked)
        buttons_row.addWidget(self.act_pause_button, 1)
        self.act_stop_button = QPushButton("Zatrzymaj")
        self.act_stop_button.clicked.connect(self.stop_actuated)
        buttons_row.addWidget(self.act_stop_button, 1)
        layout.addLayout(buttons_row)

        self.act_view = NetworkView(self.geom, "Akomodacyjna")
        self.act_base_view = NetworkView(self.geom, "Stałoczasowa (bazowa)")
        for v in (self.act_view, self.act_base_view):
            v.set_tls(self.geom.car_tls_ids)
        self.act_view.viewChanged.connect(self.act_base_view.set_view)
        self.act_base_view.viewChanged.connect(self.act_view.set_view)
        views_row = QHBoxLayout()
        views_row.addWidget(self.act_view)
        views_row.addWidget(self.act_base_view)
        layout.addLayout(views_row, 3)

        self.act_summary_label = QLabel("")
        self.act_summary_label.setWordWrap(True)
        layout.addWidget(self.act_summary_label)

        self.act_table = make_time_table("Akomod.", "Stałoczas.")
        layout.addWidget(self.act_table, 2)

        self.act_log_output = QTextEdit()
        self.act_log_output.setReadOnly(True)
        self.act_log_output.setMaximumHeight(110)
        layout.addWidget(self.act_log_output)

        self.act_demand.changed.connect(self._refresh_act_buttons)
        self._refresh_act_buttons()
        return widget

    def _refresh_act_buttons(self, *_args):
        running = self._act_active
        opt = self._act_opt_active
        can_start = self.act_demand.valid() and not running and not opt
        self.act_start_button.setEnabled(can_start)
        self.act_pause_button.setEnabled(running)
        self.act_stop_button.setEnabled(running)
        self.actopt_start_button.setEnabled(can_start)
        self.actopt_pause_button.setEnabled(opt)
        self.actopt_finish_button.setEnabled(opt)
        if not running:
            self.act_pause_button.setText("Wstrzymaj")
        if not opt:
            self.actopt_pause_button.setText("Wstrzymaj")

    def act_log(self, msg):
        self.act_log_output.append(msg)

    def start_actuated(self):
        if self._busy():
            return
        spec = self.act_demand.spec()
        if spec is None:
            QMessageBox.warning(self, "Brak danych o natężeniu",
                                "Wczytaj dane o natężeniu ruchu i wybierz dozwolone okno godzin.")
            return
        spec["plan"] = self.layout_plan
        self._act_active = True
        self._refresh_act_buttons()
        self.act_log_output.clear()
        self.act_summary_label.setText("")
        self.act_view.clear_frame()
        self.act_base_view.clear_frame()
        n_bins = int(math.ceil((spec["t1"] - spec["t0"]) / BIN_SECONDS))
        reset_time_table(self.act_table, n_bins, spec["t0"])

        params = self._act_params()
        self.actuated_worker = ActuatedWorker(
            window_spec=spec,
            params=params,
            speed_factor=self.act_speed_combo.currentData(),
            tls_candidates=list(self.geom.car_tls_ids),
        )
        self.actuated_worker.log_signal.connect(self.act_log)
        self.actuated_worker.bin_signal.connect(self.update_act_table)
        self.actuated_worker.frame_signal.connect(self.update_act_views)
        self.actuated_worker.summary_signal.connect(self.show_act_summary)
        self.actuated_worker.finished_signal.connect(self.actuated_finished)
        self.actuated_worker.start()

    def _act_params(self):
        """Parametry sygnalizacji akomodacyjnej z pól w zakładce."""
        return {
            "min_pct": self.act_min_pct_spin.value(),
            "max_pct": self.act_max_pct_spin.value(),
            "floor": self.act_floor_spin.value(),
            "max_gap": self.act_max_gap_spin.value(),
            "detector_gap": self.act_detector_gap_spin.value(),
            "passing_time": self.act_passing_time_spin.value(),
        }

    def start_actuated_opt(self):
        if self._busy():
            return
        spec = self.act_demand.spec()
        if spec is None:
            QMessageBox.warning(self, "Brak danych o natężeniu",
                                "Wczytaj dane o natężeniu ruchu i wybierz dozwolone okno godzin.")
            return
        spec["plan"] = self.layout_plan
        self._act_opt_active = True
        self._refresh_act_buttons()
        self.act_log_output.clear()
        self.actopt_worker = ActuatedOptimizationWorker(
            algo_name=self.actopt_algo_combo.currentText(),
            n_individuals=self.actopt_n_spin.value(),
            n_iterations=self.actopt_iter_spin.value(),
            n_processes=self.actopt_processes_spin.value(),
            noise=self.actopt_noise_spin.value(),
            patience=self.actopt_patience_spin.value(),
            start_params=self._act_params(),
            window_spec=spec,
            tls_candidates=list(self.geom.car_tls_ids),
            algo_params=self.actopt_algo_params.values(),
        )
        self.actopt_worker.log_signal.connect(self.act_log)
        self.actopt_worker.finished_signal.connect(self.actuated_opt_finished)
        self.actopt_worker.start()

    def pause_actuated_opt_clicked(self):
        self._toggle_pause(self.actopt_worker, self.actopt_pause_button, self.act_log)

    def finish_actuated_opt(self):
        worker = self.actopt_worker
        if worker is not None and worker.isRunning():
            self.act_log("Kończenie: przerywam i zapisuję najlepszy dotychczasowy wynik...")
            self.actopt_finish_button.setEnabled(False)
            worker.request_finish()

    def actuated_opt_finished(self, params):
        if params:
            self.act_min_pct_spin.setValue(params["min_pct"])
            self.act_max_pct_spin.setValue(params["max_pct"])
            self.act_floor_spin.setValue(params["floor"])
            self.act_max_gap_spin.setValue(params["max_gap"])
            self.act_detector_gap_spin.setValue(params["detector_gap"])
            self.act_passing_time_spin.setValue(params["passing_time"])
            self.act_log("Pola parametrów ustawione na wybrane wartości — uruchom symulację, aby zobaczyć porównanie.")
        self.act_log("Zakończono optymalizację parametrów.")
        self._act_opt_active = False
        self._refresh_act_buttons()

    def stop_actuated(self):
        if self.actuated_worker:
            self.actuated_worker.request_stop()
            self.act_log("Zatrzymywanie...")

    def pause_actuated_clicked(self):
        self._toggle_pause(self.actuated_worker, self.act_pause_button, self.act_log)

    def update_act_views(self, act_frame, base_frame):
        self.act_view.set_frame(act_frame)
        self.act_base_view.set_frame(base_frame)

    def update_act_table(self, bin_index, label, a, b):
        if 0 <= bin_index < self.act_table.rowCount():
            for col_offset, values in ((1, a), (4, b)):
                for k, value in enumerate(values):
                    self.act_table.setItem(bin_index, col_offset + k, QTableWidgetItem(f"{value:.1f}"))
            self.act_table.scrollToItem(self.act_table.item(bin_index, 0))

    def show_act_summary(self, a, b):
        change = (a[0] - b[0]) / b[0] * 100.0 if b[0] else 0.0
        text = (f"Cały przebieg — akomodacyjna: postój {a[0]:.1f} s/poj., ruch {a[1]:.1f} s/poj., {a[2]:.1f} km/h  |  "
                f"stałoczasowa: postój {b[0]:.1f} s/poj., ruch {b[1]:.1f} s/poj., {b[2]:.1f} km/h  |  "
                f"zmiana średniego postoju: {change:+.1f}%")
        self.act_summary_label.setText(text)
        self.act_log(text)

    def actuated_finished(self):
        self.act_log("Zakończono.")
        self._act_active = False
        self._refresh_act_buttons()

    # ---------------- Mapa i blokady ----------------

    def _build_map_tab(self):
        widget = QWidget()
        root = QHBoxLayout(widget)
        splitter = QSplitter(Qt.Horizontal)
        root.addWidget(splitter)

        left = QWidget()
        lay = QVBoxLayout(left)

        # natężenie ruchu (bez wykresu, żeby zostawić miejsce mapie)
        self.map_demand = DemandPanel("Natężenie ruchu i okno godzin (wymagane)")
        self.map_demand.canvas.hide()
        lay.addWidget(self.map_demand)

        # --- symulacja ---
        sim_box = QGroupBox("Symulacja")
        sim_lay = QVBoxLayout(sim_box)
        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("Tempo podglądu:"))
        self.map_speed_combo = make_speed_combo(60)
        self.map_speed_combo.currentIndexChanged.connect(self._map_speed_changed)
        speed_row.addWidget(self.map_speed_combo, 1)
        sim_lay.addLayout(speed_row)
        btn_row = QHBoxLayout()
        self.map_start_button = QPushButton("Start")
        self.map_start_button.clicked.connect(self.start_map_simulation)
        btn_row.addWidget(self.map_start_button, 2)
        self.map_pause_button = QPushButton("Wstrzymaj")
        self.map_pause_button.clicked.connect(self.pause_map_clicked)
        btn_row.addWidget(self.map_pause_button, 1)
        self.map_stop_button = QPushButton("Zatrzymaj")
        self.map_stop_button.clicked.connect(self.stop_map_simulation)
        btn_row.addWidget(self.map_stop_button, 1)
        sim_lay.addLayout(btn_row)
        stats_form = QFormLayout()
        self.map_stat_labels = {}
        for key, text in (("t", "Godzina"), ("n", "Pojazdy w sieci"), ("stopped", "Stoi"),
                          ("avg_kmh", "Średnia prędkość"), ("teleports", "Teleportacje")):
            lbl = QLabel("–")
            self.map_stat_labels[key] = lbl
            stats_form.addRow(text + ":", lbl)
        sim_lay.addLayout(stats_form)
        lay.addWidget(sim_box)

        # --- światła ---
        lights_box = QGroupBox("Światła")
        lights_lay = QVBoxLayout(lights_box)
        lights_lay.addLayout(self._make_plan_row(clear_text="Przywróć bazowe", compact=True))
        lay.addWidget(lights_box)

        # --- wybrany odcinek ---
        edge_box = QGroupBox("Wybrany odcinek")
        edge_lay = QVBoxLayout(edge_box)
        self.map_edge_label = QLabel("")
        self.map_edge_label.setWordWrap(True)
        edge_lay.addWidget(self.map_edge_label)
        form = QFormLayout()
        self.map_lane_combo = QComboBox()
        form.addRow("Zamykany pas (zwężenie):", self.map_lane_combo)
        self.map_all_time_check = QCheckBox("Cały przebieg symulacji")
        self.map_all_time_check.setChecked(True)
        self.map_all_time_check.toggled.connect(self._map_refresh_time_edits)
        form.addRow("", self.map_all_time_check)
        self.map_from_edit = QTimeEdit(QTime(8, 0))
        self.map_from_edit.setDisplayFormat("HH:mm")
        form.addRow("Od:", self.map_from_edit)
        self.map_to_edit = QTimeEdit(QTime(9, 0))
        self.map_to_edit.setDisplayFormat("HH:mm")
        form.addRow("Do:", self.map_to_edit)
        self.map_both_check = QCheckBox("Blokada obejmuje oba kierunki")
        self.map_both_check.setChecked(True)
        form.addRow("", self.map_both_check)
        edge_lay.addLayout(form)
        edge_buttons = QHBoxLayout()
        self.map_block_button = QPushButton("Zablokuj odcinek")
        self.map_block_button.clicked.connect(self.map_add_block)
        edge_buttons.addWidget(self.map_block_button)
        self.map_narrow_button = QPushButton("Zwęź (zamknij pas)")
        self.map_narrow_button.setToolTip("Zamyka wybrany pas odcinka, np. z 2 pasów zostaje 1. Dotyczy tylko tego odcinka "
                                          "(drugi kierunek wybierz osobno).")
        self.map_narrow_button.clicked.connect(self.map_add_narrow)
        edge_buttons.addWidget(self.map_narrow_button)
        self.map_deselect_button = QPushButton("Odznacz")
        self.map_deselect_button.clicked.connect(lambda: self._map_select(None))
        edge_buttons.addWidget(self.map_deselect_button)
        edge_lay.addLayout(edge_buttons)
        lay.addWidget(edge_box)

        # --- lista zmian ---
        list_box = QGroupBox("Zmiany w sieci")
        list_lay = QVBoxLayout(list_box)
        self.map_summary_label = QLabel("")
        list_lay.addWidget(self.map_summary_label)
        self.map_table = QTableWidget(0, 5)
        self.map_table.setHorizontalHeaderLabels(["Odcinek", "Rodzaj", "Pas", "Od", "Do"])
        self.map_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.map_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.map_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.map_table.setMinimumHeight(130)
        self.map_table.setToolTip("Dwuklik przybliża mapę do odcinka.")
        self.map_table.cellDoubleClicked.connect(self._map_table_double_clicked)
        list_lay.addWidget(self.map_table, 1)
        list_buttons = QHBoxLayout()
        self.map_remove_button = QPushButton("Usuń zaznaczone")
        self.map_remove_button.clicked.connect(self.map_remove_selected)
        list_buttons.addWidget(self.map_remove_button)
        self.map_clear_button = QPushButton("Wyczyść wszystko")
        self.map_clear_button.clicked.connect(self.map_clear_all)
        list_buttons.addWidget(self.map_clear_button)
        list_lay.addLayout(list_buttons)
        file_buttons = QHBoxLayout()
        self.map_save_button = QPushButton("Zapisz scenariusz…")
        self.map_save_button.clicked.connect(self.map_save_scenario)
        file_buttons.addWidget(self.map_save_button)
        self.map_load_button = QPushButton("Wczytaj scenariusz…")
        self.map_load_button.clicked.connect(self.map_load_scenario)
        file_buttons.addWidget(self.map_load_button)
        list_lay.addLayout(file_buttons)
        lay.addWidget(list_box, 1)

        self.map_log_output = QTextEdit()
        self.map_log_output.setReadOnly(True)
        self.map_log_output.setMaximumHeight(110)
        lay.addWidget(self.map_log_output)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        splitter.addWidget(scroll)
        self.map_view = NetworkView(self.geom, "Mapa")
        self.map_view.set_tls(self.geom.car_tls_ids)
        self.map_view.set_selectable(True)
        self.map_view.edgeClicked.connect(self._map_edge_clicked)
        splitter.addWidget(self.map_view)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([480, 1000])

        self.map_demand.changed.connect(self._refresh_map_buttons)
        self._map_select(None)
        self._map_scenario_changed()
        self._refresh_map_buttons()
        return widget

    def map_log(self, msg):
        self.map_log_output.append(msg)

    # ----- wybór odcinka -----

    @staticmethod
    def _map_lane_label(k, n):
        if n > 1 and k == 0:
            return f"pas {k} (skrajny prawy)"
        if n > 1 and k == n - 1:
            return f"pas {k} (skrajny lewy)"
        return f"pas {k}"

    def _map_edge_clicked(self, edge_id):
        self._map_select(edge_id or None)

    def _map_select(self, edge_id):
        self.map_selected = edge_id
        self.map_view.set_selected(edge_id)
        info = self.geom.edges.get(edge_id) if edge_id else None
        has = info is not None
        multi = has and info["n_lanes"] >= 2
        for w in (self.map_block_button, self.map_deselect_button, self.map_all_time_check, self.map_both_check):
            w.setEnabled(has)
        self.map_narrow_button.setEnabled(multi)
        self.map_lane_combo.setEnabled(multi)
        self.map_lane_combo.clear()
        if has:
            for k in range(info["n_lanes"]):
                self.map_lane_combo.addItem(self._map_lane_label(k, info["n_lanes"]), k)
            if multi:
                self.map_lane_combo.setCurrentIndex(info["n_lanes"] - 1)     # domyślnie skrajny lewy
        self._map_refresh_time_edits()
        self._map_update_edge_label()

    def _map_update_edge_label(self):
        eid = self.map_selected
        info = self.geom.edges.get(eid) if eid else None
        if info is None:
            self.map_edge_label.setText("Kliknij odcinek na mapie, aby go wybrać (przeciąganie przesuwa mapę, kółko zmienia skalę).")
            return
        text = (f"<b>{info['id']}</b>" + (f" — {info['name']}" if info["name"] else "")
                + f"<br>{info['n_lanes']} pasów, limit {info['speed_kmh']:.0f} km/h, długość {info['length']:.0f} m")
        if eid in self.map_scenario.blocked_edges():
            text += "<br><span style='color:#c62828'>zablokowany</span>"
        closed = self.map_scenario.narrowed().get(eid)
        if closed:
            text += f"<br><span style='color:#ef6c00'>zamknięte pasy: {', '.join(map(str, closed))}</span>"
        self.map_edge_label.setText(text)

    def _map_refresh_time_edits(self, *_args):
        enabled = self.map_selected is not None and not self.map_all_time_check.isChecked()
        self.map_from_edit.setEnabled(enabled)
        self.map_to_edit.setEnabled(enabled)

    def _map_times(self):
        if self.map_all_time_check.isChecked():
            return None, None
        a, b = self.map_from_edit.time(), self.map_to_edit.time()
        return a.hour() * 3600 + a.minute() * 60, b.hour() * 3600 + b.minute() * 60

    # ----- zmiany w sieci -----

    def map_add_block(self):
        eid = self.map_selected
        if not eid:
            return
        t_from, t_to = self._map_times()
        edges = [eid]
        opposite = self.geom.opposite.get(eid)
        if self.map_both_check.isChecked() and opposite:
            edges.append(opposite)
        added = []
        try:
            for e in edges:
                if self.map_scenario.add(e, KIND_BLOCK, None, t_from, t_to):
                    added.append(e)
        except ValueError as e:
            QMessageBox.warning(self, "Nie można dodać blokady", str(e))
            return
        self.map_log(f"Dodano blokadę: {', '.join(added)}" if added else "Taka blokada już istnieje.")
        self._map_scenario_changed()

    def map_add_narrow(self):
        eid = self.map_selected
        info = self.geom.edges.get(eid) if eid else None
        if info is None or info["n_lanes"] < 2:
            return
        lane = self.map_lane_combo.currentData()
        closed = set(self.map_scenario.narrowed().get(eid, [])) | {lane}
        if len(closed) >= info["n_lanes"]:
            QMessageBox.warning(self, "Nie można dodać zwężenia",
                                "To zamknęłoby wszystkie pasy odcinka. Użyj blokady albo wybierz inny pas.")
            return
        t_from, t_to = self._map_times()
        try:
            item = self.map_scenario.add(eid, KIND_NARROW, [lane], t_from, t_to)
        except ValueError as e:
            QMessageBox.warning(self, "Nie można dodać zwężenia", str(e))
            return
        self.map_log(f"Dodano zwężenie: odcinek {eid}, zamknięty pas {lane}" if item else "Takie zwężenie już istnieje.")
        self._map_scenario_changed()

    def _map_scenario_changed(self):
        self.map_view.set_overlay(self.map_scenario.blocked_edges(), self.map_scenario.narrowed())
        items = self.map_scenario.items
        self.map_table.setRowCount(len(items))
        for r, it in enumerate(items):
            cells = [it["edge"], KIND_LABELS[it["type"]], ", ".join(map(str, it["lanes"])) or "–",
                     "–" if it["from"] is None else format_time_of_day(it["from"]),
                     "–" if it["to"] is None else format_time_of_day(it["to"])]
            for c, text in enumerate(cells):
                self.map_table.setItem(r, c, QTableWidgetItem(text))
        self.map_summary_label.setText(self.map_scenario.describe() + " (podgląd; w symulacji jeszcze niestosowane)")
        has = len(items) > 0
        for b in (self.map_remove_button, self.map_clear_button, self.map_save_button):
            b.setEnabled(has)
        self._map_update_edge_label()

    def map_remove_selected(self):
        rows = sorted({i.row() for i in self.map_table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.map_scenario.remove(r)
        if rows:
            self.map_log(f"Usunięto zmian: {len(rows)}")
            self._map_scenario_changed()

    def map_clear_all(self):
        if not len(self.map_scenario):
            return
        answer = QMessageBox.question(self, "Wyczyść wszystko", "Usunąć wszystkie zmiany w sieci?")
        if answer == QMessageBox.Yes:
            self.map_scenario.clear()
            self.map_log("Usunięto wszystkie zmiany.")
            self._map_scenario_changed()

    def _map_table_double_clicked(self, row, _column):
        if 0 <= row < len(self.map_scenario.items):
            eid = self.map_scenario.items[row]["edge"]
            if eid in self.geom.edge_center:
                x, y = self.geom.edge_center[eid]
                self.map_view.center_on(x, y, max(self.map_view.scale, 3.0))
                self._map_select(eid)

    def map_save_scenario(self):
        default = os.path.join(SCRIPT_DIR, "scenariusze", "scenariusz.json")
        path, _ = QFileDialog.getSaveFileName(self, "Zapisz scenariusz", default, "Scenariusz (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            save_scenario(path, self.map_scenario, NET_FILE)
        except OSError as e:
            QMessageBox.warning(self, "Nie można zapisać scenariusza", f"{type(e).__name__}: {e}")
            return
        self.map_log(f"Zapisano scenariusz ({self.map_scenario.describe()}): {path}")

    def map_load_scenario(self):
        start = os.path.join(SCRIPT_DIR, "scenariusze")
        path, _ = QFileDialog.getOpenFileName(self, "Wczytaj scenariusz", start if os.path.isdir(start) else "",
                                              "Scenariusz (*.json)")
        if not path:
            return
        try:
            scenario = load_scenario(path)
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Nie można wczytać scenariusza", f"{type(e).__name__}: {e}")
            return
        usable, errors, warnings = scenario.check_against_net({e: i["n_lanes"] for e, i in self.geom.edges.items()})
        for w in warnings:
            self.map_log("UWAGA: " + w)
        self.map_scenario = usable
        skipped = f" (pominięto {len(scenario) - len(usable)})" if len(usable) != len(scenario) else ""
        self.map_log(f"Wczytano scenariusz: {usable.describe()}{skipped}")
        self._map_scenario_changed()

    # ----- symulacja na mapie -----

    def _refresh_map_buttons(self, *_args):
        running = self._map_active
        self.map_start_button.setEnabled(self.map_demand.valid() and not running)
        self.map_pause_button.setEnabled(running)
        self.map_stop_button.setEnabled(running)
        if not running:
            self.map_pause_button.setText("Wstrzymaj")

    def start_map_simulation(self):
        if self._busy():
            return
        spec = self.map_demand.spec()
        if spec is None:
            QMessageBox.warning(self, "Brak danych o natężeniu",
                                "Wczytaj dane o natężeniu ruchu i wybierz dozwolone okno godzin.")
            return
        self._map_active = True
        self._refresh_map_buttons()
        self.map_log_output.clear()
        self.map_view.clear_frame()
        for lbl in self.map_stat_labels.values():
            lbl.setText("–")
        self.map_worker = MapSimulationWorker(spec, self.map_speed_combo.currentData(),
                                              list(self.geom.car_tls_ids), plan=self.layout_plan)
        self.map_worker.log_signal.connect(self.map_log)
        self.map_worker.frame_signal.connect(self.map_view.set_frame)
        self.map_worker.stats_signal.connect(self._map_stats)
        self.map_worker.finished_signal.connect(self.map_finished)
        self.map_worker.start()

    def stop_map_simulation(self):
        if self.map_worker is not None and self.map_worker.isRunning():
            self.map_log("Zatrzymywanie...")
            self.map_worker.request_stop()

    def pause_map_clicked(self):
        self._toggle_pause(self.map_worker, self.map_pause_button, self.map_log)

    def _map_speed_changed(self, *_args):
        if self.map_worker is not None and self.map_worker.isRunning():
            self.map_worker.set_speed(self.map_speed_combo.currentData())

    def _map_stats(self, st):
        t = int(st["t"])
        self.map_stat_labels["t"].setText(f"{t // 3600 % 24:02d}:{t % 3600 // 60:02d}:{t % 60:02d}")
        self.map_stat_labels["n"].setText(str(st["n"]))
        self.map_stat_labels["stopped"].setText(f"{st['stopped']} ({st['stopped'] / st['n'] * 100:.0f}%)" if st["n"] else "0")
        self.map_stat_labels["avg_kmh"].setText(f"{st['avg_kmh']:.1f} km/h")
        self.map_stat_labels["teleports"].setText(str(st["teleports"]))

    def map_finished(self):
        self.map_log("Zakończono symulację.")
        self._map_active = False
        self._refresh_map_buttons()