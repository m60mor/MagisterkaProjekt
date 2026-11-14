"""Okno główne: zakładki Optymalizacja Rojowa i Optymalizacja Akomodacyjna."""
import os
import math

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QSpinBox, QDoubleSpinBox,
    QPushButton, QTextEdit, QCheckBox, QGroupBox, QFormLayout, QTabWidget, QTableWidgetItem,
    QLabel, QMessageBox, QFileDialog, QStackedWidget
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from config import BIN_SECONDS, OUTPUT_DIR
from algorithms import ALGORITHMS
from layout_io import load_layout_files, collect_layout_paths
from workers.batch_worker import BatchOptimizationWorker
from workers.continuous_worker import ContinuousWorker
from workers.actuated_worker import ActuatedWorker
from workers.actuated_opt_worker import ActuatedOptimizationWorker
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

        # dane o natężeniu wczytane w jednej zakładce są od razu dostępne w drugiej
        self.swarm_demand.profile_loaded.connect(self.act_demand.set_profile)
        self.act_demand.profile_loaded.connect(self.swarm_demand.set_profile)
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

    def _make_plan_row(self):
        """Wiersz wczytywania układu świateł z pliku. Układ jest wspólny dla obu zakładek."""
        row = QHBoxLayout()
        row.addWidget(QLabel("Układ świateł z pliku:"))
        load = QPushButton("Wczytaj plik(i)…")
        load.setToolTip("Plik zapisany przez aplikację (uklad_zwykly.json / uklad_ciagly.json) albo jeden "
                        "lub kilka plików pojedynczych sygnalizacji. Staje się układem bazowym.")
        load.clicked.connect(self.load_layout_clicked)
        row.addWidget(load)
        folder = QPushButton("Wczytaj folder…")
        folder.setToolTip("Folder uruchomienia z tls_settings (np. 2026-11-08_14-30-12). Jeśli jest w nim plik "
                          "uklad_*.json, zostanie użyty on; w przeciwnym razie wszystkie pliki sygnalizacji.")
        folder.clicked.connect(self.load_layout_folder_clicked)
        row.addWidget(folder)
        clear = QPushButton("Wyczyść")
        clear.clicked.connect(self.clear_layout_clicked)
        row.addWidget(clear)
        label = QLabel("")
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
               for w in (self.batch_worker, self.continuous_worker, self.actuated_worker, self.actopt_worker)):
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