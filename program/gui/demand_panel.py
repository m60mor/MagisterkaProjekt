"""Panel danych o natężeniu ruchu (wymagany we wszystkich trybach)."""
import os
import re

from PySide6.QtWidgets import (
    QGroupBox, QHBoxLayout, QVBoxLayout, QPushButton, QLabel, QCheckBox, QFormLayout,
    QTimeEdit, QDoubleSpinBox, QSpinBox, QFileDialog, QMessageBox, QLineEdit
)
from PySide6.QtCore import Signal, QTime

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from demand import load_profile, read_rows
from sumo_utils import format_time_of_day


class DemandPanel(QGroupBox):
    """Wczytywanie natężenia z Excela/CSV, wybór okna godzin, mnożnik, rozgrzewka i wykres.
    Dopóki dane nie są wczytane, a okno poprawne, spec() zwraca None i tryb nie może ruszyć."""
    changed = Signal()
    profile_loaded = Signal(object, str)      # profil (albo None) i opis pliku — do synchronizacji paneli

    def __init__(self, title="Natężenie ruchu i okno godzin (wymagane)"):
        super().__init__(title)
        self.profile = None
        self._valid = False

        outer = QHBoxLayout(self)
        left = QVBoxLayout()

        buttons = QHBoxLayout()
        self.load_button = QPushButton("Wczytaj dane z Excela / CSV…")
        self.load_button.clicked.connect(self._load_clicked)
        buttons.addWidget(self.load_button)
        self.clear_button = QPushButton("Wyczyść")
        self.clear_button.clicked.connect(self._clear_clicked)
        buttons.addWidget(self.clear_button)
        left.addLayout(buttons)

        self.counts_button = QPushButton("Wczytaj skrzyżowania (opcjonalnie)…")
        self.counts_button.setToolTip("Wymusza zmierzone manewry. Kolumny: godzina, od, do, liczba. "
                                      "Działa tylko z plikiem natężeń według klas dróg.")
        self.counts_button.clicked.connect(self._counts_clicked)
        left.addWidget(self.counts_button)

        hint = QLabel("Kolumna A — godzina. Dalej albo jedna kolumna z natężeniem całej sieci [poj./h], albo kolumny "
                      "nazwane klasami dróg (secondary, tertiary, …) z natężeniem na jeden wlot [poj./h].")
        hint.setWordWrap(True)
        left.addWidget(hint)

        self.file_label = QLabel("")
        self.file_label.setWordWrap(True)
        left.addWidget(self.file_label)

        self.interpolate_checkbox = QCheckBox("Uzupełniaj brakujące punkty (interpolacja liniowa)")
        self.interpolate_checkbox.setChecked(True)
        self.interpolate_checkbox.setToolTip("Wyłączone: okno nie może obejmować żadnego brakującego przedziału.")
        self.interpolate_checkbox.toggled.connect(self._update_status)
        left.addWidget(self.interpolate_checkbox)

        form = QFormLayout()
        self.start_edit = QTimeEdit(QTime(8, 0))
        self.start_edit.setDisplayFormat("HH:mm")
        self.start_edit.timeChanged.connect(self._update_status)
        form.addRow("Okno od:", self.start_edit)
        self.end_edit = QTimeEdit(QTime(9, 0))
        self.end_edit.setDisplayFormat("HH:mm")
        self.end_edit.timeChanged.connect(self._update_status)
        form.addRow("Okno do:", self.end_edit)
        self.mult_spin = QDoubleSpinBox()
        self.mult_spin.setRange(0.1, 10.0)
        self.mult_spin.setSingleStep(0.1)
        self.mult_spin.setValue(1.0)
        form.addRow("Mnożnik natężenia:", self.mult_spin)
        self.warmup_spin = QSpinBox()
        self.warmup_spin.setRange(0, 60)
        self.warmup_spin.setSuffix(" min")
        form.addRow("Rozgrzewka przed oknem:", self.warmup_spin)
        self.seed_edit = QLineEdit("42")
        self.seed_edit.setToolTip("Ziarna generatora ruchu (liczby całkowite oddzielone przecinkami, np. 42, 7, 99). "
                                  "Każde ziarno to osobna realizacja ruchu: inne pojazdy, trasy i godziny wyjazdu. "
                                  "W trybie rojowym zwykłym każdy kandydat jest oceniany na wszystkich (czas rośnie "
                                  "proporcjonalnie do liczby ziaren); tryb ciągły i akomodacyjny używają pierwszego.")
        self.seed_edit.textChanged.connect(self._update_status)
        form.addRow("Ziarna ruchu:", self.seed_edit)
        left.addLayout(form)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        left.addWidget(self.status_label)
        left.addStretch(1)
        outer.addLayout(left, 1)

        self.figure = Figure(figsize=(4.2, 2.4))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(280, 190)
        self.ax = self.figure.add_subplot(111)
        outer.addWidget(self.canvas, 1)

        self._update_status()

    # ---------- dane ----------

    def valid(self):
        return self._valid

    def seeds(self):
        """Lista ziaren ruchu z pola tekstowego (liczby oddzielone przecinkami lub spacjami) albo None, jeśli niepoprawne."""
        parts = [s for s in re.split(r"[,\s;]+", self.seed_edit.text().strip()) if s]
        if not parts or not all(s.isdigit() and int(s) <= 2147483647 for s in parts):
            return None
        out = []
        for s in parts:
            v = int(s)
            if v not in out:
                out.append(v)
        return out

    def window(self):
        a, b = self.start_edit.time(), self.end_edit.time()
        return a.hour() * 3600 + a.minute() * 60, b.hour() * 3600 + b.minute() * 60

    def spec(self):
        """Opis wybranego okna dla workerów albo None, jeśli brak danych lub okno niedozwolone."""
        if not self._valid:
            return None
        t0, t1 = self.window()
        return {"profile": self.profile, "t0": t0, "t1": t1,
                "warmup": self.warmup_spin.value() * 60, "multiplier": self.mult_spin.value(),
                "seeds": self.seeds()}

    def set_profile(self, profile, info=""):
        """Ustawia profil (też z innego panelu); None czyści dane."""
        self.profile = profile
        self.file_label.setText(info if profile is not None else "")
        if profile is not None:
            S = profile.STEP
            lo = QTime(0, 0).addSecs(min(profile.first * S, 86399))
            hi = QTime(0, 0).addSecs(min(profile.last * S, 86399))
            for e in (self.start_edit, self.end_edit):
                e.blockSignals(True)
                e.setTimeRange(lo, hi)
                e.blockSignals(False)
            self.end_edit.blockSignals(True)
            self.end_edit.setTime(QTime(0, 0).addSecs(min(profile.first * S + 3600, min(profile.last * S, 86399))))
            self.end_edit.blockSignals(False)
            self.start_edit.blockSignals(True)
            self.start_edit.setTime(lo)
            self.start_edit.blockSignals(False)
        else:
            for e in (self.start_edit, self.end_edit):
                e.blockSignals(True)
                e.setTimeRange(QTime(0, 0), QTime(23, 59))
                e.blockSignals(False)
        self._update_status()

    def _load_clicked(self):
        path, _ = QFileDialog.getOpenFileName(self, "Wczytaj natężenie ruchu", "",
                                              "Excel / CSV (*.xlsx *.xlsm *.csv)")
        if not path:
            return
        try:
            profile = load_profile(path)
        except Exception as e:
            QMessageBox.warning(self, "Nie można wczytać danych", f"{type(e).__name__}: {e}")
            return
        S = profile.STEP
        info = (f"{os.path.basename(path)}: {len(profile.keys)} punktów, "
                f"{format_time_of_day(profile.first * S)}–{format_time_of_day(profile.last * S)}")
        if profile.missing:
            runs = profile.missing_runs()
            info += (f"; brakuje {len(profile.missing)} punktów w {len(runs)} przerwach: "
                     + ", ".join(f"{format_time_of_day(a)}–{format_time_of_day(b)}" for a, b, _ in runs[:4])
                     + (" …" if len(runs) > 4 else ""))
        else:
            info += "; bez braków"
        self.set_profile(profile, info)
        self.profile_loaded.emit(profile, info)

    def _counts_clicked(self):
        path, _ = QFileDialog.getOpenFileName(self, "Wczytaj manewry na skrzyżowaniach", "",
                                              "Excel / CSV (*.xlsx *.xlsm *.csv)")
        if not path:
            return
        try:
            rows = read_rows(path)
            self.profile.load_counts(rows[0], rows[1:])
        except Exception as e:
            QMessageBox.warning(self, "Nie można wczytać skrzyżowań", f"{type(e).__name__}: {e}")
            return
        info = (self.file_label.text().split("\n")[0] +
                f"\nSkrzyżowania: {os.path.basename(path)}, {len(self.profile.counts)} manewrów")
        self.file_label.setText(info)
        self.profile_loaded.emit(self.profile, info)

    def _clear_clicked(self):
        self.set_profile(None)
        self.profile_loaded.emit(None, "")

    # ---------- stan i wykres ----------

    def _update_status(self, *_args):
        p = self.profile
        for w in (self.start_edit, self.end_edit, self.mult_spin, self.warmup_spin,
                  self.seed_edit, self.interpolate_checkbox):
            w.setEnabled(p is not None)
        self.counts_button.setEnabled(getattr(p, "by_class", False))
        ok = False
        if p is None:
            self.status_label.setStyleSheet("color: #c62828;")
            self.status_label.setText("Dane o natężeniu ruchu są wymagane — wczytaj plik, aby uruchomić symulację.")
        else:
            t0, t1 = self.window()
            interp = self.interpolate_checkbox.isChecked()
            ok, msg = p.window_ok(t0, t1, interp)
            if ok and self.seeds() is None:
                ok, msg = False, "Ziarna ruchu: podaj liczby całkowite oddzielone przecinkami, np. 42, 7, 99."
            ranges = ", ".join(f"{format_time_of_day(a)}–{format_time_of_day(b)}" for a, b in p.segments(interp))
            text = f"Dostępne zakresy: {ranges}."
            if ok:
                text += f" Okno: {(t1 - t0) / 60:.0f} min."
                if t1 - t0 > 2 * 3600:
                    text += " Uwaga: długie okno wydłuża każdą symulację."
                self.status_label.setStyleSheet("")
            else:
                text += "\n" + msg
                self.status_label.setStyleSheet("color: #c62828;")
            self.status_label.setText(text)
        self._valid = ok
        self._draw(ok)
        self.changed.emit()

    def _draw(self, window_ok):
        ax = self.ax
        ax.clear()
        p = self.profile
        if p is None:
            ax.text(0.5, 0.5, "Brak wczytanych danych o natężeniu", ha="center", va="center",
                    transform=ax.transAxes, color="gray")
            ax.set_xticks([])
            ax.set_yticks([])
        elif getattr(p, "by_class", False):
            S = p.STEP
            for cls in p.used:
                xs, ys = p.curves[cls]
                ax.plot(xs / 3600, ys, lw=1.2, label=cls)
            if not self.interpolate_checkbox.isChecked():
                for a, b, _n in p.missing_runs():
                    ax.axvspan(a / 3600, b / 3600, color="red", alpha=0.18)
            t0, t1 = self.window()
            ax.axvspan(t0 / 3600, t1 / 3600, color="tab:green" if window_ok else "orange", alpha=0.25)
            ax.set_xlim(p.first * S / 3600, p.last * S / 3600)
            ax.set_ylabel("poj./h na wlot")
            ax.legend(fontsize=7)
        else:
            S = p.STEP
            interp = self.interpolate_checkbox.isChecked()
            for k0, k1 in zip(p.keys[:-1], p.keys[1:]):
                solid = (k1 == k0 + 1)
                ax.plot([k0 * S / 3600, k1 * S / 3600], [p.values[k0], p.values[k1]],
                        "-" if solid else "--", color="tab:blue" if solid else "gray", lw=1.2)
            ax.plot([k * S / 3600 for k in p.keys], [p.values[k] for k in p.keys], "o", color="tab:blue", ms=3)
            if interp:
                if p.missing:
                    ax.plot([k * S / 3600 for k in p.missing], [p.rate(k * S) for k in p.missing],
                            "o", mfc="none", mec="gray", ms=3)
            else:
                for a, b, _n in p.missing_runs():
                    ax.axvspan((a - S / 2) / 3600, (b + S / 2) / 3600, color="red", alpha=0.18)
            t0, t1 = self.window()
            ax.axvspan(t0 / 3600, t1 / 3600, color="tab:green" if window_ok else "orange", alpha=0.25)
            ax.set_xlabel("Godzina")
            ax.set_ylabel("poj./h")
            ax.margins(x=0.02)
        ax.set_title("Natężenie ruchu", fontsize=9)
        try:
            self.figure.tight_layout()
        except Exception:
            pass
        self.canvas.draw()