"""Parametry algorytmu rojowego: przycisk obok listy algorytmów otwiera okno modalne z polami
wybranego algorytmu (zatwierdzenie zapisuje wartości, anulowanie je odrzuca)."""
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFormLayout, QVBoxLayout, QHBoxLayout, QWidget,
                               QDoubleSpinBox, QSpinBox, QPushButton, QLabel)

from algorithms import ALGO_DEFAULTS, ALGO_PARAMS, describe_algo_params

# (klucz w cfg, etykieta, typ: d = liczba rzeczywista / i = całkowita, min, maks, krok, miejsca po przecinku, sufiks, podpowiedź)
SPEC = {
    "PSO": [
        ("pso_w0", "Inercja początkowa", "d", 0.0, 1.5, 0.05, 2, "",
         "Jak bardzo cząstka zachowuje poprzednią prędkość na początku. Większa inercja = szersze przeszukiwanie. "
         "Typowo 0,9 malejąca do 0,4; domyślnie 0,5 (stała)."),
        ("pso_w1", "Inercja końcowa", "d", 0.0, 1.5, 0.05, 2, "",
         "Inercja w ostatniej iteracji (zmienia się liniowo od początkowej). Taka sama jak początkowa = inercja stała."),
        ("pso_neighbors", "Sąsiedztwo (0 = globalne)", "i", 0, 50, 1, 0, "",
         "Promień sąsiedztwa pierścieniowego: cząstka kieruje się do najlepszej pozycji wśród tylu sąsiadów z każdej "
         "strony. 0 = wszystkie cząstki kierują się do jednego globalnego najlepszego. Mniejsze sąsiedztwo = wolniejsza "
         "zbieżność, rzadsze utykanie."),
        ("pso_stagnation", "Restart zastałych cząstek po", "i", 0, 100, 1, 0, " iter.",
         "Cząstka, która tyle iteracji nie poprawiła swojego wyniku, dostaje nową losową pozycję. 0 = wyłączone. "
         "Globalny najlepszy wynik nigdy nie jest tracony."),
    ],
    "ABC": [
        ("abc_limit", "Limit prób źródła", "i", 1, 100, 1, 0, "",
         "Po ilu nieudanych próbach źródło pokarmu jest porzucane i zastępowane przez zwiadowczynię. "
         "Większy limit = dłuższe dopracowywanie jednego miejsca."),
        ("abc_scout_random", "Zwiadowcy losujący w całym zakresie", "d", 0.0, 100.0, 5.0, 0, " %",
         "Jaki odsetek zwiadowczyń losuje nową pozycję w całym dozwolonym zakresie (reszta losuje wokół punktu "
         "startowego). 0 = tak jak dotąd."),
    ],
    "FA": [
        ("fa_alpha", "Alfa początkowe", "d", 0.0, 50.0, 0.5, 2, "",
         "Początkowa siła losowego kroku świetlika (w jednostkach zmiennej, np. sekundach)."),
        ("fa_decay", "Spadek alfa (mnożnik na iterację)", "d", 0.5, 1.0, 0.005, 3, "",
         "Alfa jest mnożone przez tę wartość po każdej iteracji. Bliżej 1 = wolniejszy spadek, dłużej szerokie przeszukiwanie."),
        ("fa_gamma", "Gamma (pochłanianie światła)", "d", 0.0, 1.0, 0.0005, 4, "",
         "Większa gamma = świetlik jest przyciągany głównie przez najbliższe jaśniejsze, czyli bardziej lokalnie."),
    ],
    "ACO": [
        ("aco_q", "q (mniej zachłanny wybór)", "d", 0.01, 2.0, 0.05, 2, "",
         "Większe q = rozwiązania z dalszych miejsc archiwum są wybierane częściej (mniej zachłanne)."),
        ("aco_xi", "xi (szerokość próbkowania)", "d", 0.05, 3.0, 0.05, 2, "",
         "Większe xi = nowe rozwiązania są losowane z szerszego rozkładu wokół wybranego z archiwum."),
        ("aco_archive", "Rozmiar archiwum (0 = jak osobniki)", "i", 0, 500, 1, 0, "",
         "Ile najlepszych rozwiązań pamięta archiwum. Większe archiwum zachowuje większą różnorodność, ale jego "
         "początkowa ocena kosztuje tyle symulacji, ile ma rozwiązań."),
    ],
}


class AlgoParamsDialog(QDialog):
    """Modalne okno z parametrami jednego algorytmu. values() zwraca słownik tylko jego parametrów."""

    def __init__(self, algo, values, parent=None):
        super().__init__(parent)
        self.algo = algo
        self.setWindowTitle(f"Parametry algorytmu: {algo}")
        self.setModal(True)
        self.setMinimumWidth(520)
        self._widgets = {}
        form = QFormLayout()
        for key, label, kind, lo, hi, step, decimals, suffix, tip in SPEC[algo]:
            if kind == "d":
                w = QDoubleSpinBox()
                w.setDecimals(decimals)
                w.setRange(lo, hi)
                w.setValue(float(values.get(key, ALGO_DEFAULTS[key])))
            else:
                w = QSpinBox()
                w.setRange(lo, hi)
                w.setValue(int(values.get(key, ALGO_DEFAULTS[key])))
            w.setSingleStep(step)
            if suffix:
                w.setSuffix(suffix)
            w.setToolTip(tip)
            desc = QLabel(tip)
            desc.setWordWrap(True)
            desc.setStyleSheet("color: #666; font-size: 9pt;")
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 8)
            cell_layout.addWidget(w)
            cell_layout.addWidget(desc)
            form.addRow(label + ":", cell)
            self._widgets[key] = w

        note = QLabel("Wartości domyślne odtwarzają standardowe działanie algorytmu.")
        note.setWordWrap(True)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        box.button(QDialogButtonBox.Ok).setText("OK")
        box.button(QDialogButtonBox.Cancel).setText("Anuluj")
        box.button(QDialogButtonBox.RestoreDefaults).setText("Przywróć domyślne")
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        box.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self.reset)
        layout = QVBoxLayout(self)
        layout.addWidget(note)
        layout.addLayout(form)
        layout.addWidget(box)

    def values(self):
        return {key: widget.value() for key, widget in self._widgets.items()}

    def reset(self):
        for key, w in self._widgets.items():
            w.setValue(float(ALGO_DEFAULTS[key]) if isinstance(w, QDoubleSpinBox) else int(ALGO_DEFAULTS[key]))


class AlgoParamsPanel(QWidget):
    """Przycisk „Parametry…” powiązany z listą wyboru algorytmu. Okno modalne pokazuje pola tylko aktualnie
    wybranego algorytmu, a wartości wszystkich algorytmów są pamiętane między otwarciami.
    values() zwraca słownik gotowy do dopisania do cfg algorytmu."""

    def __init__(self, algo_combo, parent=None):
        super().__init__(parent)
        self.algo_combo = algo_combo
        self._values = dict(ALGO_DEFAULTS)
        self.button = QPushButton("Parametry…")
        self.button.setMinimumWidth(135)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.button)
        self.button.clicked.connect(self.open_dialog)
        algo_combo.currentTextChanged.connect(self._refresh)
        self._refresh()

    def values(self):
        return dict(self._values)

    def open_dialog(self):
        algo = self.algo_combo.currentText()
        dialog = AlgoParamsDialog(algo, self._values, self.window())
        if dialog.exec() == QDialog.Accepted:
            self._values.update(dialog.values())
            self._refresh()

    def _refresh(self, *_args):
        algo = self.algo_combo.currentText()
        if algo not in ALGO_PARAMS:
            return
        changed = any(self._values[k] != ALGO_DEFAULTS[k] for k in ALGO_PARAMS[algo])
        self.button.setText("Parametry… *" if changed else "Parametry…")      # * = wartości zmienione względem domyślnych
        font = self.button.font()
        font.setBold(changed)
        self.button.setFont(font)
        self.button.setToolTip(f"{algo}: {describe_algo_params(algo, self._values)}"
                               + ("" if changed else " (domyślne)"))