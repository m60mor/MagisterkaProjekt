"""Małe pomocnicze elementy interfejsu: tabela przedziałów czasu i wybór tempa podglądu."""
from PySide6.QtWidgets import QComboBox, QTableWidget, QTableWidgetItem, QHeaderView

from config import BIN_SECONDS, SPEED_OPTIONS
from sumo_utils import format_time_of_day


def make_time_table(name_a, name_b):
    """Tabela średnich wartości w przedziałach 15-minutowych (wiersze dodaje reset_time_table)."""
    table = QTableWidget()
    table.setColumnCount(7)
    table.setHorizontalHeaderLabels([
        "Godzina",
        f"{name_a}: śr. postój [s/poj.]", f"{name_a}: śr. ruch [s/poj.]", f"{name_a}: śr. prędkość [km/h]",
        f"{name_b}: śr. postój [s/poj.]", f"{name_b}: śr. ruch [s/poj.]", f"{name_b}: śr. prędkość [km/h]",
    ])
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    return table


def reset_time_table(table, n_bins, t0):
    """Przygotowuje n_bins wierszy z godzinami zaczynającymi się od t0 (s od północy)."""
    table.setRowCount(n_bins)
    for i in range(n_bins):
        table.setItem(i, 0, QTableWidgetItem(format_time_of_day(t0 + i * BIN_SECONDS)))
        for col in range(1, 7):
            table.setItem(i, col, QTableWidgetItem(""))


def make_speed_combo(default_value=60):
    combo = QComboBox()
    for label, value in SPEED_OPTIONS:
        combo.addItem(label, value)
    combo.setCurrentIndex(max(0, [v for _, v in SPEED_OPTIONS].index(default_value)))
    return combo