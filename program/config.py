"""Stałe, ścieżki i konfiguracja środowiska SUMO.

Ten moduł jest importowany także w procesach potomnych (multiprocessing, tryb spawn),
więc nie może mieć żadnych zależności od Qt.
"""
import os
import sys

if "SUMO_HOME" in os.environ:
    sys.path.append(os.path.join(os.environ["SUMO_HOME"], "tools"))
else:
    sys.exit("Please set SUMO_HOME")

# katalog projektu (config.py leży w korzeniu projektu)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
NET_FILE = os.path.join(SCRIPT_DIR, "WarszawaM.net.xml")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "tls_settings")
STATE_DIR = os.path.join(SCRIPT_DIR, "tmp_states")

BIN_SECONDS = 15 * 60      # raporty co 15 minut

SIM_SEED = "42"            # ten sam seed dla żywej symulacji i bazy
EVAL_SEEDS = (11, 22)      # ziarna do oceny kandydatów, wynik = średnia
VALIDATION_SEEDS = (33, 44)  # świeże ziarna do potwierdzenia zwycięzcy
MIN_GAIN = 0.005            # zmiana musi być lepsza od kontroli o co najmniej 2%
MAX_DEVIATION = 25.0       # maks. odchylenie fazy od oryginału [s]
MIN_SCORE_TO_TUNE = 100.0  # poniżej tylu sekund stania w oknie nie ma czego poprawiać

# tempo podglądu: ile sekund symulacji przypada na 1 sekundę rzeczywistą (0 = tak szybko, jak się da)
SPEED_OPTIONS = [("maks.", 0), ("×10", 10), ("×30", 30), ("×60", 60), ("×120", 120), ("×300", 300)]

# folder na wygenerowane pliki robocze (trasy, podróże, pula O-D, programy akomodacyjne);
# tworzony automatycznie, pliki są z niego zapisywane i odczytywane
DATA_DIR = os.path.join(SCRIPT_DIR, "data")

# sygnalizacja akomodacyjna (wbudowany w SUMO typ "actuated")
ACT_PROGRAM_ID = "act"
ACTUATED_ADD_FILE = os.path.join(DATA_DIR, "actuated_tls.add.xml")
ACT_TMP_DIR = os.path.join(DATA_DIR, "act_candidates")   # tymczasowe programy kandydatów (usuwane po ocenie)

# granice parametrów sygnalizacji akomodacyjnej do optymalizacji rojem (takie jak pola w interfejsie)
ACT_PARAM_BOUNDS = (
    ("min_pct", 10.0, 100.0),         # min. zielone [% fazy z sieci]
    ("max_pct", 100.0, 500.0),        # maks. zielone [% fazy z sieci]
    ("floor", 1.0, 60.0),             # min. bezwzględne zielone [s]
    ("max_gap", 0.5, 15.0),           # maks. odstęp pojazdów [s]
    ("detector_gap", 0.5, 15.0),      # odległość detektora [s]
    ("passing_time", 0.5, 15.0),      # czas przejazdu detektora [s]
)

# natężenie ruchu z Excela/CSV i okno godzin (wymagane we wszystkich trybach)
WINDOW_ROUTE_FILE = os.path.join(DATA_DIR, "GliwiceMid_window.rou.xml")
OD_POOL_FILE = os.path.join(DATA_DIR, f"od_pool_{os.path.basename(NET_FILE)}.trips.xml")
TEMP_TRIPS_FILE = os.path.join(DATA_DIR, "temp_window.trips.xml")

# format pliku z układem świateł
LAYOUT_FORMAT = "sumo_optimizer_layout"