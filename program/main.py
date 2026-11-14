import sys
import multiprocessing as mp

#DO USUNIĘCIA ?
import config  # musi być pierwszy: weryfikuje ścierzkę SUMO_HOME (program) i ustawia sys.path
from config import NET_FILE

from PySide6.QtWidgets import QApplication

from gui.net_view import NetGeometry
from gui.main_window import MainWindow

if __name__ == "__main__":
    mp.freeze_support()   # multiprocessing na windows
    app = QApplication(sys.argv)
    try:
        geometry = NetGeometry(NET_FILE)
    except Exception as e:
        sys.exit(f"Nie można wczytać sieci {NET_FILE}: {e}")
    window = MainWindow(geometry)
    window.show()
    sys.exit(app.exec())