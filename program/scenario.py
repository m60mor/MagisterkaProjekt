"""Scenariusz zmian w sieci drogowej: zablokowane odcinki i zwężenia jezdni (bez Qt i bez SUMO).

Zmiana ma odcinek (identyfikator krawędzi SUMO), rodzaj (blokada albo zwężenie), przy zwężeniu numery
zamykanych pasów (w SUMO pas 0 to skrajny prawy) oraz opcjonalny przedział czasu (sekundy od północy).
Brak czasu oznacza cały przebieg symulacji.
"""
import json
import os

from sumo_utils import format_time_of_day, parse_time_cell

SCENARIO_FORMAT = "sumo_optimizer_scenario"
KIND_BLOCK = "block"      # odcinek całkowicie zamknięty
KIND_NARROW = "narrow"    # zamknięte wybrane pasy odcinka (np. z 2 pasów zostaje 1)
KIND_LABELS = {KIND_BLOCK: "Blokada", KIND_NARROW: "Zwężenie"}


class Scenario:
    def __init__(self, items=None):
        self.items = [dict(i) for i in (items or [])]

    # ---------- tworzenie i edycja ----------

    @staticmethod
    def make_item(edge, kind, lanes=None, t_from=None, t_to=None, note=""):
        if kind not in (KIND_BLOCK, KIND_NARROW):
            raise ValueError(f"nieznany rodzaj zmiany: {kind}")
        lanes = sorted({int(x) for x in (lanes or [])}) if kind == KIND_NARROW else []
        if kind == KIND_NARROW and not lanes:
            raise ValueError("Zwężenie wymaga numeru zamykanego pasa.")
        if t_from is not None and t_to is not None and t_to <= t_from:
            raise ValueError("Koniec przedziału musi być późniejszy niż początek.")
        return {"edge": str(edge), "type": kind, "lanes": lanes,
                "from": None if t_from is None else float(t_from),
                "to": None if t_to is None else float(t_to), "note": str(note or "")}

    def add(self, edge, kind, lanes=None, t_from=None, t_to=None, note=""):
        """Dodaje zmianę i ją zwraca; jeśli identyczna już istnieje, zwraca None."""
        item = self.make_item(edge, kind, lanes, t_from, t_to, note)
        if item in self.items:
            return None
        self.items.append(item)
        return item

    def remove(self, index):
        del self.items[index]

    def clear(self):
        self.items.clear()

    def __len__(self):
        return len(self.items)

    # ---------- zapytania ----------

    def blocked_edges(self):
        return {i["edge"] for i in self.items if i["type"] == KIND_BLOCK}

    def narrowed(self):
        """{odcinek: posortowana lista zamykanych pasów} (suma po wszystkich zwężeniach odcinka)."""
        out = {}
        for i in self.items:
            if i["type"] == KIND_NARROW:
                out.setdefault(i["edge"], set()).update(i["lanes"])
        return {e: sorted(v) for e, v in out.items()}

    def active_at(self, t):
        """Zmiany obowiązujące w chwili t (sekundy od północy)."""
        return Scenario([i for i in self.items
                         if (i["from"] is None or i["from"] <= t) and (i["to"] is None or t < i["to"])])

    def describe(self):
        n_block = sum(1 for i in self.items if i["type"] == KIND_BLOCK)
        n_narrow = len(self.items) - n_block
        if not self.items:
            return "brak zmian w sieci"
        return f"{len(self.items)} zmian: {n_block} blokad, {n_narrow} zwężeń"

    # ---------- zapis i odczyt ----------

    def to_dict(self, net=""):
        def fmt(x):
            return None if x is None else format_time_of_day(x)
        changes = []
        for i in self.items:
            ch = {"edge": i["edge"], "type": i["type"], "from": fmt(i["from"]), "to": fmt(i["to"])}
            if i["type"] == KIND_NARROW:
                ch["lanes"] = list(i["lanes"])
            if i["note"]:
                ch["note"] = i["note"]
            changes.append(ch)
        return {"format": SCENARIO_FORMAT, "version": 1, "net": net, "changes": changes}

    @classmethod
    def from_dict(cls, data, name="plik"):
        if not isinstance(data, dict) or data.get("format") != SCENARIO_FORMAT:
            raise ValueError(f"{name}: to nie jest plik scenariusza zmian w sieci.")
        scenario = cls()
        for k, ch in enumerate(data.get("changes", []), 1):
            try:
                t_from = parse_time_cell(ch["from"]) if ch.get("from") else None
                t_to = parse_time_cell(ch["to"]) if ch.get("to") else None
                if (ch.get("from") and t_from is None) or (ch.get("to") and t_to is None):
                    raise ValueError("niepoprawna godzina")
                item = cls.make_item(ch["edge"], ch["type"], ch.get("lanes"), t_from, t_to, ch.get("note", ""))
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{name}: zmiana {k}: {e}")
            if item not in scenario.items:
                scenario.items.append(item)
        return scenario

    # ---------- zgodność z siecią ----------

    def check_against_net(self, edge_lanes):
        """edge_lanes: {odcinek: liczba pasów}. Zwraca (scenariusz z użytecznymi zmianami, błędy, ostrzeżenia).
        Zmiany z nieznanym odcinkiem albo nieistniejącym pasem są pomijane, a zwężenie zamykające wszystkie
        pasy odcinka jest pomijane jako blokada w przebraniu."""
        errors, warnings, usable = [], [], []
        for k, i in enumerate(self.items, 1):
            n = edge_lanes.get(i["edge"])
            if n is None:
                warnings.append(f"zmiana {k}: odcinka {i['edge']} nie ma w sieci (albo nie jest dostępny dla samochodów) — pomijam")
            elif i["type"] == KIND_NARROW and max(i["lanes"]) >= n:
                warnings.append(f"zmiana {k}: odcinek {i['edge']} ma {n} pasów, a zwężenie zamyka pas {max(i['lanes'])} — pomijam")
            elif i["type"] == KIND_NARROW and len(i["lanes"]) >= n:
                warnings.append(f"zmiana {k}: zwężenie odcinka {i['edge']} zamyka wszystkie pasy — użyj blokady; pomijam")
            else:
                usable.append(i)
        return Scenario(usable), errors, warnings


def save_scenario(path, scenario, net=""):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(scenario.to_dict(os.path.basename(net) if net else ""), f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def load_scenario(path):
    name = os.path.basename(path)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise ValueError(f"{name}: to nie jest poprawny plik JSON.")
    return Scenario.from_dict(data, name)