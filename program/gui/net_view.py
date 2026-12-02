"""Geometria sieci i widok sieci rysowany w Qt."""
import math

import numpy as np
from PySide6.QtWidgets import QWidget
from PySide6.QtCore import Signal, Qt, QPointF
from PySide6.QtGui import (
    QPainter, QPainterPath, QPen, QBrush, QColor, QPixmap, QPolygonF, QFont, QTransform
)

import config  # ustawia sys.path z SUMO_HOME przed importem sumolib
import sumolib

from sumo_utils import static_car_relevant_tls, format_time_of_day


class NetGeometry:
    """Sieć wczytana raz i współdzielona przez wszystkie widoki."""

    def __init__(self, net_file):
        self.net = sumolib.net.readNet(net_file)
        self.road_path = QPainterPath()      # pasy dostępne dla samochodów
        self.other_path = QPainterPath()     # pozostałe pasy (np. tory)
        self.edges = {}                      # odcinki dostępne dla samochodów: id -> informacje
        self.edge_lane_paths = {}            # id -> lista ścieżek pasów (rysowanie blokad i zwężeń)
        self.edge_center = {}                # id -> środek odcinka (x, y)
        self.opposite = {}                   # id -> id odcinka w przeciwnym kierunku (jeśli istnieje)
        seg_a, seg_b, seg_edge, edge_ids, by_nodes = [], [], [], [], {}
        for edge in self.net.getEdges():
            lanes = edge.getLanes()
            is_car = any(lane.allows("passenger") for lane in lanes)
            lane_paths = []
            for lane in lanes:
                shape = [(p[0], p[1]) for p in lane.getShape()]
                lane_path = QPainterPath()
                if len(shape) >= 2:
                    path = self.road_path if lane.allows("passenger") else self.other_path
                    path.moveTo(shape[0][0], shape[0][1])
                    lane_path.moveTo(shape[0][0], shape[0][1])
                    for x, y in shape[1:]:
                        path.lineTo(x, y)
                        lane_path.lineTo(x, y)
                    if is_car:
                        for (x0, y0), (x1, y1) in zip(shape[:-1], shape[1:]):
                            seg_a.append((x0, y0))
                            seg_b.append((x1, y1))
                            seg_edge.append(len(edge_ids))
                lane_paths.append(lane_path)
            if is_car:
                eid = edge.getID()
                edge_ids.append(eid)
                self.edge_lane_paths[eid] = lane_paths
                first = [(p[0], p[1]) for p in lanes[0].getShape()]
                self.edge_center[eid] = (sum(p[0] for p in first) / len(first), sum(p[1] for p in first) / len(first))
                name = edge.getName() if hasattr(edge, "getName") else ""
                self.edges[eid] = {"id": eid, "n_lanes": len(lanes), "speed_kmh": lanes[0].getSpeed() * 3.6,
                                   "length": edge.getLength(), "name": name or "",
                                   "from": edge.getFromNode().getID(), "to": edge.getToNode().getID()}
                by_nodes[(edge.getFromNode().getID(), edge.getToNode().getID())] = eid
        for eid, info in self.edges.items():
            self.opposite[eid] = by_nodes.get((info["to"], info["from"]))
        self._edge_ids = edge_ids
        self._seg_a = np.array(seg_a, dtype=float).reshape(-1, 2)
        self._seg_b = np.array(seg_b, dtype=float).reshape(-1, 2)
        self._seg_edge = np.array(seg_edge, dtype=int)
        self.junction_path = QPainterPath()
        for node in self.net.getNodes():
            shape = [(p[0], p[1]) for p in node.getShape()]
            if len(shape) >= 3:
                self.junction_path.addPolygon(QPolygonF([QPointF(x, y) for x, y in shape]))
                self.junction_path.closeSubpath()
        self.bounds = self.net.getBoundary()   # (xmin, ymin, xmax, ymax)
        self.car_tls_ids = static_car_relevant_tls(self.net)

    def nearest_edge(self, x, y, max_dist):
        """Id najbliższego odcinka dla samochodów w odległości najwyżej max_dist [m] od punktu (x, y) albo None."""
        if len(self._seg_edge) == 0:
            return None
        a, b = self._seg_a, self._seg_b
        d = b - a
        l2 = (d ** 2).sum(axis=1)
        t = np.clip(((x - a[:, 0]) * d[:, 0] + (y - a[:, 1]) * d[:, 1]) / np.where(l2 == 0, 1.0, l2), 0.0, 1.0)
        px, py = a[:, 0] + t * d[:, 0], a[:, 1] + t * d[:, 1]
        dist2 = (x - px) ** 2 + (y - py) ** 2
        k = int(np.argmin(dist2))
        return self._edge_ids[self._seg_edge[k]] if dist2[k] <= max_dist ** 2 else None

    def tls_geometry(self, tls_ids):
        """Dla każdej sygnalizacji: pozycja etykiety i linie na końcach pasów dojazdowych."""
        result = {}
        for tid in tls_ids:
            try:
                tls = self.net.getTLSSecure(tid)
                conns = tls.getConnections()
            except Exception:
                continue
            xs, ys = [], []
            lane_ends = {}
            for in_lane, _out_lane, link_no in conns:
                if link_no < 0:
                    continue
                node_xy = in_lane.getEdge().getToNode().getCoord()
                xs.append(node_xy[0])
                ys.append(node_xy[1])
                lid = in_lane.getID()
                if lid in lane_ends:
                    lane_ends[lid]["links"].append(link_no)
                    continue
                shape = in_lane.getShape()
                if len(shape) < 2:
                    continue
                x0, y0 = shape[-2][0], shape[-2][1]
                x1, y1 = shape[-1][0], shape[-1][1]
                length = math.hypot(x1 - x0, y1 - y0)
                if length == 0:
                    continue
                dx, dy = (x1 - x0) / length, (y1 - y0) / length
                ex, ey = x1 - dx * 0.5, y1 - dy * 0.5
                hw = in_lane.getWidth() / 2.0
                nx, ny = -dy, dx
                lane_ends[lid] = {
                    "a": (ex + nx * hw, ey + ny * hw),
                    "b": (ex - nx * hw, ey - ny * hw),
                    "links": [link_no],
                }
            label = (sum(xs) / len(xs), sum(ys) / len(ys)) if xs else None
            result[tid] = {"label": label, "ends": list(lane_ends.values())}
        return result


class NetworkView(QWidget):
    """Widok sieci: drogi, numery skrzyżowań, światła i pojazdy. Kółko myszy = zoom, przeciąganie = przesuwanie,
    dwuklik = dopasuj do okna."""

    viewChanged = Signal(float, float, float)   # scale, cx, cy (do synchronizacji dwóch widoków)
    edgeClicked = Signal(str)                   # id klikniętego odcinka ("" = kliknięto poza drogą); tylko gdy selectable
    edgeHovered = Signal(str)                   # id odcinka pod kursorem ("" = brak)

    COLOR_BG = QColor("#1b1d21")
    COLOR_ROAD = QColor("#5d636b")
    COLOR_OTHER = QColor("#3a3e44")
    COLOR_JUNCTION = QColor("#4a4f56")
    COLOR_LABEL = QColor("#f2f2f2")
    COLOR_MOVING = QColor("#3ddc84")
    COLOR_STOPPED = QColor("#ff5252")
    COLOR_BLOCKED = QColor("#ff3b30")
    COLOR_NARROWED = QColor("#ff9500")
    COLOR_SELECTED = QColor("#00e5ff")
    COLOR_HOVER = QColor(255, 255, 255, 110)
    SIGNAL_COLORS = {3: QColor("#00e676"), 2: QColor("#ffd600"), 1: QColor("#ff1744"), 0: QColor("#888888")}

    def __init__(self, geom, title=""):
        super().__init__()
        self.geom = geom
        self.title = title
        self.tls_geo = {}
        self.frame = None
        self.setMinimumSize(300, 240)
        self.selectable = False            # czy kliknięcie wybiera odcinek (zakładka z mapą)
        self.selected_edge = None
        self.hover_edge = None
        self.overlay_blocked = set()       # odcinki zablokowane (rysowane na czerwono)
        self.overlay_narrowed = {}         # odcinek -> zamknięte pasy (rysowane na pomarańczowo)
        self._press_pos = None
        self._moved = False

        xmin, ymin, xmax, ymax = geom.bounds
        self.cx = (xmin + xmax) / 2.0
        self.cy = (ymin + ymax) / 2.0
        self.scale = 1.0
        self._auto_fit = True
        self._drag = None
        self._static = None
        self._static_dirty = True

    # ---------- dane ----------

    def set_tls(self, tls_ids):
        self.tls_geo = self.geom.tls_geometry(tls_ids)
        self._static_dirty = True
        self.update()

    def set_frame(self, frame):
        self.frame = frame
        self.update()

    def clear_frame(self):
        self.frame = None
        self.update()

    def set_selectable(self, enabled):
        self.selectable = enabled
        self.setMouseTracking(enabled)

    def set_overlay(self, blocked, narrowed):
        self.overlay_blocked = set(blocked)
        self.overlay_narrowed = {e: list(l) for e, l in narrowed.items()}
        self.update()

    def set_selected(self, edge_id):
        self.selected_edge = edge_id
        self.update()

    def center_on(self, x, y, scale=None):
        """Ustawia środek widoku (i opcjonalnie powiększenie) na punkt w układzie sieci."""
        self.cx, self.cy = x, y
        if scale:
            self.scale = scale
        self._auto_fit = False
        self._changed()

    # ---------- widok ----------

    def _fit(self):
        xmin, ymin, xmax, ymax = self.geom.bounds
        w, h = max(self.width(), 1), max(self.height(), 1)
        self.scale = min(w / max(xmax - xmin, 1.0), h / max(ymax - ymin, 1.0)) * 0.95
        self.cx = (xmin + xmax) / 2.0
        self.cy = (ymin + ymax) / 2.0
        self._static_dirty = True

    def set_view(self, scale, cx, cy):
        self.scale, self.cx, self.cy = scale, cx, cy
        self._auto_fit = False
        self._static_dirty = True
        self.update()

    def _changed(self):
        self._static_dirty = True
        self.update()
        self.viewChanged.emit(self.scale, self.cx, self.cy)

    def resizeEvent(self, event):
        if self._auto_fit:
            self._fit()
        self._static_dirty = True
        super().resizeEvent(event)

    def wheelEvent(self, event):
        pos = event.position()
        wx = self.cx + (pos.x() - self.width() / 2.0) / self.scale
        wy = self.cy - (pos.y() - self.height() / 2.0) / self.scale
        factor = 1.15 ** (event.angleDelta().y() / 120.0)
        self.scale = min(max(self.scale * factor, 0.005), 50.0)
        self.cx = wx - (pos.x() - self.width() / 2.0) / self.scale
        self.cy = wy + (pos.y() - self.height() / 2.0) / self.scale
        self._auto_fit = False
        self._changed()

    def _edge_at(self, pos):
        """Odcinek pod punktem ekranu pos (w tolerancji kilku pikseli) albo None."""
        wx = self.cx + (pos.x() - self.width() / 2.0) / self.scale
        wy = self.cy - (pos.y() - self.height() / 2.0) / self.scale
        return self.geom.nearest_edge(wx, wy, max(8.0 / self.scale, 2.0))

    def _set_hover(self, edge_id):
        if edge_id == self.hover_edge:
            return
        self.hover_edge = edge_id
        info = self.geom.edges.get(edge_id) if edge_id else None
        self.setToolTip("" if not info else
                        f"Odcinek {info['id']}" + (f" ({info['name']})" if info["name"] else "")
                        + f"\npasów: {info['n_lanes']}, limit {info['speed_kmh']:.0f} km/h, długość {info['length']:.0f} m")
        self.edgeHovered.emit(edge_id or "")
        self.update()

    def leaveEvent(self, event):
        if self.selectable:
            self._set_hover(None)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag = event.position()
            self._press_pos = event.position()
            self._moved = False

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self._drag is not None:
            if self.selectable and not self._moved:
                # krótkie drgnięcie nie jest przeciąganiem, żeby kliknięcie mogło wybrać odcinek
                if abs(pos.x() - self._press_pos.x()) < 5 and abs(pos.y() - self._press_pos.y()) < 5:
                    return
                self._moved = True
                self._drag = self._press_pos
            else:
                self._moved = True
            self.cx -= (pos.x() - self._drag.x()) / self.scale
            self.cy += (pos.y() - self._drag.y()) / self.scale
            self._drag = pos
            self._auto_fit = False
            self._changed()
        elif self.selectable:
            self._set_hover(self._edge_at(pos))

    def mouseReleaseEvent(self, event):
        was_click = (self.selectable and event.button() == Qt.LeftButton
                     and self._drag is not None and not self._moved)
        self._drag = None
        if was_click:
            self.edgeClicked.emit(self._edge_at(event.position()) or "")

    def mouseDoubleClickEvent(self, event):
        self._auto_fit = True
        self._fit()
        self._changed()

    # ---------- rysowanie ----------

    def _to_screen(self, x, y):
        return ((x - self.cx) * self.scale + self.width() / 2.0,
                self.height() / 2.0 - (y - self.cy) * self.scale)

    def _world_transform(self):
        t = QTransform()
        t.translate(self.width() / 2.0, self.height() / 2.0)
        t.scale(self.scale, -self.scale)
        t.translate(-self.cx, -self.cy)
        return t

    @staticmethod
    def _short(tid):
        return tid if len(tid) <= 16 else tid[:15] + "…"

    def _render_static(self):
        dpr = self.devicePixelRatioF()
        w, h = max(self.width(), 1), max(self.height(), 1)
        pm = QPixmap(int(w * dpr), int(h * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(self.COLOR_BG)

        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setTransform(self._world_transform())
        p.fillPath(self.geom.junction_path, QBrush(self.COLOR_JUNCTION))
        pen = QPen(self.COLOR_OTHER, max(1.0, 3.2 * self.scale))
        pen.setCosmetic(True)
        pen.setCapStyle(Qt.FlatCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPath(self.geom.other_path)
        pen.setColor(self.COLOR_ROAD)
        p.setPen(pen)
        p.drawPath(self.geom.road_path)
        p.resetTransform()

        # numery skrzyżowań
        font = QFont()
        font.setPointSize(8)
        font.setBold(True)
        p.setFont(font)
        fm = p.fontMetrics()
        for tid, g in self.tls_geo.items():
            if g["label"] is None:
                continue
            sx, sy = self._to_screen(*g["label"])
            text = self._short(tid)
            x = sx - fm.horizontalAdvance(text) / 2.0
            y = sy - 14
            p.setPen(QColor(0, 0, 0, 230))
            for ox, oy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                p.drawText(QPointF(x + ox, y + oy), text)
            p.setPen(self.COLOR_LABEL)
            p.drawText(QPointF(x, y), text)
        p.end()
        self._static = pm

    @classmethod
    def _signal_color(cls, state, links):
        best = 0
        for k in links:
            if k >= len(state):
                continue
            c = state[k]
            if c in "Gg":
                rank = 3
            elif c in "Yy":
                rank = 2
            elif c in "Rr":
                rank = 1
            else:
                rank = 0
            best = max(best, rank)
        return cls.SIGNAL_COLORS[best]

    def _draw_overlays(self, p):
        """Blokady (czerwone), zwężenia (pomarańczowe, tylko zamknięte pasy), odcinek pod kursorem i wybrany."""
        if not (self.overlay_blocked or self.overlay_narrowed or self.selected_edge or self.hover_edge):
            return
        lane_paths = self.geom.edge_lane_paths
        p.save()
        p.setTransform(self._world_transform())
        p.setBrush(Qt.NoBrush)

        def stroke(paths, color, width):
            pen = QPen(color, width)
            pen.setCosmetic(True)
            pen.setCapStyle(Qt.FlatCap)
            p.setPen(pen)
            for path in paths:
                p.drawPath(path)

        w = max(4.0, 3.6 * self.scale)
        if self.hover_edge in lane_paths:
            stroke(lane_paths[self.hover_edge], self.COLOR_HOVER, w + 3)
        for eid in self.overlay_blocked:
            stroke(lane_paths.get(eid, []), self.COLOR_BLOCKED, w)
        for eid, lanes in self.overlay_narrowed.items():
            paths = lane_paths.get(eid, [])
            stroke([paths[k] for k in lanes if k < len(paths)], self.COLOR_NARROWED, w)
        if self.selected_edge in lane_paths:
            stroke(lane_paths[self.selected_edge], self.COLOR_SELECTED, w + 1.5)
        p.restore()

    def paintEvent(self, event):
        if self._static is None or self._static_dirty:
            self._render_static()
            self._static_dirty = False
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.drawPixmap(0, 0, self._static)
        self._draw_overlays(p)

        frame = self.frame
        n_veh = n_stopped = 0
        if frame is not None:
            # światła: kropka na końcu każdego pasa dojazdowego (kolor = najbardziej "otwarty" kierunek z pasa)
            r_sig = max(3.2, 1.3 * self.scale)
            p.setPen(QPen(QColor(0, 0, 0, 200), 1))
            for tid, g in self.tls_geo.items():
                state = frame["tls"].get(tid)
                if not state:
                    continue
                for end in g["ends"]:
                    p.setBrush(self._signal_color(state, end["links"]))
                    mx = (end["a"][0] + end["b"][0]) / 2.0
                    my = (end["a"][1] + end["b"][1]) / 2.0
                    x, y = self._to_screen(mx, my)
                    p.drawEllipse(QPointF(x, y), r_sig, r_sig)

            # pojazdy
            veh = frame["veh"]
            n_veh = len(veh)
            if n_veh:
                sx = (veh[:, 0] - self.cx) * self.scale + self.width() / 2.0
                sy = self.height() / 2.0 - (veh[:, 1] - self.cy) * self.scale
                moving = veh[:, 2] > 0.1
                n_stopped = int((~moving).sum())
                r = min(6.0, max(1.8, 1.6 * self.scale))
                p.setPen(Qt.NoPen)
                for mask, color in ((moving, self.COLOR_MOVING), (~moving, self.COLOR_STOPPED)):
                    p.setBrush(color)
                    for x, y in zip(sx[mask], sy[mask]):
                        p.drawEllipse(QPointF(x, y), r, r)

        # pasek informacyjny
        p.fillRect(0, 0, self.width(), 22, QColor(0, 0, 0, 150))
        p.setPen(QColor("#e8e8e8"))
        font = QFont()
        font.setPointSize(9)
        p.setFont(font)
        info = self.title
        if frame is not None:
            info += f"   {format_time_of_day(frame['t'])}   pojazdów: {n_veh}   stoi: {n_stopped}"
        p.drawText(8, 16, info)
        p.end()