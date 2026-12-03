"""Waterfall (fréquence × n° de sweep) avec échelle de couleurs calibrée (pyqtgraph).

Présentation : axe des fréquences LOGARITHMIQUE (l'image est rééchantillonnée sur une
grille uniforme en log f), couleur = LOG₁₀ de la grandeur (les niveaux manuels et
`levels` restent exprimés en valeurs linéaires), palette pleine teinte (tout le cercle
HSV, violet → rouge) pour un maximum de nuances discernables.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QRectF
from PyQt5.QtGui import QColor


class LogHzAxis(pg.AxisItem):
    """Axe log dont les graduations affichent la fréquence réelle (« 400 MHz »)."""

    def logTickStrings(self, values, scale, spacing):
        return [pg.siFormat(10.0**v, suffix="Hz") for v in values]


def full_hue_colormap(n: int = 256) -> pg.ColorMap:
    """Palette « toutes les nuances » : teinte HSV de 300° (violet) à 0° (rouge)."""
    pos = np.linspace(0.0, 1.0, n)
    rgb = [QColor.fromHsvF(float((1.0 - p) * 300.0 / 360.0), 1.0, 1.0).getRgb() for p in pos]
    return pg.ColorMap(pos, np.array(rgb, dtype=np.ubyte))


class Waterfall(pg.PlotWidget):
    """Une ligne par sweep (le plus récent en haut), couleur = valeur, barre de couleurs à droite.

    Échelle : automatique (percentiles 1–99 % des données affichées) ou manuelle (lo, hi).
    `levels`, `set_manual_levels` et `set_scale` sont en valeurs LINÉAIRES ; la
    conversion log de l'affichage (image + barre) est interne.
    """

    def __init__(
        self,
        title: str,
        label: str,
        depth: int = 100,
        cmap: Optional[pg.ColorMap] = None,
        aux_label: Optional[str] = None,
        n_iso: int = 6,
    ):
        """aux_label : si donné, une 2e grandeur (aux) est tracée en isocontours par-dessus."""
        super().__init__(title=title, axisItems={"bottom": LogHzAxis(orientation="bottom")})
        self.base_title = title
        self.depth = depth
        self.aux_label = aux_label
        self.n_iso = n_iso
        self.rows: list = []  # tableaux (N,) ; le plus ancien en premier
        self.aux_rows: list = []  # idem pour la grandeur tracée en isocontours
        self._iso: list = []
        self._iso_txt: Optional[pg.TextItem] = None  # liste des niveaux, dans le graphe
        self.first_seq = 0
        self.seq = 0
        self.freqs: Optional[np.ndarray] = None
        self._lg: Optional[np.ndarray] = None  # grille uniforme en log10(f)
        self._i0 = self._i1 = self._w = None  # poids de rééchantillonnage log
        self.auto = True
        self.manual: Tuple[float, float] = (0.0, 1.0)
        self.levels: Tuple[float, float] = (0.0, 1.0)  # niveaux effectifs (LINÉAIRES)
        self._dirty = False  # rendu image/isocontours différé tant que le widget est masqué
        self.setLabel("bottom", "Fréquence (échelle log)")
        self.getPlotItem().getAxis("bottom").setLogMode(True)
        self.setLabel("left", "n° de sweep")
        self.img = pg.ImageItem(axisOrder="col-major")
        self.getPlotItem().addItem(self.img)
        self.bar = pg.ColorBarItem(
            values=(0, 1),
            colorMap=cmap or full_hue_colormap(),
            label=f"log₁₀({label})",
            interactive=False,
            width=15,
        )
        self.bar.setImageItem(self.img, insert_in=self.getPlotItem())
        if aux_label is not None:
            self._iso_txt = pg.TextItem(color="w", anchor=(0, 0), fill=(0, 0, 0, 150))
            self._iso_txt.setZValue(20)
            self.addItem(self._iso_txt, ignoreBounds=True)
            self._iso_txt.setVisible(False)

    # -- données ---------------------------------------------------------------
    def clear_data(self):
        self.rows.clear()
        self.aux_rows.clear()
        self.freqs = None
        self._lg = self._i0 = self._i1 = self._w = None
        self.img.clear()
        self._clear_iso()

    def _clear_iso(self):
        if self._iso_txt is not None:
            self._iso_txt.setVisible(False)
        for it in self._iso:
            it.setParentItem(None)
            if it.scene() is not None:
                it.scene().removeItem(it)
        self._iso.clear()

    def _set_grid(self, freqs: np.ndarray):
        """Précalcule le rééchantillonnage linéaire -> grille uniforme en log10(f)."""
        self.freqs = freqs
        lf = np.log10(np.maximum(freqs, 1.0))
        self._lg = np.linspace(lf[0], lf[-1], lf.size)
        if lf.size > 1 and lf[-1] > lf[0]:
            i1 = np.clip(np.searchsorted(lf, self._lg), 1, lf.size - 1)
            self._i0 = i1 - 1
            self._i1 = i1
            self._w = (self._lg - lf[self._i0]) / (lf[i1] - lf[self._i0])
        else:
            self._i0 = self._i1 = np.zeros(lf.size, dtype=int)
            self._w = np.zeros(lf.size)

    def _resample_log(self, arr: np.ndarray) -> np.ndarray:
        """(n, N) sur la grille linéaire -> (n, N) sur la grille uniforme en log f."""
        return arr[:, self._i0] * (1.0 - self._w) + arr[:, self._i1] * self._w

    def push(self, freqs, values, aux=None):
        freqs = np.asarray(freqs, dtype=float)
        values = np.asarray(values, dtype=float)
        if (
            self.freqs is None
            or self.freqs.shape != freqs.shape
            or not np.allclose(self.freqs, freqs, rtol=0, atol=1.0)
        ):
            self.clear_data()  # autre grille de fréquences : on repart de zéro
            self._set_grid(freqs)
            self.first_seq = self.seq
        self.rows.append(values)
        if self.aux_label is not None:
            self.aux_rows.append(np.asarray(aux, dtype=float))
        self.seq += 1
        self._trim()
        self._render()

    def _trim(self):
        extra = len(self.rows) - self.depth
        if extra > 0:
            del self.rows[:extra]
            del self.aux_rows[:extra]
            self.first_seq = self.seq - len(self.rows)

    def set_depth(self, depth: int):
        self.depth = max(1, int(depth))
        if len(self.rows) > self.depth:
            self._trim()
            self._render()

    def set_n_iso(self, n: int):
        self.n_iso = max(0, int(n))
        self._render()

    # -- échelle de couleurs ---------------------------------------------------
    def set_auto(self, on: bool):
        self.auto = bool(on)
        self._render()

    def set_manual_levels(self, lo: float, hi: float):
        if hi > lo:
            self.manual = (float(lo), float(hi))
            self._render()

    def set_scale(self, lo: float, hi: float, auto: bool):
        """Échelle manuelle + mode auto en UN seul rendu (évite 2 rendus complets par sweep)."""
        if hi > lo:
            self.manual = (float(lo), float(hi))
        self.auto = bool(auto)
        self._render()

    def _compute_levels(self, arr):
        if not self.auto:
            return self.manual
        ok = arr[np.isfinite(arr)]
        if ok.size == 0:
            return self.levels
        lo, hi = np.percentile(ok, [1, 99])
        if hi <= lo:
            hi = lo + 1e-9 + abs(lo) * 1e-6
        return float(lo), float(hi)

    @staticmethod
    def _log_clip(arr, floor):
        """log10 avec plancher : non fini ou ≤ 0 -> bas de l'échelle."""
        return np.log10(np.where(np.isfinite(arr) & (arr > 0.0), arr, floor))

    def _render(self):
        if not self.rows:
            self.img.clear()
            return
        arr = np.array(self.rows)  # (n, N)
        lo, hi = self.levels = self._compute_levels(arr)  # peu coûteux : toujours à jour
        if not self.isVisibleTo(self.window()):
            self._dirty = True  # image + isocontours (coûteux) seulement quand visible
            return
        self._dirty = False
        pos = arr[np.isfinite(arr) & (arr > 0.0)]
        if pos.size == 0:
            self.img.clear()  # rien de strictement positif : pas d'échelle log possible
            return
        floor = float(pos.min())
        # non fini ou ≤ 0 -> plancher AVANT rééchantillonnage (sinon l'interpolation
        # mélange des valeurs invalides) ; le log est alors toujours défini
        clean = np.where(np.isfinite(arr) & (arr > 0.0), arr, floor)
        data = np.log10(self._resample_log(clean))
        llo = np.log10(lo) if lo > 0.0 else np.log10(floor)  # niveaux manuels respectés
        lhi = np.log10(hi) if hi > 0.0 else np.log10(floor)
        if lhi <= llo:
            lhi = llo + 1e-9
        self.img.setImage(data.T, autoLevels=False)  # col-major : (N freqs, n sweeps)
        self.bar.setLevels((llo, lhi))
        lg = self._lg
        step = (lg[-1] - lg[0]) / max(lg.size - 1, 1)
        n = len(self.rows)
        self.img.setRect(QRectF(lg[0] - step / 2, self.first_seq, lg[-1] - lg[0] + step, n))
        self.setXRange(float(lg[0]), float(lg[-1]), padding=0)
        self.setYRange(self.first_seq, self.first_seq + n, padding=0)
        self._render_iso()

    def _render_iso(self):
        """Isocontours de la grandeur aux (niveaux GÉOMÉTRIQUES, étiquetés en linéaire)."""
        self._clear_iso()
        if self.aux_label is None:
            return
        if self.n_iso < 1 or len(self.aux_rows) < 2:
            return
        a = np.array(self.aux_rows)
        ok = np.isfinite(a) & (a > 0.0)
        if not ok.any():
            return
        a = self._log_clip(self._resample_log(np.where(ok, a, np.median(a[ok]))), a[ok].min())
        a = pg.gaussianFilter(a.T, (1.0, 0.7))  # (N freqs, n sweeps), comme l'image col-major
        lo, hi = np.percentile(a, [5, 95])
        if hi <= lo:
            return
        levels = np.linspace(lo, hi, self.n_iso + 2)[1:-1]
        for lv in levels:
            it = pg.IsocurveItem(data=a, level=float(lv), pen=pg.mkPen("w", width=1))
            it.setParentItem(self.img)
            self._iso.append(it)
        vals = ", ".join(f"{10.0**lv:.3g}" for lv in levels)
        self._iso_txt.setText(f"isocontours {self.aux_label} : {vals}")
        n = len(self.rows)
        self._iso_txt.setPos(float(self._lg[0]), self.first_seq + n)  # coin haut-gauche
        self._iso_txt.setVisible(True)

    def showEvent(self, ev):
        super().showEvent(ev)
        if self._dirty:
            self._render()
