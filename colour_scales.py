# -*- coding: utf-8 -*-
"""Colour ramps (shared with the Crustal Flow Mode plugin): a selection of Matplotlib
ramps plus those of colour_scales.json (Scientific Colour Maps 8 by Fabio
Crameri, MIT licence - see LICENCE_ScientificColourMaps.txt -, FreezeWarm and
plasma in 20 classes).

The ramps are built as Colormap objects on demand and are not registered in
Matplotlib, so other plugins sharing the interpreter are not affected."""

import json
import os

import matplotlib
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from qgis.PyQt.QtGui import QColor, QIcon, QPixmap, QPainter, QLinearGradient

MATPLOTLIB_GROUP = 'Matplotlib'
_MATPLOTLIB_RAMPS = ('plasma', 'viridis', 'inferno', 'magma', 'cividis', 'turbo',
                     'coolwarm', 'RdYlBu_r', 'Spectral_r')
_DATA_FILE = os.path.join(os.path.dirname(__file__), 'colour_scales.json')
_custom = None  # {name: {'colors': [...], 'discrete': bool, 'group': str}}
_cache = {}


def _custom_ramps():
    global _custom
    if _custom is None:
        _custom = {}
        try:
            with open(_DATA_FILE, encoding='utf-8') as handle:
                for group, ramps in json.load(handle).items():
                    for name, ramp in ramps.items():
                        _custom[name] = dict(ramp, group=group)
        except (OSError, ValueError):
            pass
    return _custom


def ramp_groups():
    """[(group, [ramp names])] in display order."""
    groups = [(MATPLOTLIB_GROUP, list(_MATPLOTLIB_RAMPS))]
    for name, ramp in _custom_ramps().items():
        if not groups or groups[-1][0] != ramp['group']:
            groups.append((ramp['group'], []))
        groups[-1][1].append(name)
    return groups


def ramp_names():
    return [name for _group, names in ramp_groups() for name in names]


def get_cmap(name, reverse=False):
    """Matplotlib Colormap for a ramp name (Matplotlib or bundled); falls
    back to plasma for unknown names."""
    key = (name, bool(reverse))
    if key in _cache:
        return _cache[key]
    ramp = _custom_ramps().get(name)
    if ramp is not None:
        colours = ramp['colors']
        cmap = ListedColormap(colours, name=name) if ramp['discrete'] \
            else LinearSegmentedColormap.from_list(name, colours, N=max(256, len(colours)))
    else:
        try:
            cmap = matplotlib.colormaps[name]
        except (AttributeError, KeyError):
            import matplotlib.cm as cm
            cmap = cm.get_cmap(name if name in _MATPLOTLIB_RAMPS else 'plasma')
    if reverse:
        cmap = cmap.reversed()
    _cache[key] = cmap
    return cmap


def ramp_icon(name, width=72, height=14):
    """Gradient preview icon of a ramp, for combo boxes."""
    cmap = get_cmap(name)
    pixmap = QPixmap(width, height)
    painter = QPainter(pixmap)
    gradient = QLinearGradient(0, 0, width, 0)
    steps = 32
    for i in range(steps + 1):
        r, g, b, _a = cmap(i / steps)
        gradient.setColorAt(i / steps, QColor.fromRgbF(r, g, b))
    painter.fillRect(0, 0, width, height, gradient)
    painter.setPen(QColor(90, 90, 90))
    painter.drawRect(0, 0, width - 1, height - 1)
    painter.end()
    return QIcon(pixmap)
