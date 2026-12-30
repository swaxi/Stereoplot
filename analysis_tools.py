# -*- coding: utf-8 -*-
"""The "Analysis" section of the stereonet plot panel: data quality checks,
statistics export, sets, fold analysis, intersections and angles, and
fabric shape diagrams (computations in structural_analysis)."""

import csv
import math
import os

import numpy as np
import matplotlib.pyplot as plt

from qgis.core import QgsField, QgsProject
from qgis.PyQt.QtCore import Qt
try:
    from qgis.core import NULL
except ImportError:  # NULL attribute values are None where NULL is gone
    NULL = None
from qgis.PyQt.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
    QFileDialog, QGridLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from . import structural_analysis as sa
from .mplstereonet import stereonet_math as smath

SOURCE_LABELS = {'planes': 'Planes (poles)', 'lines': 'Lineations'}
OVERLAY_ZORDER = 18
SET_COLOURS = ('#d62728', '#1f77b4', '#2ca02c', '#9467bd', '#ff7f0e', '#8c564b', '#e377c2', '#17becf')


def _new_field(name, integer):
    """A QgsField for QGIS 3 (QVariant types) and QGIS 4 (QMetaType types)."""
    try:
        from qgis.PyQt.QtCore import QMetaType
        return QgsField(name, QMetaType.Type.Int if integer else QMetaType.Type.QString)
    except (TypeError, AttributeError, ImportError):  # QGIS < 3.38
        from qgis.PyQt.QtCore import QVariant
        return QgsField(name, QVariant.Int if integer else QVariant.String)


def write_field(layer, name, values_by_fid, integer=False):
    """Write values to a field of `layer` (created if missing). Changes go
    into the edit buffer when the layer is already being edited, otherwise
    they are committed. Returns an error message, or None."""
    was_editing = layer.isEditable()
    if not was_editing and not layer.startEditing():
        return f"Layer '{layer.name()}' can't be edited (read-only?)."
    index = layer.fields().lookupField(name)
    if index == -1:
        layer.addAttribute(_new_field(name, integer))
        layer.updateFields()
        index = layer.fields().lookupField(name)
    if index == -1:
        if not was_editing:
            layer.rollBack()
        return f"Could not add the field '{name}' to layer '{layer.name()}'."
    for fid, value in values_by_fid.items():
        layer.changeAttributeValue(fid, index, NULL if value is None else value)
    if not was_editing and not layer.commitChanges():
        errors = '\n'.join(layer.commitErrors())
        layer.rollBack()
        return f"Could not save the field '{name}' on layer '{layer.name()}':\n{errors}"
    return None


def _write_to_layers(parent, title, default_name, values_by_feature, integer):
    """Ask for a field name, then write {(layer, fid): value} to the layers."""
    name, ok = QInputDialog.getText(parent, title, 'Field name:', text=default_name)
    name = str(name).strip()
    if not ok or not name:
        return
    by_layer = {}
    for (layer, fid), value in values_by_feature.items():
        by_layer.setdefault(layer.id(), (layer, {}))[1][fid] = value
    errors = [error for layer, values in by_layer.values()
              if (error := write_field(layer, name, values, integer))]
    if errors:
        QMessageBox.warning(parent, title, '\n\n'.join(errors))
    else:
        QMessageBox.information(
            parent, title, f"Field '{name}' written for {len(values_by_feature)} features.")


def _table(headers, parent):
    table = QTableWidget(0, len(headers), parent)
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    table.verticalHeader().setVisible(False)
    return table


def _fill_table(table, rows):
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            table.setItem(r, c, QTableWidgetItem(str(value)))


def _fmt(value, digits=2):
    if value is None:
        return ''
    if isinstance(value, float) and math.isinf(value):
        return 'inf'
    return f"{value:.{digits}f}"


class AnalysisTools(QWidget):
    """Buttons of the Analysis section and the overlays they draw.

    `sources` maps 'planes' / 'lines' to {'v1', 'v2', 'categories', 'ids'}
    (strikes/dips or plunges/trends, category and (layer, fid) of each
    plotted measurement); `qa_records` are the per-feature records of
    structural_analysis.quality_issues(); `styles` is the live category
    style dict; `visible()` returns the categories currently shown;
    `kamb_max(kind, v1, v2)` the contour-maximum orientation;
    `saved_selections()` the saved selections as [(name, {(layer id, fid)})]."""

    def __init__(self, parent, iface, fig, ax, sources, qa_records, styles, visible, kamb_max,
                 saved_selections=None):
        super().__init__(parent)
        self.iface, self.fig, self.ax = iface, fig, ax
        self.sources, self.qa_records, self.styles = sources, qa_records, styles
        self.visible, self.kamb_max = visible, kamb_max
        self.saved_selections = saved_selections
        self.overlays = {'fold': [], 'sets': [], 'compare': []}
        self.fold = None
        # Sets of the last "Find sets": [{'name', 'kind', 'vector', 'alpha95',
        # 'source', 'v1', 'v2'}]
        self.sets = []
        self._dialogs = []

        layout = QVBoxLayout(self)
        caption = QLabel('Analyses of the categories currently shown.', self)
        caption.setWordWrap(True)
        layout.addWidget(caption)
        grid = QGridLayout()
        buttons = [
            ('Check data quality…', 'Flag impossible or inconsistent measurements', self._open_quality),
            ('Export statistics…', 'Save the statistics of every category to a CSV table',
             self._export_statistics),
            ('Find sets…', 'Split the measurements into sets automatically (spherical k-means)',
             self._open_sets),
            ('Intersections and angles…', 'Intersection lineations, angles between orientations',
             self._open_compare),
            ('Fabric shape diagrams…', 'Woodcock and Vollmer diagrams of the categories',
             self._fabric_diagrams),
        ]
        for i, (text, tip, slot) in enumerate(buttons):
            button = QPushButton(text, self)
            button.setToolTip(tip)
            button.clicked.connect(lambda _checked=False, s=slot: s())
            grid.addWidget(button, i // 2, i % 2)
        self.fold_button = QPushButton('Fold analysis', self)
        self.fold_button.setCheckable(True)
        self.fold_button.setToolTip(
            'Fold axis (π-axis) with its confidence cone, limbs, interlimb angle and axial plane, '
            'from the poles to the planes shown')
        self.fold_button.setEnabled('planes' in sources)
        self.fold_button.toggled.connect(lambda _checked: self.refresh_fold())
        grid.addWidget(self.fold_button, len(buttons) // 2, len(buttons) % 2)
        layout.addLayout(grid)
        self.result_label = QLabel('', self)
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.result_label)

    # ------------------------------------------------------------------
    # Data and drawing helpers
    # ------------------------------------------------------------------

    def data(self, source):
        """(v1, v2, ids, categories) of the shown categories of `source`."""
        src = self.sources[source]
        shown = self.visible()
        idx = [i for i, cat in enumerate(src['categories']) if cat in shown]
        return tuple([src[key][i] for i in idx] for key in ('v1', 'v2', 'ids', 'categories'))

    def _clear(self, key):
        for artist in self.overlays[key]:
            try:
                artist.remove()
            except (ValueError, AttributeError, NotImplementedError):
                artist.set_visible(False)
        self.overlays[key] = []

    def _label(self, key, lon, lat, text, colour):
        self.overlays[key].append(self.ax.annotate(
            text, xy=(float(np.ravel(lon)[0]), float(np.ravel(lat)[0])), xytext=(7, 7),
            textcoords='offset points', fontsize=7.5, color=colour, zorder=OVERLAY_ZORDER + 1,
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.85)))

    def draw_line(self, key, vector, colour, text=None, marker='*', size=13):
        plunge, trend = sa.as_line(vector)
        self.overlays[key].extend(self.ax.line(
            [plunge], [trend], linestyle='none', marker=marker, markersize=size,
            markerfacecolor=colour, markeredgecolor='black', markeredgewidth=0.8,
            zorder=OVERLAY_ZORDER))
        if text:
            self._label(key, *smath.line(plunge, trend), text, colour)

    def draw_plane(self, key, pole, colour, text=None, linestyle='--', linewidth=1.4):
        strike, dip = sa.as_plane(pole)
        self.overlays[key].extend(self.ax.plane(
            strike, dip, color=colour, linestyle=linestyle, linewidth=linewidth,
            zorder=OVERLAY_ZORDER - 1))
        if text:  # at the plane's steepest point
            self._label(key, *smath.line(dip, (strike + 90.0) % 360.0), text, colour)

    def draw_cone(self, key, vector, angle, colour):
        if angle and angle > 0:
            plunge, trend = sa.as_line(vector)
            self.overlays[key].append(self.ax.cone(
                plunge, trend, angle, facecolor='none', edgecolor=colour, linewidth=1.0,
                bidirectional=False, zorder=OVERLAY_ZORDER - 1))

    def on_visibility_changed(self):
        """Categories shown/hidden in the panel: redo the fold analysis."""
        if self.fold_button.isChecked():
            self.refresh_fold()

    # ------------------------------------------------------------------
    # Fold analysis
    # ------------------------------------------------------------------

    def refresh_fold(self):
        self._clear('fold')
        self.fold = None
        if self.fold_button.isChecked():
            strikes, dips, _ids, _cats = self.data('planes')
            self.fold = sa.fold_analysis(strikes, dips)
            if self.fold is None:
                self.result_label.setText('Fold analysis needs at least 4 planes shown.')
            else:
                fold = self.fold
                self.draw_plane('fold', fold['girdle_pole'], '0.25', 'π-girdle', linestyle='-',
                                linewidth=1.2)
                for limb in fold['limbs']:
                    self.draw_plane('fold', limb, '#1f77b4', linestyle=':', linewidth=1.2)
                    self.draw_line('fold', limb, '#1f77b4', marker='s', size=8)
                if fold['axial_pole'] is not None:
                    self.draw_plane('fold', fold['axial_pole'], '#d62728', 'Axial plane',
                                    linestyle='-.', linewidth=1.5)
                self.draw_cone('fold', fold['axis'], fold['axis_cone'], 'black')
                self.draw_line('fold', fold['axis'], '#ffdd00',
                               f"Fold axis {sa.format_line(fold['axis'])}")
                text = sa.describe_fold(fold)
                self.result_label.setText(text)
                self.overlays['fold'].append(self.fig.text(
                    0.01, 0.01, text, fontsize=6.5, ha='left', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='0.6', alpha=0.9)))
        elif not self.result_label.text().startswith('Sets'):
            self.result_label.setText('')
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Statistics export
    # ------------------------------------------------------------------

    def statistics_rows(self):
        header = ['Source', 'Category', 'n', 'Mean', 'Mean plane strike', 'Mean plane dip',
                  'Mean axis plunge', 'Mean axis trend', 'R (mean resultant length)', 'kappa',
                  'alpha95 (deg)', 'Kamb maximum', 'S1', 'S2', 'S3', 'E1 plunge', 'E1 trend',
                  'E3 plunge', 'E3 trend', 'K (Woodcock)', 'C (Woodcock)', 'Fabric', 'P (Vollmer)',
                  'G (Vollmer)', 'R (Vollmer)']
        rows = []
        for source in self.sources:
            v1, v2, _ids, cats = self.data(source)
            groups = [(str(cat), [i for i, c in enumerate(cats) if c == cat])
                      for cat in sorted(set(cats), key=str)]
            if len(groups) > 1:
                groups.append(('All shown', list(range(len(v1)))))
            for name, idx in groups:
                a, b = [v1[i] for i in idx], [v2[i] for i in idx]
                stats = sa.category_statistics(source, a, b)
                if stats is None:
                    continue
                mean_plunge, mean_trend = sa.as_line(stats['mean'])
                if source == 'planes':
                    strike, dip = sa.as_plane(stats['mean'])
                    mean_text, plane_cols = f"{strike:03.0f}/{dip:02.0f}", [_fmt(strike, 1), _fmt(dip, 1)]
                else:
                    mean_text, plane_cols = f"{mean_plunge:02.0f}→{mean_trend:03.0f}", ['', '']
                try:
                    k1, k2 = self.kamb_max(source, a, b)
                    kamb = f"{k1:03.0f}/{k2:02.0f}" if source == 'planes' else f"{k1:02.0f}→{k2:03.0f}"
                except Exception:  # nosec B110 - too few points for a density grid
                    kamb = ''
                e1, e3 = sa.as_line(stats['axes'][:, 0]), sa.as_line(stats['axes'][:, 2])
                shape = 'K' in stats
                rows.append([
                    SOURCE_LABELS[source], name, stats['n'], mean_text, *plane_cols,
                    _fmt(mean_plunge, 1), _fmt(mean_trend, 1), _fmt(stats['R_bar'], 4),
                    _fmt(stats['kappa'], 1), _fmt(stats['alpha95'], 1), kamb,
                    *(_fmt(v, 4) for v in stats['eigenvalues']),
                    _fmt(e1[0], 1), _fmt(e1[1], 1), _fmt(e3[0], 1), _fmt(e3[1], 1),
                    _fmt(stats.get('K')), _fmt(stats.get('C')),
                    sa.fabric_type(stats['K']) if shape else '',
                    _fmt(stats.get('P'), 3), _fmt(stats.get('G'), 3), _fmt(stats.get('R'), 3)])
        return header, rows

    def _export_statistics(self):
        header, rows = self.statistics_rows()
        if not rows:
            QMessageBox.warning(self, 'Export statistics', 'No data shown.')
            return
        folder = os.path.dirname(QgsProject.instance().fileName()) or os.path.expanduser('~')
        path, _filter = QFileDialog.getSaveFileName(
            self, 'Export statistics', os.path.join(folder, 'stereonet_statistics.csv'),
            'CSV files (*.csv)')
        if not path:
            return
        try:
            with open(path, 'w', newline='', encoding='utf-8-sig') as handle:
                writer = csv.writer(handle)
                writer.writerow(header)
                writer.writerows(rows)
        except OSError as error:
            QMessageBox.warning(self, 'Export statistics', f"Could not write the file:\n{error}")
            return
        self.iface.messageBar().pushMessage(
            'Stereoplot', f"Statistics of {len(rows)} groups saved to {path}", duration=6)

    # ------------------------------------------------------------------
    # Dialogs
    # ------------------------------------------------------------------

    def _show(self, dialog):
        self._dialogs = [d for d in self._dialogs if d.isVisible()] + [dialog]
        dialog.show()

    def _open_quality(self):
        self._show(QualityDialog(self))

    def _open_sets(self):
        if not self.sources:
            return
        self._show(SetsDialog(self))

    def _open_compare(self):
        self._show(CompareDialog(self))

    def _fabric_diagrams(self):
        self._show(FabricDialog(self))

    def fabric_groups(self):
        """Groups of measurements on offer for the fabric shape diagrams:
        [{'label', 'kind' ('all'/'category'/'set'/'selection'), 'source',
        'v1', 'v2', 'checked', 'category'?}]. All plotted data, every
        category (ticked when shown), the sets of the last "Find sets" and
        the saved selections."""
        groups = []
        shown = self.visible()
        sources = len(self.sources) > 1

        def suffix(source):
            return f" - {SOURCE_LABELS[source].lower()}" if sources else ''

        for source, src in self.sources.items():
            groups.append({'label': f"All data{suffix(source)}", 'kind': 'all', 'source': source,
                           'v1': src['v1'], 'v2': src['v2'], 'checked': False})
            for cat in sorted(set(src['categories']), key=str):
                idx = [i for i, c in enumerate(src['categories']) if c == cat]
                groups.append({'label': f"{cat}{suffix(source)}", 'kind': 'category', 'source': source,
                               'category': cat, 'v1': [src['v1'][i] for i in idx],
                               'v2': [src['v2'][i] for i in idx], 'checked': cat in shown})
        for item in self.sets:
            groups.append({'label': f"{item['name']} (Find sets){suffix(item['source'])}", 'kind': 'set',
                           'source': item['source'], 'v1': item['v1'], 'v2': item['v2'], 'checked': False})
        for name, keys in (self.saved_selections() if self.saved_selections else []):
            for source, src in self.sources.items():
                idx = [i for i, (layer, fid) in enumerate(src['ids']) if (layer.id(), fid) in keys]
                if idx:
                    groups.append({'label': f"Selection '{name}'{suffix(source)}", 'kind': 'selection',
                                   'source': source, 'v1': [src['v1'][i] for i in idx],
                                   'v2': [src['v2'][i] for i in idx], 'checked': False})
        return groups


GROUP_MARKERS = {'all': 'h', 'set': 'D', 'selection': 'P'}

KAPPA_TIP = (
    '<b>κ (kappa): Fisher concentration parameter</b><br>'
    'How tightly the measurements of the set cluster around its mean '
    '(κ = (n − 1) / (n − R), R being the length of the sum of the unit vectors).<br>'
    '• κ &lt; 5: very scattered, hardly a set;<br>'
    '• κ 5-20: dispersed set;<br>'
    '• κ 20-50: well-defined set;<br>'
    '• κ &gt; 50: tight cluster (typical of a consistent joint set or a planar fabric).<br>'
    'Roughly, 63% of the measurements lie within 81/√κ degrees of the mean.')
ALPHA95_TIP = (
    '<b>α95: 95% confidence cone of the mean (degrees)</b><br>'
    'Radius of the cone that contains the true mean orientation of the set with 95% '
    'confidence. It shrinks as κ and the number of measurements grow.<br>'
    '• &lt; 5°: mean very well constrained;<br>'
    '• 5-15°: mean reasonably constrained;<br>'
    '• &gt; 15°: mean poorly constrained (few or scattered measurements).<br>'
    'Two sets whose cones overlap are not statistically distinct.')


WOODCOCK_TIP = (
    '<b>Woodcock (1977) diagram</b><br>'
    'Plots ln(S1/S2) against ln(S2/S3), S1 ≥ S2 ≥ S3 being the normalised eigenvalues of the '
    'orientation tensor (how much of the data lies along each principal axis).<br>'
    '• <b>Shape, K</b> = ln(S1/S2) / ln(S2/S3), the slope of the line from the origin: '
    'K &gt; 1 (above the K = 1 line) is a <b>cluster</b> (point maximum, e.g. a lineation '
    'or one set of planes); K &lt; 1 (below it) is a <b>girdle</b> (spread along a great '
    'circle, e.g. poles to folded planes, the fold axis being the girdle\'s pole).<br>'
    '• <b>Strength, C</b> = ln(S1/S3), the distance from the origin (grey diagonal lines): '
    '0 is a uniform, random distribution; the larger C, the stronger the fabric (C &gt; 4: '
    'strong, consistent orientations).')
VOLLMER_TIP = (
    '<b>Vollmer (1990) PGR triangle</b><br>'
    'Splits the fabric into three components that add up to 1, computed from the eigenvalues '
    'S1 ≥ S2 ≥ S3 of the orientation tensor:<br>'
    '• <b>P</b> = S1 − S2, point (cluster) component - top corner;<br>'
    '• <b>G</b> = 2 (S2 − S3), girdle component - bottom-left corner;<br>'
    '• <b>R</b> = 3 S3, random (uniform) component - bottom-right corner.<br>'
    'A group plots closer to the corner of its dominant fabric type: near P for a tight '
    'cluster, near G for a well-defined girdle, near R for scattered data. Unlike the '
    'Woodcock diagram, every fabric fits in the triangle, and point and girdle strengths '
    'compare on the same linear scale.')


def _woodcock_axes(ax, points):
    finite = [s['ln(S2/S3)'] for _l, s, *_rest in points] + [s['ln(S1/S2)'] for _l, s, *_rest in points]
    top = min(8.0, max(3.0, max(finite) * 1.15))  # near-perfect clusters plot at the edge
    ax_w = ax
    for k, style in ((1.0, '-'), (0.5, ':'), (2.0, ':')):
        x = np.linspace(0, top, 2)
        ax_w.plot(x, k * x, color='0.5', linestyle=style, linewidth=0.8)
        ax_w.annotate(f"K = {k:g}", xy=(min(top, top / k) * 0.92, min(top, top * k) * 0.92),
                      fontsize=7, color='0.4', ha='right')
    for c in range(2, int(2 * top) + 1, 2):
        ax_w.plot([0, c], [c, 0], color='0.8', linewidth=0.6)
        if c < top:
            ax_w.annotate(f"C = {c}", xy=(c * 0.02 + 0.05, c * 0.98 - 0.15), fontsize=6.5, color='0.55')
    ax_w.text(0.04, 0.96, 'Clusters', transform=ax_w.transAxes, va='top', fontsize=8, color='0.3')
    ax_w.text(0.96, 0.04, 'Girdles', transform=ax_w.transAxes, ha='right', fontsize=8, color='0.3')
    ax_w.set_xlim(0, top)
    ax_w.set_ylim(0, top)
    ax_w.set_aspect('equal')
    ax_w.set_xlabel('ln(S2/S3)')
    ax_w.set_ylabel('ln(S1/S2)')
    ax_w.set_title('Woodcock (1977)', fontsize=10)
    for label, stats, colour, marker, filled in points:
        ax_w.scatter(min(stats['ln(S2/S3)'], top), min(stats['ln(S1/S2)'], top), label=label,
                     clip_on=False, **_point_style(colour, marker, filled))


def _point_style(colour, marker, filled):
    return dict(marker=marker, s=60, edgecolors=colour, linewidths=1.4,
                facecolors=colour if filled else 'white', zorder=5)


def _vollmer_axes(ax_v, points):
    corners = np.array([[0.5, math.sqrt(3) / 2], [0.0, 0.0], [1.0, 0.0]])  # P (top), G, R
    ax_v.plot(*np.vstack([corners, corners[:1]]).T, color='black', linewidth=1.0)
    for (x, y), text, ha, va in zip(corners, ('P (point)', 'G (girdle)', 'R (random)'),
                                    ('center', 'right', 'left'), ('bottom', 'top', 'top')):
        ax_v.text(x, y, text, ha=ha, va=va, fontsize=9)
    ax_v.set_xlim(-0.12, 1.12)
    ax_v.set_ylim(-0.1, 0.95)
    ax_v.set_aspect('equal')
    ax_v.axis('off')
    ax_v.set_title('Vollmer (1990)', fontsize=10)
    for label, stats, colour, marker, filled in points:
        x, y = stats['P'] * corners[0] + stats['G'] * corners[1] + stats['R'] * corners[2]
        ax_v.scatter(x, y, label=label, **_point_style(colour, marker, filled))


def fabric_shape_figure(points, woodcock=True, vollmer=True):
    """Woodcock (1977) and/or Vollmer (1990) diagrams of `points`:
    [(label, stats, colour, marker, filled)]."""
    drawers = [draw for draw, wanted in ((_woodcock_axes, woodcock), (_vollmer_axes, vollmer)) if wanted]
    fig, axes = plt.subplots(1, len(drawers), figsize=(5.8 * len(drawers), 5), squeeze=False)
    for draw, ax in zip(drawers, axes[0]):
        draw(ax, points)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc='lower center', fontsize=8,
               frameon=False, ncol=min(2 * len(drawers), len(points)))
    fig.suptitle('Fabric shape (eigenvalues S1 ≥ S2 ≥ S3 of the orientation tensor)\n'
                 'hollow: poles to planes, filled: lineations', fontsize=10)
    rows = (len(points) - 1) // min(2 * len(drawers), len(points)) + 1
    fig.tight_layout(rect=(0, 0.04 * rows, 1, 1))
    plt.show()
    return fig


class FabricDialog(QDialog):
    """Pick the groups of measurements plotted on the fabric shape diagrams."""

    def __init__(self, tools):
        super().__init__(tools)
        self.tools = tools
        self.setWindowTitle('Fabric shape diagrams')
        self.resize(420, 460)
        layout = QVBoxLayout(self)
        intro = QLabel(
            'Tick the groups of measurements to plot together: all the data, categories, sets '
            'found with "Find sets", or saved selections (groups need at least 3 measurements), '
            'and the diagrams to draw (hover over their names for what they show).', self)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.groups = tools.fabric_groups()
        self.list = QListWidget(self)
        for group in self.groups:
            enough = len(group['v1']) >= 3
            item = QListWidgetItem(f"{group['label']} (n = {len(group['v1'])})", self.list)
            flags = item.flags() | Qt.ItemFlag.ItemIsUserCheckable
            item.setFlags(flags if enough else flags & ~Qt.ItemFlag.ItemIsEnabled)
            item.setCheckState(Qt.CheckState.Checked if group['checked'] and enough
                               else Qt.CheckState.Unchecked)
        layout.addWidget(self.list, 1)
        diagrams = QHBoxLayout()
        diagrams.addWidget(QLabel('Diagrams:', self))
        self.woodcock, self.vollmer = (QCheckBox(text, self) for text in ('Woodcock (1977)',
                                                                          'Vollmer (1990)'))
        for box, tip in ((self.woodcock, WOODCOCK_TIP), (self.vollmer, VOLLMER_TIP)):
            box.setChecked(True)
            box.setToolTip(tip)
            diagrams.addWidget(box)
        diagrams.addStretch()
        layout.addLayout(diagrams)
        buttons = QHBoxLayout()
        for text, state in (('All', Qt.CheckState.Checked), ('None', Qt.CheckState.Unchecked)):
            button = QPushButton(text, self)
            button.clicked.connect(lambda _checked=False, s=state: self._check_all(s))
            buttons.addWidget(button)
        buttons.addStretch()
        plot_btn = QPushButton('Plot', self)
        plot_btn.setDefault(True)
        plot_btn.clicked.connect(self.plot)
        close_btn = QPushButton('Close', self)
        close_btn.clicked.connect(self.close)
        buttons.addWidget(plot_btn)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)

    def _check_all(self, state):
        for row in range(self.list.count()):
            item = self.list.item(row)
            if item.flags() & Qt.ItemFlag.ItemIsEnabled:
                item.setCheckState(state)

    def plot(self):
        points, other = [], 0
        for row, group in enumerate(self.groups):
            if self.list.item(row).checkState() != Qt.CheckState.Checked:
                continue
            stats = sa.category_statistics(group['source'], group['v1'], group['v2'])
            if group['kind'] == 'category':
                style = self.tools.styles.get(group['category'], {})
                colour, marker = style.get('color', '#000000'), style.get('marker', 'o')
            else:
                colour = 'black' if group['kind'] == 'all' else SET_COLOURS[other % len(SET_COLOURS)]
                marker = GROUP_MARKERS[group['kind']]
                other += group['kind'] != 'all'
            points.append((group['label'], stats, colour, marker, group['source'] == 'lines'))
        if not points:
            QMessageBox.warning(self, 'Fabric shape diagrams', 'Tick at least one group.')
            return
        if not (self.woodcock.isChecked() or self.vollmer.isChecked()):
            QMessageBox.warning(self, 'Fabric shape diagrams', 'Tick at least one diagram.')
            return
        fabric_shape_figure(points, self.woodcock.isChecked(), self.vollmer.isChecked())


class QualityDialog(QDialog):
    """Flag impossible or inconsistent measurements of the plotted features."""

    def __init__(self, tools):
        super().__init__(tools)
        self.tools = tools
        self.setWindowTitle('Data quality')
        self.resize(620, 420)
        layout = QVBoxLayout(self)
        intro = QLabel(
            'Checks every plotted feature: dips and plunges outside 0-90°, azimuths outside '
            '0-360°, lineations plunging more steeply than the plane they lie on, and lineations '
            'more than the tolerance away from that plane.', self)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        row = QHBoxLayout()
        row.addWidget(QLabel('Lineation-on-plane tolerance:', self))
        self.tolerance = QDoubleSpinBox(self)
        self.tolerance.setRange(0.5, 45.0)
        self.tolerance.setValue(10.0)
        self.tolerance.setSuffix('°')
        self.tolerance.valueChanged.connect(lambda _v: self.check())
        row.addWidget(self.tolerance)
        row.addStretch()
        layout.addLayout(row)
        self.summary = QLabel(self)
        layout.addWidget(self.summary)
        self.table = _table(['Layer', 'Feature', 'Measurement', 'Issues'], self)
        layout.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        select_btn = QPushButton('Select flagged', self)
        select_btn.clicked.connect(self.select_flagged)
        write_btn = QPushButton('Write flags to field…', self)
        write_btn.setToolTip('Write the issues found (empty when none) to a text field of each '
                             'plotted feature')
        write_btn.clicked.connect(self.write_flags)
        close_btn = QPushButton('Close', self)
        close_btn.clicked.connect(self.close)
        for button in (select_btn, write_btn):
            buttons.addWidget(button)
        buttons.addStretch()
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)
        self.flags = {}
        self.check()

    def check(self):
        tolerance = self.tolerance.value()
        self.flags = {record['id']: sa.quality_issues(record, tolerance) for record in self.tools.qa_records}
        rows = [(layer.name(), fid, record['label'], '; '.join(self.flags[record['id']]))
                for record in self.tools.qa_records
                for layer, fid in [record['id']] if self.flags[record['id']]]
        _fill_table(self.table, rows)
        self.summary.setText(f"{len(rows)} of {len(self.flags)} plotted features flagged.")

    def select_flagged(self):
        by_layer = {}
        for (layer, fid), issues in self.flags.items():
            entry = by_layer.setdefault(layer.id(), (layer, []))
            if issues:
                entry[1].append(fid)
        for layer, fids in by_layer.values():
            layer.selectByIds(fids)

    def write_flags(self):
        _write_to_layers(self, 'Write flags to field', 'QA_flag',
                         {key: ('; '.join(issues) or None) for key, issues in self.flags.items()},
                         integer=False)


class SetsDialog(QDialog):
    """Split the shown measurements into sets (spherical k-means)."""

    def __init__(self, tools):
        super().__init__(tools)
        self.tools = tools
        self.labels_by_feature = {}
        self.setWindowTitle('Find sets')
        self.resize(520, 360)
        layout = QVBoxLayout(self)
        intro = QLabel(
            'Groups the measurements shown into the chosen number of sets (axial spherical '
            'k-means): e.g. joint sets, or the two limbs of a fold.', self)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        row = QHBoxLayout()
        self.source = QComboBox(self)
        for source in tools.sources:
            self.source.addItem(SOURCE_LABELS[source], source)
        if self.source.count() > 1:
            row.addWidget(QLabel('Data:', self))
            row.addWidget(self.source)
        else:   # single source: keep the combo for currentData(), but out of sight
            self.source.hide()
        row.addWidget(QLabel('Number of sets:', self))
        self.count = QSpinBox(self)
        self.count.setRange(2, 8)
        self.count.setValue(3)
        row.addWidget(self.count)
        find_btn = QPushButton('Find', self)
        find_btn.clicked.connect(self.find)
        row.addWidget(find_btn)
        row.addStretch()
        layout.addLayout(row)
        self.table = _table(['Set', 'n', 'Mean orientation', 'κ (kappa)', 'α95 (°)'], self)
        for column, tip in ((3, KAPPA_TIP), (4, ALPHA95_TIP)):
            self.table.horizontalHeaderItem(column).setToolTip(tip)
        layout.addWidget(self.table, 1)
        self.show_on_plot = QCheckBox('Show the sets on the stereonet', self)
        self.show_on_plot.setChecked(True)
        self.show_on_plot.toggled.connect(lambda _c: self.draw())
        layout.addWidget(self.show_on_plot)
        buttons = QHBoxLayout()
        write_btn = QPushButton('Write set number to field…', self)
        write_btn.setToolTip('Write each measurement\'s set number to a field, e.g. to classify by it')
        write_btn.clicked.connect(self.write_sets)
        close_btn = QPushButton('Close', self)
        close_btn.clicked.connect(self.close)
        buttons.addWidget(write_btn)
        buttons.addStretch()
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)

    def find(self):
        source = self.source.currentData()
        v1, v2, ids, _cats = self.tools.data(source)
        count = self.count.value()
        if len(v1) < count:
            QMessageBox.warning(self, 'Find sets', f"Only {len(v1)} measurements are shown.")
            return
        centres, labels = sa.find_sets(source, v1, v2, count)
        vectors = sa.to_vectors(source, v1, v2)
        self.labels_by_feature = {key: int(label) + 1 for key, label in zip(ids, labels)}
        rows, self.tools.sets = [], []
        for i, centre in enumerate(centres):
            members = vectors[labels == i]
            _mean, _r, kappa, alpha95 = sa.fisher(members)
            text = sa.format_plane(centre) if source == 'planes' else sa.format_line(centre)
            rows.append((f"Set {i + 1}", len(members), text, _fmt(kappa, 1), _fmt(alpha95, 1)))
            member = np.flatnonzero(labels == i)
            self.tools.sets.append({'name': f"Set {i + 1}", 'kind': 'plane' if source == 'planes' else 'line',
                                    'vector': centre, 'alpha95': alpha95, 'source': source,
                                    'v1': [v1[j] for j in member], 'v2': [v2[j] for j in member]})
        _fill_table(self.table, rows)
        self.tools.result_label.setText(
            'Sets: ' + ', '.join(f"{name} {text} (n = {n})" for name, n, text, _k, _a in rows))
        self.draw()

    def draw(self):
        tools = self.tools
        tools._clear('sets')
        if self.show_on_plot.isChecked():
            for i, item in enumerate(tools.sets):
                colour = SET_COLOURS[i % len(SET_COLOURS)]
                text = (f"{item['name']} {sa.format_plane(item['vector'])}" if item['kind'] == 'plane'
                        else f"{item['name']} {sa.format_line(item['vector'])}")
                if item['kind'] == 'plane':
                    tools.draw_plane('sets', item['vector'], colour)
                tools.draw_cone('sets', item['vector'], item['alpha95'], colour)
                tools.draw_line('sets', item['vector'], colour, text)
        tools.fig.canvas.draw_idle()

    def write_sets(self):
        if not self.labels_by_feature:
            QMessageBox.warning(self, 'Find sets', 'Find the sets first.')
            return
        _write_to_layers(self, 'Write set number to field', 'Set', self.labels_by_feature, integer=True)


class CompareDialog(QDialog):
    """Intersections and angles between two orientations."""

    def __init__(self, tools):
        super().__init__(tools)
        self.tools = tools
        self.drawable = None
        self.setWindowTitle('Intersections and angles')
        self.resize(520, 260)
        layout = QVBoxLayout(self)
        intro = QLabel(
            'Pick two orientations: the mean of a category, a set found with "Find sets", or '
            'the results of the fold analysis. Two planes give their intersection lineation, two '
            'lines the plane containing them, a line and a plane the projection (rake) of the '
            'line onto the plane, with the angle between them.', self)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        grid = QGridLayout()
        self.first, self.second = QComboBox(self), QComboBox(self)
        grid.addWidget(QLabel('First:', self), 0, 0)
        grid.addWidget(self.first, 0, 1)
        grid.addWidget(QLabel('Second:', self), 1, 0)
        grid.addWidget(self.second, 1, 1)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        self.result = QLabel(self)
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.result)
        buttons = QHBoxLayout()
        refresh_btn = QPushButton('Refresh list', self)
        refresh_btn.setToolTip('List again the categories shown, sets and fold analysis results')
        refresh_btn.clicked.connect(self.populate)
        draw_btn = QPushButton('Draw on stereonet', self)
        draw_btn.clicked.connect(self.draw)
        clear_btn = QPushButton('Clear drawn', self)
        clear_btn.clicked.connect(self.clear)
        close_btn = QPushButton('Close', self)
        close_btn.clicked.connect(self.close)
        for button in (refresh_btn, draw_btn, clear_btn):
            buttons.addWidget(button)
        buttons.addStretch()
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)
        self.first.currentIndexChanged.connect(lambda _i: self.compute())
        self.second.currentIndexChanged.connect(lambda _i: self.compute())
        self.populate()

    def items(self):
        """[(text, kind, vector)] of the orientations on offer."""
        items = []
        tools = self.tools
        for source in tools.sources:
            v1, v2, _ids, cats = tools.data(source)
            groups = [(str(cat), [i for i, c in enumerate(cats) if c == cat]) for cat in sorted(set(cats), key=str)]
            if len(groups) > 1:
                groups.append(('all shown', list(range(len(v1)))))
            for name, idx in groups:
                stats = sa.category_statistics(source, [v1[i] for i in idx], [v2[i] for i in idx])
                if stats is None:
                    continue
                if source == 'planes':
                    items.append((f"Mean plane - {name} ({sa.format_plane(stats['mean'])})", 'plane', stats['mean']))
                else:
                    items.append((f"Mean lineation - {name} ({sa.format_line(stats['mean'])})", 'line', stats['mean']))
        for item in tools.sets:
            text = sa.format_plane(item['vector']) if item['kind'] == 'plane' else sa.format_line(item['vector'])
            items.append((f"{item['name']} ({text})", item['kind'], item['vector']))
        fold = tools.fold
        if fold:
            items.append((f"Fold axis ({sa.format_line(fold['axis'])})", 'line', fold['axis']))
            items.append((f"π-girdle ({sa.format_plane(fold['girdle_pole'])})", 'plane', fold['girdle_pole']))
            if fold['axial_pole'] is not None:
                items.append((f"Axial plane ({sa.format_plane(fold['axial_pole'])})", 'plane', fold['axial_pole']))
            for i, limb in enumerate(fold['limbs'], 1):
                items.append((f"Limb {i} ({sa.format_plane(limb)})", 'plane', limb))
        return items

    def populate(self):
        self._items = self.items()
        for combo, default in ((self.first, 0), (self.second, 1)):
            combo.blockSignals(True)
            combo.clear()
            for text, _kind, _vector in self._items:
                combo.addItem(text)
            combo.setCurrentIndex(min(default, combo.count() - 1))
            combo.blockSignals(False)
        self.compute()

    def compute(self):
        i, j = self.first.currentIndex(), self.second.currentIndex()
        if i < 0 or j < 0 or i == j:
            self.drawable = None
            self.result.setText('Pick two different orientations.')
            return
        (_ta, kind_a, vec_a), (_tb, kind_b, vec_b) = self._items[i], self._items[j]
        text, self.drawable = sa.compare(kind_a, vec_a, kind_b, vec_b)
        self.result.setText(text)

    def draw(self):
        if self.drawable is None:
            return
        kind, vector = self.drawable
        colour = '#e6007e'
        if kind == 'line':
            self.tools.draw_line('compare', vector, colour, sa.format_line(vector), marker='^', size=10)
        else:
            self.tools.draw_plane('compare', vector, colour, sa.format_plane(vector), linestyle='-')
        self.tools.fig.canvas.draw_idle()

    def clear(self):
        self.tools._clear('compare')
        self.tools.fig.canvas.draw_idle()
