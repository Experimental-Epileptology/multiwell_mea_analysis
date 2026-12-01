"""Plate-wide raster/firing-rate plotting."""

import numpy as np
import matplotlib.pyplot as plt

from .MEA_features import gid_to_numbers

PLATE_ROWS = ['A', 'B', 'C', 'D']
PLATE_COLS = [1, 2, 3, 4, 5, 6]


def plot_plate_raster(spikes, wells=None, bin_width=0.05, figsize=None, fig=None, max_fr=None):
    """Raster (top) + per-channel firing rate (bottom) for every well of a
    plate, laid out in the plate's own row/column grid - the per-well panel
    is the same raster+rate pairing as the single-well example plot, just
    tiled across the whole plate in one figure.

    Parameters
    ----------
    spikes : pd.DataFrame
        One recording's spikes table (as returned by read_ephys/read_ephys's
        first element), with 'Well Label', 'Channel ID', 'Timestamp [µs]'.
    wells : list of str, optional
        Wells to include, e.g. df['well'].unique() for the wells that
        actually survived QC/layout filtering. Defaults to the full
        standard 24-well plate (A1..D6). Wells with no spikes get an empty
        panel rather than being skipped, so the grid stays aligned.
    bin_width : float
        Firing-rate histogram bin width, in seconds.
    figsize : (float, float), optional
        Overall figure size. Defaults to a size scaled to the plate grid
        (expect a large figure for a full 24-well plate). Ignored if `fig`
        is given.
    fig : matplotlib.figure.Figure, optional
        Draw into this figure (cleared first) instead of creating a new
        one - lets a GUI (e.g. plate_viewer_app) redraw onto the same
        canvas-backed Figure on every reload rather than swapping figures.
    max_fr : float, optional
        If given, channels whose own firing rate (spike count / that
        well's duration) exceeds this are dropped entirely from both the
        raster and the rate curve for that well, and don't count toward
        the rate curve's per-channel normalisation - useful for excluding
        noise/artifact channels, matching the `max_fr` filtering in
        `MEA_features.spike_features`. Default (None) plots every channel.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if wells is None:
        wells = [f"{r}{c}" for r in PLATE_ROWS for c in PLATE_COLS]

    rows = sorted({w[0] for w in wells})
    cols = sorted({int(w[1:]) for w in wells})
    n_rows, n_cols = len(rows), len(cols)

    if fig is None:
        if figsize is None:
            figsize = (3.2 * n_cols, 2.4 * n_rows)
        fig = plt.figure(figsize=figsize)
    else:
        fig.clear()
    outer = fig.add_gridspec(n_rows, n_cols, hspace=0.6, wspace=0.35)

    for well in wells:
        row = rows.index(well[0])
        col = cols.index(int(well[1:]))
        inner = outer[row, col].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.1)
        ax_raster = fig.add_subplot(inner[0])
        ax_rate = fig.add_subplot(inner[1], sharex=ax_raster)

        spikes_well = spikes[spikes['Well Label'] == well]
        ax_raster.set_title(well, fontsize=9)
        ax_raster.spines[['top', 'right']].set_visible(False)
        ax_rate.spines[['top', 'right']].set_visible(False)
        ax_raster.tick_params(labelbottom=False, labelsize=7)
        ax_raster.set_yticks([])
        ax_rate.tick_params(labelsize=7)

        if len(spikes_well) == 0:
            ax_raster.text(0.5, 0.5, 'No spikes', ha='center', va='center',
                            transform=ax_raster.transAxes, fontsize=8, color='gray')
            ax_rate.set_yticks([])
            continue

        st = spikes_well['Timestamp [µs]'].to_numpy() * 1e-6
        channel_ids = spikes_well['Channel ID'].to_numpy()

        if max_fr is not None:
            duration = st.max()
            uniq_channels, counts = np.unique(channel_ids, return_counts=True)
            valid_channels = uniq_channels[(counts / duration) <= max_fr] if duration > 0 else uniq_channels
            keep = np.isin(channel_ids, valid_channels)
            st, channel_ids = st[keep], channel_ids[keep]

        if len(st) == 0:
            ax_raster.text(0.5, 0.5, f'No channels ≤{max_fr:g} Hz', ha='center', va='center',
                            transform=ax_raster.transAxes, fontsize=8, color='gray')
            ax_rate.set_yticks([])
            continue

        gid = gid_to_numbers(channel_ids)
        n_channels = len(np.unique(channel_ids))

        bins = np.arange(0, st.max() + bin_width, bin_width)
        counts, bin_edges = np.histogram(st, bins)
        rate_hz = counts / bin_width / n_channels

        ax_raster.plot(st, gid, '|', color='#2b2b2b', alpha=0.4,
                        markersize=3, markeredgewidth=0.8)
        ax_rate.plot(bin_edges[1:], rate_hz, color='k', linewidth=0.7)
        ax_rate.fill_between(bin_edges[1:], rate_hz, color='k', alpha=0.2)

    return fig
