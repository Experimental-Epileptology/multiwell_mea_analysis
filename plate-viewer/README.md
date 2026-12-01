# Plate Viewer

Browser-based equivalent of `multiwell_mea_analysis.plate_viewer_app` (the
PyQt desktop app) - pick a recording's `*_spikes.csv` export and see a
raster + per-channel firing rate for all 24 wells at once, laid out in
plate position. No installation, server, account, or internet connection
is needed; open `index.html` in a modern Chrome, Edge, Firefox, or Safari
browser. Keep the HTML file to run it on another computer.

The page has two independent plate rows ("Plate 1" / "Plate 2"), each with
its own file picker and bin-width control, so you can load two recordings
at once - e.g. a baseline and a treated plate - and compare them directly
on screen. Loading a file into one row never affects the other.

Parsing and rendering happen entirely in your browser - the CSV is read
with the File API and never leaves your machine. Well/channel/timestamp
columns are located by header name, so column order doesn't matter, but
the file must have the same shape as a Multi Channel Systems spikes
export: `Well Label`, `Channel ID`, and `Timestamp [µs]` columns, with
`A1`..`D6` well labels.

"Bin width (s)" controls the firing-rate histogram bin width (seconds per
bin; same meaning as `bin_width` in `plotting.plot_plate_raster`) and
re-renders the already-loaded recording without re-reading the file.

"Max FR (Hz)" is optional (leave blank to plot every channel). When set,
any channel whose own firing rate - over that well's full recorded
duration - exceeds this value is dropped entirely from that well's raster
and rate curve, and doesn't count toward the rate curve's per-channel
normalisation; this mirrors the `max_fr` option on
`plotting.plot_plate_raster` and the filtering `MEA_features.spike_features`
applies to the mean firing-rate feature. It re-renders immediately,
without re-reading the file. A well where every channel is filtered out
shows a "No channels ≤X Hz" panel.

Each well panel scales its own time axis to that well's own last spike
(not a shared plate-wide duration) and its own channel count, matching
`plotting.plot_plate_raster`'s per-well subplot behaviour. A well with no
spike rows in the file is shown as an empty "No spikes" panel rather than
omitted, so the grid stays aligned to plate position.

This only needs the spikes CSV (bursts/networkbursts aren't used, like
`plot_plate_raster`) - large files (tens of MB) are parsed synchronously,
so the tab may be briefly unresponsive while a very large recording loads.

`node check.cjs` runs the test suite for the CSV parsing and per-well
rate/duration/max-FR-filtering logic.
