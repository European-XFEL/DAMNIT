# Changelog

## [Unreleased]

[Full Changelog](https://github.com/European-XFEL/DAMNIT/compare/0.4.0...HEAD)

Changed:

- Core: Databases gain an index on `run_variables.timestamp` (schema v5), so
  DAMNIT-web's live updates find the newest variables without scanning the
  whole table.

Fixed:

- Core: Raw extraction jobs only open raw files, so they can run while
  processed files are still being written.
- API: `VariableData` uses the variable name when submitted data has no title.

## [0.4.0]

Added:

- Core: Save `Pandas.Series` and `Pandas.DataFrame` objects from the context
  file execution (!600).
- API: Added the public `Pipeline` API for loading, inspecting, selecting, and
  executing context variables programmatically (!539).
- GUI: export table data as markdown (!597).
- CLI: Added `damnit init` to create a new DAMNIT folder, optionally copying a
  context file and user-editable variables from another proposal (!567).
- CLI: `damnit reprocess` can now target a proposal or DAMNIT directory with
  `--in` (!567).
- API: Runs can now be selected by proposal and run number, including
  `db[proposal, run, variable]` (!563).
- Context: Variable docstrings are used as default descriptions, and the GUI
  shows descriptions as column-header tooltips (!572).
- GUI: Added an action to cancel active Slurm processing jobs from the run
  table (!589).
- API/Core: Variables and Cells can now persist `units` metadata alongside
  saved data and expose it through `VariableData.units` (!564).
- GUI: Numeric summary cells now render unit suffixes when `units` metadata
  is available (!564).

Changed:

- **Breaking** API: `Pipeline`'s argument `input_vars` was renamed
  `param_values` (!601).
- GUI: Migrated from PyQt5 to PyQt6 (!583).

Fixed:

- Context: Variables whose dependencies were skipped are now marked as skipped,
  and the dependency chain is included in the error information. (!561)
- Combiner: Reprocessing a variable removes its previous reduced data before
  saving the new result (!573).
- API: Missing values in table dataframes are represented as `pd.NA` (!575).

## [0.3.0]

Added:

- GUI: Run-table headers can now display hierarchical view for slash-separated
  titles (!520).
- GUI: Hierarchical headers can be switched back to flat (legacy) mode from
  the table menu (!520).
- Core: Introduced a migrations framework to apply future schema changes
  predictably (!510).
- GUI: save/restore column widths setting (!526).
- Core: downsampled 1D data is now saved in the database instead of thumbnail
  (!531).
- GUI: Display interactive sparklines for 1D data in the main table (!531).
- Core: New ``Group`` class decorator to create reusable components (!532).
- API: Added `damnit.submit()` to submit results (with provenance/errors) into
  DAMNIT (!512).
- CLI: Added `damnit combiner run` and `damnit combiner now` commands to
  process fragment files (!512).
- CLI: `damnit read-context` now supports `--no-kafka` (also used by the GUI in
  no-kafka mode) (!521).
- API: `Cell` previews now support returning matplotlib `Axes` objects (!540).
- GUI: Added provenance markers for values submitted via API (!547).

Fixed:

- GUI: Preview renders boolean arrays correctly (!513).
- Context: Dependency errors now show clearer dependency chains, including
  skipped variables due to missing data (!543).
- Core: Context file evaluation now always runs in a sandboxed subprocess
  (!517).

[Full Changelog](https://github.com/European-XFEL/DAMNIT/compare/0.2.1...0.3.0)

## [0.2.1]

Added:

- DB: Each proposal now stores a `damnit_python` setting to pin the interpreter
  that executes the context file (!394).
- GUI: Copy user-editable variables from another proposal to bootstrap new
  databases faster (!475).
- Variables: Dependency annotations accept Unix shell-style glob patterns (e.g.
  `var#detector_*`) (!480).
- Variables: The `@Variable` decorator can be used without parentheses when no
  arguments are needed (!481).

Changed:

- Backend listener revamped to support centralized deployments (!394).
- MyMDC lookups now go through `extra-proposal` (!509).

Fixed:

- GUI: Empty table cells remain read-only and `Cell(data=None)` or `None`
  summaries no longer crash rendering (!448) (!458) (!459).
- Core: Variable execution flushes stdout immediately (!455).
- DB: Orphaned variable tags are removed (!461).
- GUI: Opening databases in read-only locations works again (!515).

[Full Changelog](https://github.com/European-XFEL/DAMNIT/compare/0.2...0.2.1)

## [0.2]

Added:

- GUI: Watch context file for changes saved outside the editor (!304).
- GUI: show when runs are being processed (!322).
- Reads techniques annotation from MyMDC (!338).
- Add a `tags` attribute allowing cathegorizing `Variable`s (!354).
- GUI: Add row filtering (!362).
- Add support for `complex` numbers (!374).
- GUI: Add a Dark theme (!376).
- add a`transient` attribute for variables we don't want to save data (!379).
- GUI: add a visual indicator on columns with active filter (!392)
- GUI: Enhance the filter for numerical data with a slider to select filter
  ranges and a line plot to visualize the data distribution (!400).
- It's now possible to specify the number of runs that will be processed
  concurrently with the `concurrent_jobs` database setting (!408).
- The variables list in the reprocessing dialog is now searchable (!380).
- Errors from executing variables are displayed as tooltips on table cells (!416).
- Store & show preview data as well as summary value (!431).
- GUI: LogViewWindow udpates when new lines are added to the log file (!434).
- GUI: add toggle for plotting 2d data as lines (!449).

Changed:

- Context execution falls back on local machine if slurm fails (!323).
- Status column can be hidden (!324).
- Activate software OpenGL by default on maxwell nodes (!332).
- Use Slurm array jobs to limit concurrent extraction jobs (!335).
- Renamed the 'amore-proto' command to 'damnit' (!386).

Fixed:

- Fixed loading data with WebViewer (!310).
- Added back grid lines for plots of `DataArray`'s (!334).
- Failed to setup new database from the GUI (!337).
- Fixed adding new variable without explicit title as column in GUI (!347).
- Fixed thumbnails of 2D `DataArray`'s to match what is displayed when the
  variable is plotted (!355).
- Fixed crashes when the context file environment is missing dependencies (!356).
- handle failure generating summary while writing results to file (!370).
- Fixed getting the run timestamps from very old proposals where only proc files
  are used (!399).
- Fixed creation of thumbnails for 2D `DataArray`'s with shape `(1, n)` (!401).
- Fixed execution of behaviour of non-cluster variables, previously they were
  incorrectly also executed in cluster jobs (!403).

Deprecated:
- GUI: Standalone comments are no longer supported in the run table(!362).

[Full Changelog](https://github.com/European-XFEL/DAMNIT/compare/0.1.4...0.2)

## [0.1.4]

2024-09-03

Only API change: added a deserialize_plotly option to read() to allow reading the Plotly JSON string.

Added:

- API: Add support for optionally returning the Plotly JSON string (!328).
- GUI: (Re)process runs from the GUI (!285).

Changed:

- GUI: Check context file without blocking GUI thread (!291).
- GUI: xarray plot cbar range limit (!312).
- Update default Python for context file to 202402 environment (!315).

Fixed:

- Add back log message on successful variable computation (!303).
- allow plotting variable with Cell's custom summary value (!306).
- passing through --var options to cluster job (!320).

[Full Changelog](https://github.com/European-XFEL/DAMNIT/compare/0.1.3...0.1.4)

## [0.1.3]

2024-07-25

Added:

- GUI: Show tooltip with full size thumbnail for image items (!263).
- GUI: Add an option to force software OpenGL (!268).
- GUI: Templates for setting up new context files (!248).
- GUI: Table cell formatting with a Cell class (!221).
- GUI: Plot xarray (!289).
- Log timing after each successful variable computation (!247).
- Save plotly figure (!262).
- Add a database config option to skip starting a listener (!277).
- Add back --direct option to run reprocessing directly on local node (!287).

Changed:

- Preserve context file path for tracebacks (!249).
- Improve error handling when opening variables in the GUI (!257).
- Evaluate non-cluster variables in Slurm using Solaris cluster (!256).
- Use Slurm jobs for reprocessing (!270).
- HDF5 array compression (!273).
- Add support for Python 3.12 (!283).

Fixed:

- the API examples (!244)
- Various fixes & improvements to image results (!241).
- Handle standalone comments properly when plotting (!254).
- Explicitly specify maxwell cluster when submitting larger jobs (!266).
- renaming data vars in xarray DataSet objects before saving to HDF5 (!272).
- Prevent variable results with dtypes that cannot be converted to HDF5 (!271).
- returning e.g. bool from variable functions (!276).
- Promote variables to cluster=True if their dependencies are (!286).

[Full Changelog](https://github.com/European-XFEL/DAMNIT/compare/0.1.2...0.1.3)

## [0.1.2]

2024-04-26

Fixed:

- API support for comments and timestamps (!242).

[Full Changelog](https://github.com/European-XFEL/DAMNIT/compare/0.1.1...0.1.2)

## [0.1.1]

2024-04-24

Fixed:

- API dependencies (!239)

[Full Changelog](https://github.com/European-XFEL/DAMNIT/compare/0.1...0.1.1)

## [0.1]

2024-04-23

Initial release of the DAMNIT Python API.

Added:

- GUI: Dialog to select proposal/directory when starting GUI (!9).
- GUI: Set the aspect ratio of images automatically based on their shape (!22).
- GUI: Jump to run, auto-scroll and run-verticalHeader (!73).
- GUI: Zulip support (!76).
- GUI: Add support for exporting the table to a CSV/Excel file (!24).
- GUI: Make per-run logs accessible from the GUI (!128).
- GUI: Add support for deleting variables (!180).
- GUI: Add maximize / minimize buttons to plot dialog (!190).
- GUI: Add the ability to pre-create runs in the database (!209).
- GUI: Add a Python console for debugging (!214).
- GUI: Inspect 2D summarized data (!219).
- Add support for mock runs with --mock for the reprocess command (!19).
- Allow setting default arguments for dependencies (!23).
- Run DAMNIT on the online cluster (!133).
- Add summary method (e.g. 'mean', 'sum') to database (!167).
- Migrate the `time_comments` and `variables` tables (!169).
- Add a migration for the short-lived intermediate v1 format (!176).
- Store variables from context file in database (!203).
- Improve support for executing a context file in another environment (!111).
- Add support for returning Axes from variables (!223).
- Mymdc proxy (!226).

Changed:

- GUI: Swap the plotting widgets axis order so they make sense (!88).
- GUI: Add reload button to the editor (!119).
- GUI: Delete variable in GUI without reloading entire table (!217).
- Skip non-existent runs when reprocessing (!89).
- Reorganise run-processing logs (!118).

Fixed:

- GUI: call to get_column_states() while exporting to Zulip (!201).
- GUI: filtering of disabled runs (!202).
- GUI: Handle standalone comments properly (!170).
- GUI: relative heights of the editor widgets (!123).
- GUI: selecting rows for sending table to Zulip (!207).
- GUI: sorting by column in the GUI (!206).
- GUI: hidden header when loading a new proposal in a running GUI (!227).
- Make slurm jobs respect --match (!64).
- Ensure that proc variables have access to raw data in the run object (!65).
- Only attempt to change file permissions when the user is the owner (!67).
- Handle all exceptions when checking for proc data (!104).
- --mock (!112).
- getting POSIX timestamps from files (!105).
- migration of old DataArray's (!204).
- migration with scalar coordinates from DataArrays (!189).
- sending updates containing PNG thumbnails (!182).
- Don't try to find max_diff from empty datasets (!187).
- the DPI calculation for creating thumbnails (!175).
- kafka event for offline correction (!136).
- setup/open context dir on the online cluster (!236).
- subtraction fails on arrays of boolean (!195).
- Skip over Variables returning unexpected types (!220).

[Full Changelog](https://github.com/European-XFEL/DAMNIT/commits/0.1)


[0.4.0]: https://github.com/European-XFEL/DAMNIT/releases/tag/0.4.0
[0.3.0]: https://github.com/European-XFEL/DAMNIT/releases/tag/0.3.0
[0.2.1]: https://github.com/European-XFEL/DAMNIT/releases/tag/0.2.1
[0.2]: https://github.com/European-XFEL/DAMNIT/releases/tag/0.2
[0.1.4]: https://github.com/European-XFEL/DAMNIT/releases/tag/0.1.4
[0.1.3]: https://github.com/European-XFEL/DAMNIT/releases/tag/0.1.3
[0.1.2]: https://github.com/European-XFEL/DAMNIT/releases/tag/0.1.2
[0.1.1]: https://github.com/European-XFEL/DAMNIT/releases/tag/0.1.1
[0.1]: https://github.com/European-XFEL/DAMNIT/releases/tag/0.1
