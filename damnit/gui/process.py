import logging
import re
from pathlib import Path
import extra_proposal

from extra_data.read_machinery import find_proposal
from PyQt6 import QtWidgets
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialogButtonBox
from superqt import QSearchableListWidget

from ..backend.extraction_control import ExtractionRequest
from ..context import RunData

log = logging.getLogger(__name__)

run_range_re = re.compile(r"(\d+)(-\d+)?$")

RUNS_MSG = "Enter run numbers & ranges e.g. '17, 20-32'"

deselected_vars = set()


def parse_run_ranges(ranges: str) -> list[int]:
    res = []
    for run_s in ranges.split(","):
        if m := run_range_re.match(run_s.strip()):
            start = int(m[1])
            if m[2] is None:
                end = start
            else:
                end = int(m[2][1:])
                if start > end:
                    return []
            res.extend(range(start, end + 1))
        else:
            return []

    return res


def fmt_run_ranges(run_nums: list[int]) -> str:
    if not run_nums:
        return ""

    range_starts, range_ends = [run_nums[0]], []
    current_range_end = run_nums[0]
    for r in run_nums[1:]:
        if r > current_range_end + 1:
            range_ends.append(current_range_end)
            range_starts.append(r)
        current_range_end = r
    range_ends.append(current_range_end)

    s_pieces = []
    for start, end in zip(range_starts, range_ends):
        if start == end:
            s_pieces.append(str(start))
        else:
            s_pieces.append(f"{start}-{end}")

    return ", ".join(s_pieces)


def find_runs(runs: list[int], propnum: str) -> list[int]:
    try:
        prop_dir = Path(find_proposal(f"p{int(propnum):06}"))
        raw_runs = {p.name for p in (prop_dir / 'raw').iterdir()}
    except Exception:  # E.g. propnum is not numeric or permission denied
        return []

    return [run for run in runs if f'r{run:04}' in raw_runs]

def find_all_runs(propnum: str) -> list[int]:
    """Return every run number found in the proposal's raw folder, sorted.

    propnum is the proposal number as text, as typed in the dialog.
    Returns an empty list if the proposal cannot be found or read.
    """
    try:
        return extra_proposal.Proposal(int(propnum)).runs()
    except Exception:
        return []

class ProcessingDialog(QtWidgets.QDialog):
    selected_runs = ()
    all_vars_selected = False
    no_vars_selected = False

    def __init__(self, proposal: str, runs: list[int], var_ids_titles, tags=None, parent=None):
        super().__init__(parent)

        self.tags = tags or {}
        print('WE got tags', self.tags)

        self.setWindowTitle("Process runs")

        main_vbox = QtWidgets.QVBoxLayout()
        self.setLayout(main_vbox)

        hbox1 = QtWidgets.QHBoxLayout()
        main_vbox.addLayout(hbox1)

        grid1 = QtWidgets.QGridLayout()
        hbox1.addLayout(grid1)
        vbox2 = QtWidgets.QVBoxLayout()
        hbox1.addLayout(vbox2)

        self.edit_prop = QtWidgets.QLineEdit(proposal)
        grid1.addWidget(QtWidgets.QLabel("Proposal:"), 0, 0)    
        grid1.addWidget(self.edit_prop, 0, 1)   

        self.edit_runs = QtWidgets.QLineEdit(fmt_run_ranges(runs)) 
        self.edit_runs.textChanged.connect(self.validate_runs)

        self.runs_hint = QtWidgets.QLabel(RUNS_MSG) # the grey hint text
        self.runs_hint.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self.runs_hint.setWordWrap(True)
        grid1.addWidget(QtWidgets.QLabel("Runs:"), 1, 0)
        grid1.addWidget(self.edit_runs, 1, 1)

        self.check_all_runs = QtWidgets.QCheckBox("All runs in proposal")
        self.check_all_runs.toggled.connect(self.on_all_runs_toggled)  
        grid1.addWidget(self.check_all_runs, 2, 1)                     
        self._runs_before_all = ""                                     

        grid1.addWidget(self.runs_hint, 3, 0, 1, 2)                    

        # list of tags: ticking a tag will select its variables (added in a later step)
        self.tags_list = QtWidgets.QListWidget()
        self.tags_list.setMaximumHeight(90)
        vbox2.addWidget(QtWidgets.QLabel("Tags:"))
        vbox2.addWidget(self.tags_list)

        for tag in sorted(self.tags):
            itm = QtWidgets.QListWidgetItem(tag)
            itm.setCheckState(Qt.CheckState.Unchecked)
            self.tags_list.addItem(itm)

        self.tags_list.itemChanged.connect(self.on_tag_toggled)

        self.vars_list = QSearchableListWidget()
        self.vars_list.filter_widget.setPlaceholderText("Search variable")
        self.vars_list.layout().setContentsMargins(0, 0, 0, 0)
        vbox2.addWidget(self.vars_list)

        self.btn_select_all = QtWidgets.QPushButton("Select all")
        self.btn_select_all.clicked.connect(self.select_all)
        self.btn_deselect_all = QtWidgets.QPushButton("Deselect all")
        self.btn_deselect_all.clicked.connect(self.deselect_all)
        hbox_select_btns = QtWidgets.QHBoxLayout()
        hbox_select_btns.addWidget(self.btn_select_all)
        hbox_select_btns.addWidget(self.btn_deselect_all)
        vbox2.addLayout(hbox_select_btns)

        self.dlg_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.dlg_buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self.dlg_buttons.accepted.connect(self.accept)
        self.dlg_buttons.rejected.connect(self.reject)
        main_vbox.addWidget(self.dlg_buttons)

        for var_id, title in var_ids_titles:
            itm = QtWidgets.QListWidgetItem(title)
            itm.setData(Qt.ItemDataRole.UserRole, var_id)
            itm.setCheckState(Qt.CheckState.Unchecked if var_id in deselected_vars else Qt.CheckState.Checked)
            self.vars_list.addItem(itm)

        self.vars_list.itemChanged.connect(self.validate_vars)

        self.validate_runs()
        self.validate_vars()

        self.edit_runs.setFocus()

    def validate_runs(self):
        runs = parse_run_ranges(self.edit_runs.text())
        self.selected_runs = find_runs(runs, self.edit_prop.text())
        if runs:
            msg = f"{len(self.selected_runs)} runs selected"
            if nmissing := len(runs) - len(self.selected_runs):
                msg += f" - {nmissing} more run numbers don't exist or aren't accessible"
            self.runs_hint.setText(msg)
        else:
            self.runs_hint.setText(RUNS_MSG)
        self.validate()

    def on_all_runs_toggled(self, checked: bool):
        if not checked:
            return                                      

        runs = find_all_runs(self.edit_prop.text())      
        self.edit_runs.setText(fmt_run_ranges(runs))     
        if not runs:
            self.runs_hint.setText("No runs found in this proposal")


    def selected_tags(self) -> list[str]:
        return [self.tags_list.item(i).text()
                for i in range(self.tags_list.count())
                if self.tags_list.item(i).checkState() == Qt.CheckState.Checked]

    def on_tag_toggled(self):
        tags = self.selected_tags()

        ids = set()
        for tag in tags:
            ids.update(self.tags[tag])

        for itm in self._var_list_items():
            on = not tags or itm.data(Qt.ItemDataRole.UserRole) in ids
            itm.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)


    def validate_vars(self):
        checks = [itm.checkState() == Qt.CheckState.Checked for itm in self._var_list_items()]
        self.all_vars_selected = all_sel = all(checks)
        self.no_vars_selected = none_sel = not any(checks)
        self.btn_select_all.setEnabled(not all_sel)
        self.btn_deselect_all.setEnabled(not none_sel)
        self.validate()

    def validate(self):
        valid = bool(self.selected_runs) and not self.no_vars_selected
        self.dlg_buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(valid)

    def _var_list_items(self):
        for i in range(self.vars_list.count()):
            yield self.vars_list.item(i)

    def select_all(self):
        for itm in self._var_list_items():
            itm.setCheckState(Qt.CheckState.Checked)

    def deselect_all(self):
        for itm in self._var_list_items():
            itm.setCheckState(Qt.CheckState.Unchecked)


    def save_vars_selection(self):
        global deselected_vars
        deselected_vars = {
            itm.data(Qt.ItemDataRole.UserRole) for itm in self._var_list_items()
            if itm.checkState() == Qt.CheckState.Unchecked
        }

    def accept(self):
        self.save_vars_selection()
        super().accept()

    def reject(self):
        self.save_vars_selection()
        super().reject()

    def proposal_num(self) -> str:
        return self.edit_prop.text()

    def selected_vars(self):
        return [itm.data(Qt.ItemDataRole.UserRole) for itm in self._var_list_items()
                if itm.checkState() == Qt.CheckState.Checked]

    def extraction_requests(self) -> list[ExtractionRequest]:
        prop = int(self.proposal_num())

        if self.all_vars_selected:
            var_ids = ()
        else:
            var_ids = tuple(self.selected_vars())
        requests = [ExtractionRequest(r, prop, RunData.ALL, variables=var_ids)
                    for r in self.selected_runs]
        for req in requests[1:]:
            req.update_vars = False
        return requests


if __name__ == '__main__':
    app = QtWidgets.QApplication([])
    dlg = ProcessingDialog("1234", [3, 4, 5, 6, 10],
        [("test_var", "Test variable"), ("n_trains", "Trains")]
    )
    if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
        print("Proposal:", dlg.proposal_num())
        print("Runs:", dlg.selected_runs)
        print("Variables:", dlg.selected_vars())
