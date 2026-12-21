import json
from importlib.util import find_spec

import h5py
import numpy as np
import pytest
import xarray as xr

from damnit.api import Damnit, submit
from damnit.context import Cell
from damnit.backend.combine import combine, FileSubmissionProcessor
from damnit.backend.db import MsgKind
from damnit.backend.listener import ListenerDB
from damnit.ctxsupport.damnit_writing import DamnitFileWriter
from damnit.definitions import FILE_SUBMIT_TOPIC


class SubmitHelper:
    def __init__(self, broker, db, db_dir):
        self.broker = broker
        self.db = db
        self.db_dir = db_dir
        self.combiner = FileSubmissionProcessor(
            consumer_config={'auto_offset_reset': 'earliest'}
        )

    def submit_and_combine(self, proposal, run, data, provenance='test', errors=None):
        with self.broker.assert_produces(FILE_SUBMIT_TOPIC):
            submit(proposal, run, data,
                   provenance=provenance,
                   damnit_dir=self.db_dir,
                   errors=errors,
            )

        with self.broker.assert_produces(self.db.kafka_topic) as new_records:
            self.combiner.handle_one_message()
            self.combiner.producer.flush(timeout=5)

        return new_records

    def shutdown(self):
        self.combiner.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()


def test_combiner_service(mock_db, mock_kafka_broker):
    db_dir, db = mock_db

    with SubmitHelper(mock_kafka_broker, db, db_dir) as sh:
        new_records = sh.submit_and_combine(np.int64(1234), np.int32(56), {
            # We need start_time in the DB for the API to see the run
            "array": np.arange(10), "start_time": 1776335722
        })

        msgs = [json.loads(r.value) for r in new_records]
        assert [m['msg_kind'] for m in msgs] == [MsgKind.run_values_updated.value]
        assert set(msgs[0]['data']['values']) == {"array", "start_time"}

        api_obj = Damnit(db_dir)
        np.testing.assert_array_equal(api_obj[56, "array"].read(), np.arange(10))

        sh.submit_and_combine(1234, 56, {"array": np.arange(15)})

        np.testing.assert_array_equal(api_obj[56, "array"].read(), np.arange(15))


def test_combiner_skips_unmonitored(mock_db, mock_kafka_broker, tmp_path):
    db_dir, db = mock_db
    listener_dir = tmp_path / "listener"
    listener_dir.mkdir()
    listener_db = ListenerDB(listener_dir)
    listener_db.add_proposal_db(1234, db_dir, official=True)
    listener_db.set_monitor(db_dir, False)

    combiner = FileSubmissionProcessor(
        consumer_config={'auto_offset_reset': 'earliest'}, listener_dir=listener_dir
    )
    with mock_kafka_broker.assert_produces(FILE_SUBMIT_TOPIC):
        submit(1234, 56, {"array": np.arange(10)}, provenance="test", damnit_dir=db_dir)
    combiner.handle_one_message()
    combiner.shutdown()

    # The fragment should be left alone
    h5_dir = db_dir / "extracted_data"
    assert not (h5_dir / "p1234_r56.h5").exists()
    assert len(list(h5_dir.glob("*.ready.h5"))) == 1

    # Unregistered databases are only monitored in dynamic mode
    listener_db.settings["static_mode"] = True
    assert not listener_db.is_monitored(1234, tmp_path / "other")
    listener_db.settings["static_mode"] = False
    assert listener_db.is_monitored(1234, tmp_path / "other")


@pytest.mark.parametrize("proposal, run", [(1234.0, 56), (1234, 56.0)])
def test_submit_rejects_non_integer_run_ids(tmp_path, proposal, run):
    with pytest.raises(TypeError):
        submit(proposal, run, {}, provenance="test", damnit_dir=tmp_path)

    assert not (tmp_path / "extracted_data").exists()


def test_combiner_clears_previous_data(mock_db, mock_kafka_broker):
    db_dir, db = mock_db
    h5_path = db_dir / "extracted_data" / "p1234_r56.h5"

    with SubmitHelper(mock_kafka_broker, db, db_dir) as sh:

        sh.submit_and_combine(1234, 56, {
            "array": np.arange(10),
            "start_time": 1776335722,
        })

        with h5py.File(h5_path) as f:
            assert "array" in f
            assert ".reduced/array" in f
            assert ".errors/array" not in f

        sh.submit_and_combine(
            1234, 56, {}, errors={"array": RuntimeError("boom")}
        )

        with h5py.File(h5_path) as f:
            assert "array" not in f
            assert ".reduced/array" not in f
            assert ".errors/array" in f

        attrs = db.conn.execute(
            "SELECT attributes FROM run_variables WHERE proposal=? AND run=? AND name=?",
            (1234, 56, "array"),
        ).fetchone()[0]
        assert json.loads(attrs) == {
            "error": "boom",
            "error_cls": "RuntimeError",
        }

        sh.submit_and_combine(
            1234, 56, {"array": np.arange(15)},
        )

        with h5py.File(h5_path) as f:
            assert "array" in f
            assert ".reduced/array" in f
            assert ".errors/array" not in f
            np.testing.assert_array_equal(f["array/data"][()], np.arange(15))

        attrs = db.conn.execute(
            "SELECT attributes FROM run_variables WHERE proposal=? AND run=? AND name=?",
            (1234, 56, "array"),
        ).fetchone()[0]
        assert attrs is None


def test_combine_special_group_only(mock_db, mock_kafka_broker):
    db_dir, db = mock_db
    h5_path = db_dir / "extracted_data" / "p1234_r56.h5"

    with SubmitHelper(mock_kafka_broker, db, db_dir) as sh:

        sh.submit_and_combine(1234, 56,
            {"summary_only": Cell(data=None, summary_value=7), "preview_only": Cell(data=None, preview=np.arange(4))},
            errors={"error_only": Exception("boom")}
        )

        with h5py.File(h5_path) as f:
            assert ".reduced/summary_only" in f
            assert ".preview/preview_only" in f
            assert ".errors/error_only" in f
            assert "summary_only" not in f
            assert "preview_only" not in f
            assert "error_only" not in f
            assert f[".reduced/summary_only"][()] == 7
            np.testing.assert_array_equal(f[".preview/preview_only"][()], np.arange(4))
            assert f[".errors/error_only"].asstr()[()] == "boom"


def test_combine_scans_destination_once(tmp_path, monkeypatch):
    dst = tmp_path / "combined.h5"
    src = tmp_path / "fragment.h5"
    with h5py.File(dst, "w") as f:
        writer = DamnitFileWriter(f)
        writer.store_data("replace", xr.DataArray([3], dims="old", name="data"))
        writer.store_data("original", xr.DataArray([1, 2], dims="x", name="data"))
        # Dimension IDs can have gaps after previous replacements.
        for ds in f["original"].values():
            ds.attrs.modify("_Netcdf4Dimid", 8)

    scans = []
    visititems = h5py.File.visititems

    def track_scan(file, callback):
        if file.filename == str(dst):
            scans.append(file.filename)
        return visititems(file, callback)

    monkeypatch.setattr(h5py.File, "visititems", track_scan)
    with h5py.File(src, "w") as f:
        f.create_dataset("scalar", data=42)
    combine(src, dst)
    assert not scans

    for iteration in range(2):
        with h5py.File(src, "w") as f:
            writer = DamnitFileWriter(f)
            for name, dim in [("replace", "y"), ("added", "z")]:
                writer.store_data(name, xr.DataArray([iteration], dims=dim, name="data"))
                # Reuse the same source ID so the offset must advance between copies.
                for ds in f[name].values():
                    ds.attrs.modify("_Netcdf4Dimid", 0)
        combine(src, dst)
        assert len(scans) == iteration + 1
        with h5py.File(dst) as f:
            assert f["scalar"][()] == 42
            assert "old" not in f["replace"]
            ids = set()
            for name, dim in [("original", "x"), ("replace", "y"), ("added", "z")]:
                group = f[name]
                scale = group[dim]
                dimid = int(scale.attrs["_Netcdf4Dimid"])
                assert dimid == group["data"].attrs["_Netcdf4Dimid"]
                if name == "original":
                    assert dimid == 8
                else:
                    assert dimid > 8
                ids.add(dimid)
                assert group["data"].dims[0][0] == scale
                np.testing.assert_array_equal(
                    group["data"][:], [1, 2] if name == "original" else [iteration]
                )
            assert len(ids) == 3


@pytest.mark.skipif(find_spec("netCDF4") is None, reason="netCDF4 not installed")
def test_combine_netcdf_dimensions(tmp_path):
    import netCDF4
    dst = tmp_path / "combined.h5"

    for name, dims, shape in [
        ("first", ("x", "y"), (2, 3)),
        ("second", ("u", "v"), (4, 5)),
        ("third", ("α", "β", "γ"), (6, 7, 8))
    ]:
        src = tmp_path / f"{name}.h5"
        with h5py.File(src, "w") as f:
            DamnitFileWriter(f).store_data(
                name, xr.DataArray(np.zeros(shape), dims=dims, name="data")
            )
            # Model an HDF5 image marker.
            if name == "second":
                f[f"{name}/data"].attrs["CLASS"] = "IMAGE"
                f[f"{name}/data"].attrs["IMAGE_VERSION"] = "1.2"
        combine(src, dst)

    with netCDF4.Dataset(dst) as f:
        assert f.groups["first"].variables["data"].dimensions == ("x", "y")
        assert f.groups["second"].variables["data"].dimensions == ("u", "v")
        assert f.groups["third"].variables["data"].dimensions == ("α", "β", "γ")

    with h5py.File(dst) as f:
        assert f["second/data"].attrs["CLASS"] == "IMAGE"
        assert f["second/data"].attrs["IMAGE_VERSION"] == "1.2"
        assert f["second/u"].attrs["CLASS"] == b"DIMENSION_SCALE"
