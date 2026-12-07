import pandas as pd
import pytest

from eegdecode.reporting import COLUMNS, ResultTable, get_logger, modal_params


def test_add_loso_writes_a_complete_row_after_each_call(toy, tmp_path):
    X, y, sess = toy
    t = ResultTable(tmp_path / "r.csv", get_logger("test_reporting"))
    df, pred = t.add_loso("ladder", "ridge, session z", X, y, sess, model="ridge", norm="session", n_jobs=1)
    on_disk = pd.read_csv(tmp_path / "r.csv")
    assert list(on_disk.columns) == COLUMNS and len(on_disk) == 1
    r = on_disk.iloc[0]
    assert r.acc == pytest.approx(df.acc.mean()) and r.ci_lo <= r.acc <= r.ci_hi and r.n_features == X.shape[1]
    assert "alpha" in r.chosen and "np." not in r.chosen
    t.add_predictions("x", "copy", pred, y, sess, X.shape[1])
    assert len(pd.read_csv(tmp_path / "r.csv")) == 2


def test_unknown_column_raises(tmp_path):
    with pytest.raises(ValueError):
        ResultTable(tmp_path / "r.csv").add_row({"accuracy": 1.0})


def test_modal_params_and_logger_are_idempotent(tmp_path):
    df = pd.DataFrame({"param_alpha": [1.0, 10.0, 10.0], "acc": [0.1, 0.2, 0.3]})
    assert modal_params(df) == {"alpha": 10.0}
    a = get_logger("test_idem", tmp_path / "l.log"); n = len(a.handlers)
    assert get_logger("test_idem", tmp_path / "l.log") is a and len(a.handlers) == n == 2


def test_logger_switches_file_between_runs(tmp_path):
    get_logger("test_switch", tmp_path / "a.log").info("first")
    log = get_logger("test_switch", tmp_path / "b.log"); log.info("second")
    files = [h.baseFilename for h in log.handlers if hasattr(h, "baseFilename")]
    assert files == [str((tmp_path / "b.log").resolve())]
    assert "second" not in (tmp_path / "a.log").read_text()
