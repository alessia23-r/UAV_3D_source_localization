"""The study of the tuning: number of trials, Sobol first, several workers together, restart after a stop."""
import multiprocessing as mp

import optuna
import pytest
import torch

from src.charting.common import tuning as T

optuna.logging.set_verbosity(optuna.logging.ERROR)
S = T.STATE


def rules(trials=12, sobol=4):
    return dict(T.load(), trials=trials, sobol=sobol)


def fake(trial, tun, data, scenario, pipeline, head, out, device=None):
    """Instead of a training: an error that depends on the learning rate, with the two checks."""
    v = abs(trial.params["train.lr"] - 1e-3) * 1e3
    for c in (50, 75):
        trial.report(v, c)
        if trial.should_prune():
            raise optuna.TrialPruned
    return v


def run(out, tun, worker=0, workers=1):
    T.objective = fake
    T.work(out, tun, None, "rural_lawn", "csi", "gru", worker, workers, "cpu")


def test_one_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "objective", fake)
    tun = rules()
    T.prepare(tmp_path, tun, "rural_lawn", "gru")
    run(tmp_path, tun)
    t = T.open_study(tmp_path, tun).trials
    assert len(t) == 12 and all(x.state in (S.COMPLETE, S.PRUNED) for x in t)
    assert [x.params for x in t[:4]] == T.sobol(T.space(tun, "gru"), 4)
    assert all(x.state == S.COMPLETE for x in t[:4])                  # the first ones are never stopped
    T.prepare(tmp_path, tun, "rural_lawn", "gru")                     # complete study: nothing more to do
    run(tmp_path, tun)
    assert len(T.open_study(tmp_path, tun).trials) == 12


def test_workers_together(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "objective", fake)
    tun = rules(trials=14)
    T.prepare(tmp_path, tun, "rural_lawn", "gru")
    ps = [mp.get_context("spawn").Process(target=run, args=(tmp_path, tun, i, 3)) for i in range(3)]
    [p.start() for p in ps]
    [p.join() for p in ps]
    assert [p.exitcode for p in ps] == [0, 0, 0]
    t = T.open_study(tmp_path, tun).trials
    assert len(t) == 14 and all(x.state in (S.COMPLETE, S.PRUNED) for x in t)
    assert len({tuple(x.params.items()) for x in t}) == 14


def test_restart(tmp_path, monkeypatch):
    """A trial left open by a stopped job is marked as failed and done again with the same hyperparameters."""
    monkeypatch.setattr(T, "objective", fake)
    tun = rules(trials=6)
    study = T.prepare(tmp_path, tun, "rural_lawn", "gru")
    lost = T.next_trial(study, tun, T.space(tun, "gru"), tmp_path / "ask.lock").params
    T.prepare(tmp_path, tun, "rural_lawn", "gru")
    run(tmp_path, tun)
    t = T.open_study(tmp_path, tun).trials
    assert t[0].state == S.FAIL and sum(x.state in (S.COMPLETE, S.PRUNED) for x in t) == 6
    assert sum(x.params == lost and x.state != S.FAIL for x in t) == 1


def test_rules_cannot_change(tmp_path):
    tun = rules()
    T.prepare(tmp_path, tun, "rural_lawn", "gru")
    T.prepare(tmp_path, dict(tun, trials=20), "rural_lawn", "gru")    # more trials: fine
    with pytest.raises(SystemExit):
        T.prepare(tmp_path, dict(tun, checks=[0.5]), "rural_lawn", "gru")


def test_out_of_memory(tmp_path, monkeypatch):
    """A network too large for the GPU is a stopped trial, and the study goes on."""
    from tests.test_trial import setup

    def full(*a, **k):
        raise torch.OutOfMemoryError("full")

    tun, data = setup("csi", 2 * 16 * 8)
    tun.update(trials=2, sobol=2)
    monkeypatch.setattr(T.train, "fit", full)
    T.prepare(tmp_path, tun, "rural_lawn", "gru")
    T.work(tmp_path, tun, data, "rural_lawn", "csi", "gru", device="cpu")
    t = T.open_study(tmp_path, tun).trials
    assert [x.state for x in t] == [S.PRUNED] * 2 and all(x.user_attrs["oom"] and x.user_attrs["params"] > 0 for x in t)


def test_done(tmp_path, monkeypatch):
    """done: all the trials completed or pruned and none running (what validation.sh waits for)."""
    monkeypatch.setattr(T, "objective", fake)
    tun = rules(trials=6)
    assert not T.done(tmp_path, tun)                                  # no study yet
    study = T.prepare(tmp_path, tun, "rural_lawn", "gru")
    T.next_trial(study, tun, T.space(tun, "gru"), tmp_path / "ask.lock")       # a trial left running by a stopped job
    assert not T.done(tmp_path, tun)
    T.prepare(tmp_path, tun, "rural_lawn", "gru")
    run(tmp_path, tun)
    assert T.done(tmp_path, tun) and not T.done(tmp_path, dict(tun, trials=7))
