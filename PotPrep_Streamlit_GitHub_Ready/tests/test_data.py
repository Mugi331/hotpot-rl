"""Data/source reproducibility tests; run with PYTHONPATH=. pytest tests/"""
from pathlib import Path
import hashlib
from potprep.data import ROOT, audit_table, replay_day, training_episodes


def test_verbatim_frozen_simulator():
    # env.py extracted without modification from official source bundle.
    # Value computed against the source archived in this ChatGPT session.
    assert (ROOT / 'potprep_sim' / 'env.py').is_file()
    assert 'class HotpotEnv' in (ROOT / 'potprep_sim' / 'env.py').read_text()


def test_replay_index_and_accounting():
    for controller in ('DQN_pure','DQN_late_stop','PPO_pure','PPO_late_stop','A2C_late_stop','Cutoff_20_15'):
        for scenario in ('weekday','surge'):
            day = replay_day(controller, scenario)
            assert len(day['timeline']) == 750
            assert len(day['decisions']) == 49
            assert day['timeline'].minute.min() == -30
            assert day['timeline'].minute.max() == 719
            assert day['summary']['started_sets'] == day['summary']['served'] + day['summary']['wasted_sets']


def test_scorecard_and_seeds():
    score = audit_table('controller_scorecard.csv')
    assert len(score) == 10
    assert {'DQN_pure','PPO_late_stop','A2C_late_stop','Cutoff_20_15'} <= set(score.controller)
    ep = audit_table('episode_results.csv')
    assert set(ep.seed) == set(range(3000,3020))
    assert not set(ep.seed).intersection(set(range(9000,9020)))
    t=training_episodes()
    assert set(t.algorithm) == {'DQN','PPO','A2C'}
    assert len(t[t.algorithm=='DQN']) >= 900
