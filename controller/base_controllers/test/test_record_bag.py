"""controller_launch.xml's record_bag: the recorder's options, the topics and the run info it is given."""
import re
import sqlite3
from pathlib import Path

from controller import record_bag

LAUNCH = Path(__file__).resolve().parents[1] / 'launch' / 'controller_launch.xml'


def test_the_recorder_splits_the_bag_and_writes_it_crash_resilient():
    cmd = record_bag.command(Path('/bags/x'), ['/a', '/b'])
    assert cmd[:5] == ['ros2', 'bag', 'record', '-o', '/bags/x']
    assert cmd[cmd.index('--max-bag-duration') + 1] == '60'
    assert cmd[cmd.index('--storage-preset-profile') + 1] == 'resilient'
    assert cmd[-2:] == ['/a', '/b']


def test_the_bag_holds_the_values_the_controller_used_and_every_change():
    topics = re.search(r'<arg name="bag_topics" default="([^"]*)"', LAUNCH.read_text()).group(1).split()
    assert {'/rosout', '/parameter_events', '/controller/diagnostics'} <= set(topics)


def test_every_launch_arg_but_the_bag_ones_goes_into_the_run_info():
    text = LAUNCH.read_text()
    args = set(re.findall(r'<arg name="(\w+)"', text)) - {'record_bag', 'bag_dir', 'bag_name', 'bag_topics'}
    passed = set(re.findall(r'--info=(\w+)=\$\(var (\w+)\)', text))
    assert {name for name, var in passed if name == var} == args


def test_run_info_names_the_commits_and_the_args(tmp_path):
    text = record_bag.run_info(tmp_path, ['mode=MPC'])
    assert 'race_stack: unknown' in text and 'progress_mpc: unknown' in text  # tmp_path is not a git checkout
    assert 'arg mode=MPC' in text


def test_recover_applies_the_journal_of_a_killed_recording(tmp_path, monkeypatch):
    bag = tmp_path / 'bag'
    bag.mkdir()
    db = sqlite3.connect(bag / 'bag_0.db3')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE messages (id INTEGER)')
    db.executemany('INSERT INTO messages VALUES (?)', [(i,) for i in range(5)])
    db.commit()
    assert (bag / 'bag_0.db3-wal').exists()  # left open: the rows are in the journal, as after a SIGKILL
    reindexed = []
    monkeypatch.setattr(record_bag.subprocess, 'run', lambda cmd, check: reindexed.append(cmd))
    record_bag.recover(bag)
    db.close()
    assert reindexed == [['ros2', 'bag', 'reindex', str(bag), '-s', 'sqlite3']]
    assert sqlite3.connect(bag / 'bag_0.db3').execute('SELECT count(*) FROM messages').fetchone()[0] == 5
