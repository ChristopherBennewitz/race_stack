"""Records the controller's rosbag (controller_launch.xml's record_bag) and notes what it ran with.

The bag is split into one-minute files with SQLite's ``resilient`` preset, so a car that loses power or a recorder that is
killed loses at most the last file instead of leaving one corrupt database. Next to the bag's own files goes
``run_info.txt``: the commits of race_stack and progress_mpc (``-dirty`` if they had local changes) and the launch
arguments of controller_launch.xml. The values the MPC used, and every change made while driving,
are in the recorded ``/rosout`` and ``/parameter_events``.

``ros2 bag`` runs as a child: this process writes the info file once it has created the folder (it refuses an existing
one), passes the launch's SIGINT / SIGTERM on so it closes the bag cleanly, and waits for it. Nothing is left orphaned,
which matters in the container, whose PID 1 does not reap orphans.
"""
import argparse
import datetime
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

SPLIT_SECONDS = 60


def race_stack_root() -> Path:
    """$RACE_STACK_ROOT, else the parent of $MAPS_DIR (race_stack/maps), else $HOME."""
    if os.environ.get('RACE_STACK_ROOT'):
        return Path(os.environ['RACE_STACK_ROOT'])
    maps = os.environ.get('MAPS_DIR', '').rstrip('/')
    return Path(maps).parent if maps else Path.home()


def git_version(path: Path) -> str:
    try:
        out = subprocess.run(['git', '-C', str(path), 'describe', '--always', '--dirty', '--abbrev=12'],
                             capture_output=True, text=True, timeout=5)
        branch = subprocess.run(['git', '-C', str(path), 'rev-parse', '--abbrev-ref', 'HEAD'],
                                capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return 'unknown'
    if out.returncode != 0:
        return 'unknown (not a git checkout)'
    return f"{out.stdout.strip()} ({branch.stdout.strip()})"


def run_info(root: Path, args: list[str]) -> str:
    lines = [f"recorded: {datetime.datetime.now().isoformat(timespec='seconds')}",
             f"race_stack: {git_version(root)}",
             f"progress_mpc: {git_version(root / 'progress_mpc')}"]
    lines += [f"arg {arg}" for arg in args]
    return '\n'.join(lines) + '\n'


def command(out: Path, topics: list[str]) -> list[str]:
    return ['ros2', 'bag', 'record', '-o', str(out), '--max-bag-duration', str(SPLIT_SECONDS),
            '--storage-preset-profile', 'resilient', *topics]


def write_info_when_created(out: Path, text: str, timeout: float = 30.0, alive=lambda: True) -> None:
    """Waits for ros2 bag to create the folder, then writes run_info.txt into it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and alive():
        if out.is_dir():
            (out / 'run_info.txt').write_text(text)
            return
        time.sleep(0.2)
    print(f"record_bag: {out} did not appear within {timeout:.0f} s; no run_info.txt", file=sys.stderr)


def recover(bag: Path) -> None:
    """Makes a bag whose recorder was killed (power loss, SIGKILL) readable: ros2 bag writes metadata.yaml only when it
    closes, and the open file's last messages are still in its SQLite journal (-wal). Applies each file's journal, then
    rebuilds metadata.yaml with ros2 bag reindex."""
    files = sorted(bag.glob('*.db3'))
    if not files:
        raise SystemExit(f"record_bag: no .db3 files in {bag}")
    for path in files:
        db = sqlite3.connect(path)
        try:
            db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            db.execute('PRAGMA journal_mode=DELETE')
            count = db.execute('SELECT count(*) FROM messages').fetchone()[0]
        except sqlite3.DatabaseError as e:
            count = f"unreadable ({e})"
        finally:
            db.close()
        print(f"{path.name}: {count} messages")
    if (bag / 'metadata.yaml').exists():
        print(f"{bag}/metadata.yaml exists (the recorder closed it); kept")
        return
    subprocess.run(['ros2', 'bag', 'reindex', str(bag), '-s', 'sqlite3'], check=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bag-dir', default='', help="empty: <race_stack>/sysid_bags")
    parser.add_argument('--name', default='', help="empty: <mode>_<timestamp>")
    parser.add_argument('--mode', default='bag')
    parser.add_argument('--topics', nargs='+', default=[], help="topics, also space separated in one argument")
    parser.add_argument('--info', action='append', default=[], help="key=value for run_info.txt; repeatable")
    parser.add_argument('--recover', nargs='+', type=Path, metavar='BAG',
                        help="instead of recording: make bags whose recorder was killed readable (see recover)")
    args, _ = parser.parse_known_args(argv)  # ignores --ros-args from the launch
    if args.recover:
        for bag in args.recover:
            recover(bag.expanduser())
        return
    if not args.topics:
        parser.error('--topics is required when recording')

    root = race_stack_root()
    bag_dir = Path(args.bag_dir).expanduser() if args.bag_dir else root / 'sysid_bags'
    bag_dir.mkdir(parents=True, exist_ok=True)
    out = bag_dir / (args.name or f"{args.mode}_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    text = run_info(root, args.info)
    print(f"recording to {out}", flush=True)

    # Its own session: a Ctrl-C in the terminal reaches this process only, so ros2 bag gets the one signal passed on below
    # (a second SIGINT while it closes the bag could cut that short).
    recorder = subprocess.Popen(command(out, [t for arg in args.topics for t in arg.split() if t.startswith('/')]),
                                start_new_session=True)

    def forward(signum, _frame):  # the launch stops this process; ros2 bag then closes the bag itself
        recorder.send_signal(signum)

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, forward)
    write_info_when_created(out, text, alive=lambda: recorder.poll() is None)
    sys.exit(recorder.wait())


if __name__ == '__main__':
    main()
