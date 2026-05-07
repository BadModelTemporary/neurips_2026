"""Save or load snapshots of volatile data products.

A snapshot is a directory mirroring the volatile data subdirectories listed
in clean.py (results, figures, plots, tests-plots, tests-videos). Each
category becomes a top-level subdirectory inside the snapshot directory.

save: copies top-level files from each data/ category into the snapshot
directory. Refuses to write into a non-empty snapshot directory unless
--force is passed.

load: copies top-level files from each snapshot category back into the
corresponding data/ directory. Overwrites colliding filenames; does not
delete files in data/ that are not present in the snapshot. Run clean.py
first for a clean restore.

Usage:
    python snapshot.py save <directory> [--force]
    python snapshot.py load <directory>
"""

import argparse
import os
import shutil
import sys

from clean import CATEGORIES, format_bytes, list_files, summarize


def _category_subdir(snapshot_dir, category):
    """Per-category subdirectory inside a snapshot directory."""
    return os.path.join(snapshot_dir, category)


def _copy_files(files, dst):
    """Copy each file in files into dst. Creates dst if missing."""
    os.makedirs(dst, exist_ok=True)
    for f in files:
        shutil.copy2(f, os.path.join(dst, os.path.basename(f)))


def save_snapshot(snapshot_dir, force=False):
    """Copy current data/ volatiles into snapshot_dir/<category>/."""
    if os.path.isdir(snapshot_dir) and os.listdir(snapshot_dir) and not force:
        print(
            f'Refusing to write into non-empty {snapshot_dir}. '
            f'Pass --force to overwrite.'
        )
        return 1
    os.makedirs(snapshot_dir, exist_ok=True)

    # Walk each category and copy its top-level files
    total_files, total_bytes = 0, 0
    for category, src in CATEGORIES.items():
        files = list_files(src)
        if not files:
            print(f'  {category:13s} (empty, skipped)')
            continue
        dst = _category_subdir(snapshot_dir, category)
        _copy_files(files, dst)
        n, size = summarize(files)
        total_files += n
        total_bytes += size
        print(f'  {category:13s} {n:5d} files  {format_bytes(size):>10s}  -> {dst}')

    print(f'Saved {total_files} files ({format_bytes(total_bytes)}) to {snapshot_dir}')
    return 0


def load_snapshot(snapshot_dir):
    """Copy snapshot_dir/<category>/* into the matching data/ directory."""
    if not os.path.isdir(snapshot_dir):
        print(f'No such directory: {snapshot_dir}')
        return 1

    # Walk each category and copy its files into data/
    total_files, total_bytes = 0, 0
    for category, dst in CATEGORIES.items():
        src = _category_subdir(snapshot_dir, category)
        files = list_files(src)
        if not files:
            print(f'  {category:13s} (no snapshot data, skipped)')
            continue
        _copy_files(files, dst)
        n, size = summarize(files)
        total_files += n
        total_bytes += size
        print(f'  {category:13s} {n:5d} files  {format_bytes(size):>10s}  -> {dst}')

    print(f'Loaded {total_files} files ({format_bytes(total_bytes)}) from {snapshot_dir}')
    return 0


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description='Save or load snapshots of volatile data products.'
    )
    sub = parser.add_subparsers(dest='action', required=True)

    save_parser = sub.add_parser(
        'save', help='copy data/ volatiles into a snapshot directory',
    )
    save_parser.add_argument('directory')
    save_parser.add_argument(
        '--force', action='store_true',
        help='overwrite files in a non-empty snapshot directory',
    )

    load_parser = sub.add_parser(
        'load', help='copy snapshot contents back into data/',
    )
    load_parser.add_argument('directory')

    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    if args.action == 'save':
        print(f'Saving snapshot to {args.directory}:')
        return save_snapshot(args.directory, force=args.force)
    if args.action == 'load':
        print(f'Loading snapshot from {args.directory}:')
        return load_snapshot(args.directory)
    return 1


if __name__ == '__main__':
    sys.exit(main())
