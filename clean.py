"""Remove generated data products from data/ subdirectories.

Each category clears the contents of one directory listed in configs.py.
The directories themselves are preserved so downstream
os.makedirs(..., exist_ok=True) calls still work.

Subdirectories inside a category are left alone; only top-level files are
removed.
"""

import argparse
import os
import sys

from configs import (
    RESULTS_DIR,
    FIGURES_DIR,
    PLOTS_DIR,
    TESTS_PLOTS_DIR,
    TESTS_VIDEOS_DIR,
)


CATEGORIES = {
    'results':      RESULTS_DIR,
    'figures':      FIGURES_DIR,
    'plots':        PLOTS_DIR,
    'tests-plots':  TESTS_PLOTS_DIR,
    'tests-videos': TESTS_VIDEOS_DIR,
}


def list_files(directory):
    """Absolute paths of regular files directly inside directory.

    Skips .gitkeep sentinels so the directory remains tracked after a clean.
    """
    if not os.path.isdir(directory):
        return []
    return [
        os.path.join(directory, name)
        for name in os.listdir(directory)
        if name != '.gitkeep' and os.path.isfile(os.path.join(directory, name))
    ]


def format_bytes(n):
    """Human-readable byte count."""
    size = float(n)
    for unit in ('B', 'KB', 'MB', 'GB'):
        if size < 1024:
            return f'{size:.1f} {unit}'
        size /= 1024
    return f'{size:.1f} TB'


def summarize(files):
    return len(files), sum(os.path.getsize(f) for f in files)


def clean_directory(directory, dry_run=False):
    """Remove top-level files in directory. Returns (n_files, total_bytes)."""
    files = list_files(directory)
    n, size = summarize(files)
    if not dry_run:
        for f in files:
            os.remove(f)
    return n, size


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description='Remove generated data products from data/ subdirectories.'
    )
    parser.add_argument(
        '--all', action='store_true',
        help='clean every category (equivalent to passing every --<category> flag)',
    )
    for cat, path in CATEGORIES.items():
        parser.add_argument(
            f'--{cat}', action='store_true', help=f'clean {path}',
        )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='list files that would be removed but do not delete',
    )
    parser.add_argument(
        '--yes', action='store_true', help='skip confirmation prompt',
    )
    return parser.parse_args(argv)


def _selected_categories(args):
    if args.all:
        return list(CATEGORIES)
    return [cat for cat in CATEGORIES if getattr(args, cat.replace('-', '_'))]


def main(argv=None):
    args = _parse_args(argv)
    cats = _selected_categories(args)

    if not cats:
        print('No categories selected. Pass --all or one or more --<category>.')
        print('Available categories:', ', '.join(CATEGORIES))
        return 1

    # Build pre-action summary
    plan = [
        (cat, CATEGORIES[cat], summarize(list_files(CATEGORIES[cat])))
        for cat in cats
    ]
    print('Categories to clean:')
    for cat, path, (n, size) in plan:
        print(f'  {cat:13s} {path:28s} {n:5d} files  {format_bytes(size)}')

    if args.dry_run:
        print('Dry run; no files removed.')
        return 0

    if not args.yes:
        ans = input('Proceed? [y/N] ').strip().lower()
        if ans not in ('y', 'yes'):
            print('Aborted.')
            return 1

    # Delete and report
    for cat, path, _ in plan:
        n, size = clean_directory(path)
        print(f'Cleaned {path} ({n} files, {format_bytes(size)})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
