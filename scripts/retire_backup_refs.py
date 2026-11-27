"""Retire the audited backup branches or the merged v1/v2 archives."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

from archive_endophalon import git, remote_refs, tag_matches
from verify_backup_consolidation import verify_files

NAMES = (
    'agent/add-ipad-lab', 'claude/eloquent-volta-ylkb47', 'endophalon',
    'endophalon-plus', 'endophalon-pro', 'endophalon2', 'endophalon2-pro',
    'endophalon2-promax', 'master',
)
PREFIX = 'backup/2026-10-31/'
AUDIT = 'docs/integration/backup-consolidation-2026-11-01.json'
GENERATION_ARCHIVES = {
    'archive/endophalon-v1': '4e013dae07ccb05875ed513f4a6e12a3162e6fa3',
    'archive/endophalon-v2': 'fd0276f43495c80e5b6a35acbdcf813c6ef35ff7',
}


def validate(root, audit, branches, refs):
    if not audit['document_archive']['round_trip_sha256_verified']:
        raise RuntimeError('Document archive upload has not been verified')
    if refs.get('refs/heads/master') != git(root, 'rev-parse', 'HEAD'):
        raise RuntimeError('Main changed; inspect the current head before retrying')
    for name, sha in branches.items():
        if re.fullmatch(r'[0-9a-f]{40}', sha) is None:
            raise RuntimeError('Invalid original-head record')
        current = refs.get(f'refs/heads/{name}')
        if current is not None and current != sha:
            raise RuntimeError(f'Backup changed: {name}')
        tag = refs.get(f'refs/tags/{name}')
        if tag is not None and not tag_matches(root, tag, sha):
            raise RuntimeError(f'Conflicting preservation tag: {name}')
        if current is None and not tag_matches(root, tag, sha):
            raise RuntimeError(f'Backup and verified tag both absent: {name}')
        git(root, 'merge-base', '--is-ancestor', sha, 'HEAD')
    verify_files(git(root, 'ls-tree', '-r', 'HEAD'), audit['required_master_files'])


def finalize(root: Path, *, apply: bool = False, generation_archives: bool = False):
    audit = json.loads((root / AUDIT).read_text())
    if generation_archives:
        branches = GENERATION_ARCHIVES
    else:
        branches = {b['branch']: b['commit'] for b in audit['branches']}
        if set(branches) != {PREFIX + name for name in NAMES} or any(
            b['branch'] != b['preservation_tag'] for b in audit['branches']
        ):
            raise RuntimeError('Audit must name exactly the nine authorized backup branches and tags')
    refs = remote_refs(root)
    validate(root, audit, branches, refs)
    targets = {f'refs/heads/{name}': sha for name, sha in branches.items()}
    kept = {ref: sha for ref, sha in refs.items()
            if ref.startswith('refs/heads/') and ref not in targets}
    print('Verified original heads, reproduction files and Drive preservation record.', flush=True)
    if not apply:
        print(f'Preview only: {len(targets)} authorized refs; no remote changes.')
        return
    missing = [f'{sha}:refs/tags/{name}' for name, sha in branches.items()
               if f'refs/tags/{name}' not in refs]
    if missing:
        git(root, 'push', '--atomic', 'origin', *missing)
    refs = remote_refs(root)
    validate(root, audit, branches, refs)
    for name, sha in branches.items():
        if not tag_matches(root, refs.get(f'refs/tags/{name}'), sha):
            raise RuntimeError('Original-head tag verification failed')
    deletions = {ref: sha for ref, sha in targets.items() if ref in refs}
    if deletions:
        # Validate server-advertised old object IDs, closing the read/push race.
        with tempfile.TemporaryDirectory(prefix='backup-retirement-guard-') as tmp:
            hook = Path(tmp) / 'pre-push'
            hook.write_text(
                '#!/usr/bin/env python3\nimport sys\n'
                f'expected={deletions!r}\nseen=set()\n'
                'for line in sys.stdin:\n'
                '    local_ref,local_oid,remote_ref,remote_oid=line.split()\n'
                '    if local_ref!="(delete)" or set(local_oid)!={"0"} or expected.get(remote_ref)!=remote_oid:\n'
                '        sys.exit("Ref changed or outside backup allowlist: "+remote_ref)\n'
                '    seen.add(remote_ref)\n'
                'if seen!=set(expected):\n'
                '    sys.exit("Incomplete deletion transaction")\n'
            )
            hook.chmod(0o755)
            git(root, '-c', f'core.hooksPath={tmp}', 'push', '--atomic', 'origin',
                *(f':{ref}' for ref in deletions))
    refs = remote_refs(root)
    for ref in targets:
        if ref in refs:
            raise RuntimeError(f'Backup still present: {ref}')
    for ref, sha in kept.items():
        if refs.get(ref) != sha:
            raise RuntimeError(f'Retained branch changed concurrently: {ref}')
    for name, sha in branches.items():
        if not tag_matches(root, refs.get(f'refs/tags/{name}'), sha):
            raise RuntimeError('Final preservation tag verification failed')
    print(f'COMPLETE: {len(targets)} branches absent; preservation tags verified.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--generation-archives', action='store_true')
    args = parser.parse_args()
    finalize(Path(__file__).resolve().parents[1], apply=args.apply, generation_archives=args.generation_archives)


if __name__ == '__main__':
    main()
