"""Prepare only inventoried V36 source/models for a Linux build, without moving files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

INDEX_SHA='b02842ff61f2d28c155159c89fc998ebb71bd905213fe0ff4ab51b89a4055767'
ARCHIVE_SHA='7e9e1027a3698986f67117714a6960f7bc81d78dcf7a8e48fde1f9cee9adb938'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def prepare(source,output,archive=None):
    source,output=source.resolve(),output.resolve()
    checkout_source=source
    if output.exists():raise ValueError('Use a new empty context path; existing files are never deleted')
    index_path=source/'runtime/compact/index.json'
    output.mkdir(parents=True)
    if not index_path.is_file() or sha(index_path)!=INDEX_SHA:
        # A Git checkout carries a source-selection recipe, not the installed
        # package index. Its stdlib-only official builder runs on Linux too.
        selected=output/'source-selection'
        subprocess.run([sys.executable,'-I','-S','-B',str(source/'scripts/build_unified_service_v1.py'),
                        '--output',str(selected)],cwd=source,check=True)
        source=selected
        index_path=source/'runtime/compact/index.json'
    if sha(index_path)!=INDEX_SHA:raise ValueError('Requires exact M6-selected Windows V36/C12 v2 source index')
    index=json.loads(index_path.read_text('utf8'))
    if archive and sha(archive)!=ARCHIVE_SHA:raise ValueError('Runtime archive SHA differs')
    package=ZipFile(archive) if archive else None
    payload=output/'payload'
    try:
        for row in index['files']:
            if row['kind']=='environment' and not row['path'].startswith('artifacts/models/'):continue
            name=row['path'];relative=Path(name)
            if relative.is_absolute() or any(p in ('','..') for p in relative.parts):raise ValueError('Unsafe inventory path')
            origin=source/relative
            if origin.is_symlink():raise ValueError('Source links are not allowed')
            if origin.is_file():data=origin.read_bytes()
            elif package and name.startswith('artifacts/models/'):
                data=package.read(name)
            else:raise FileNotFoundError('Required source/model is absent: '+name)
            if len(data)!=row['size_bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:
                raise ValueError('Source/model SHA differs: '+name)
            target=payload/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        for name in ('runtime/compact/index.json','src/cad_recovery/compact_trust_v1.py','unified-runtime-distribution.json'):
            shutil.copyfile(source/name,payload/name)
        lock=Path(__file__).parent.parent/'requirements.runtime.lock'
        if not lock.is_file():lock=checkout_source/'requirements.runtime.lock'
        shutil.copyfile(lock,payload/'requirements.runtime.lock')
        destination=payload/'docker';destination.mkdir(parents=True,exist_ok=True)
        for name in ('linux_prepare_v1.py','unified_linux_service_v1.py'):
            shutil.copyfile(Path(__file__).parent/name,destination/name)
        shutil.copyfile(Path(__file__).parent/'Dockerfile.unified-linux-v1',output/'Dockerfile')
        (output/'.dockerignore').write_text('**\n!payload/\n!payload/**\n!Dockerfile\n',encoding='utf8')
    finally:
        if package:package.close()
    print('Prepared context:',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--runtime-archive',type=Path)
    args=parser.parse_args();prepare(args.source,args.output,args.runtime_archive)
