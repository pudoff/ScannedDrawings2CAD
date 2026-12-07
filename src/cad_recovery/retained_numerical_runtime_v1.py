"""Verify and materialize an explicitly retained numerical runtime.

The public library and this numerical child have distinct source roots. No
historical computational checksum is substituted for a changed public module.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat
import time
from uuid import uuid4
import zipfile

from .compact_runtime_v1 import inside,verify_files
from .dataset_layout_v1 import digest,encoded

CONFIG='configs/retained-c12-runtime-v1.json'
CACHE='artifacts/c12'
MAX_BYTES=64*1024**3


def require(value,message):
    if not value:raise ValueError(message)


def _read(path):
    def unique(pairs):
        value={}
        for key,item in pairs:
            if key in value:raise ValueError('Duplicate retained-runtime metadata key')
            value[key]=item
        return value
    return json.loads(Path(path).read_text('utf-8'),object_pairs_hook=unique)


def _root(root):
    path=Path(root).absolute()
    for ancestor in (path,*path.parents):
        require(not ancestor.is_symlink() and not getattr(ancestor,'is_junction',lambda:False)(),'Linked runtime root')
    return path.resolve()


def _sha(value):
    require(isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value),'Invalid retained-runtime checksum')
    return value


def _relative_name(name):
    # Inventory names belong to the inner root, not the public source tree.
    # Filesystem/link checks happen against that actual root during extraction
    # and verification; metadata parsing only validates the lexical namespace.
    require(isinstance(name,str) and bool(name) and '\\' not in name and ':' not in name
        and not Path(name).is_absolute() and all(part not in ('','.','..') for part in name.split('/')),
        'Invalid retained-runtime inventory path')
    return name


def config(root):
    root=_root(root);value=_read(inside(root,CONFIG))
    require(value.get('schema_version')=='retained-numerical-runtime/1.0','Unknown retained-runtime configuration')
    archive=value['archive'];inside(root,archive['path']);_sha(archive['sha256'])
    require(type(archive['size_bytes']) is int and 0<archive['size_bytes']<=MAX_BYTES,'Invalid retained archive size')
    rows=value['files'];names=set();total=0
    require(isinstance(rows,list) and rows,'Empty retained-runtime inventory')
    for row in rows:
        _relative_name(row['path']);_sha(row['sha256'])
        require(row['path'].casefold() not in names,'Duplicate or case-aliased retained-runtime entry')
        names.add(row['path'].casefold())
        require(type(row['size_bytes']) is int and row['size_bytes']>=0,'Invalid retained-runtime file size')
        total+=row['size_bytes']
    require(total==value['unpacked_bytes'] and total<=MAX_BYTES,'Retained-runtime byte scope differs')
    by_name={r['path']:r for r in rows}
    for key in ('index','trust','distribution'):
        ref=value[key];_relative_name(ref['path']);_sha(ref['sha256'])
        require(ref['path'] in by_name and by_name[ref['path']]['sha256']==ref['sha256'],'Retained trust entry not indexed')
    for name,binding in value['bindings'].items():
        body={k:v for k,v in binding.items() if k!='sha256'}
        require(hashlib.sha256(encoded(body)).hexdigest()==binding['sha256'],'Retained binding digest differs: '+name)
    require(set(value['bindings'])=={'c12','default','compact'},'Required retained bindings absent')
    require(value['bindings']['default']['numerical_base_profile_sha256']==value['bindings']['c12']['sha256'] and
        value['bindings']['compact']['numerical_base_profile_sha256']==value['bindings']['c12']['sha256'] and
        value['bindings']['compact']['selected_default_profile_sha256']==value['bindings']['default']['sha256'],'Retained numerical ancestry differs')
    return value


def _verify(base,value,*,full):
    base=_root(base)
    for key in ('index','trust','distribution'):
        ref=value[key];require(digest(inside(base,ref['path']))==ref['sha256'],'Retained runtime trust differs: '+key)
    index=_read(inside(base,value['index']['path']));distribution=_read(inside(base,value['distribution']['path']))
    require(distribution['index_sha256']==value['index']['sha256'] and distribution['trust_sha256']==value['trust']['sha256'],'Retained distribution trust differs')
    expected={r['path']:r for r in value['files']};indexed={r['path']:r for r in index['files']}
    require(len(indexed)==len(index['files']),'Duplicate retained inner-index record')
    special={value[k]['path'] for k in ('index','trust','distribution')}
    require(set(expected)==set(indexed)|special,'Retained archive and original index scopes differ')
    for name,row in indexed.items():
        require(expected[name]['sha256']==row['sha256'] and expected[name]['size_bytes']==row['size_bytes'],'Retained original index entry differs')
    count=verify_files(base,index,full=full)
    for name,binding in value['bindings'].items():
        for path,sha in binding['code'].items():
            row=expected.get(path)
            require(row is not None and row['sha256']==sha,'Retained numerical code is not indexed: '+path)
    return dict(schema_version='retained-runtime-verification/1.0',archive_sha256=value['archive']['sha256'],
        original_index_sha256=value['index']['sha256'],files_verified=count,full=full,
        original_C12_sha256=value['bindings']['c12']['sha256'],computational_checksums_substituted=False)


def verify(root,*,full=True):
    root=_root(root);value=config(root);base=inside(root,_cache_name(value))
    require(base.is_dir(),'Retained numerical runtime is not initialized; run the installed preflight')
    return base,_verify(base,value,full=full)


def _cache_name(value):
    # This is only a Windows path-length key. Full hashes remain authoritative.
    return CACHE+'/'+value['archive']['sha256'][:16]


def cache_relative(root):return _cache_name(config(root))


@contextmanager
def _initialization_lock(parent,cancelled):
    path=inside(parent,'initialization.lock')
    with path.open('a+b') as stream:
        if path.stat().st_size==0:stream.write(b'1');stream.flush()
        while True:
            require(not cancelled(),'Retained-runtime initialization cancelled')
            stream.seek(0)
            try:
                if os.name=='nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except OSError as error:
                import errno
                if error.errno not in (errno.EACCES,errno.EAGAIN):raise
                time.sleep(.05)
        try:yield
        finally:
            stream.seek(0)
            if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def prepare(root,*,cancelled=lambda:False):
    """Initialize once, refusing to replace an existing partial/foreign cache."""
    root=_root(root);value=config(root);archive=inside(root,value['archive']['path'])
    require(archive.stat().st_size==value['archive']['size_bytes'] and digest(archive)==value['archive']['sha256'],'Retained archive bytes differ')
    parent=inside(root,CACHE);parent.mkdir(parents=True,exist_ok=True)
    target=inside(root,_cache_name(value))
    with _initialization_lock(parent,cancelled):
        if target.exists():
            require(target.is_dir(),'Foreign retained-runtime cache path')
            return target,_verify(target,value,full=True)
        stage=inside(root,CACHE+'/'+value['archive']['sha256']+'.incomplete-'+uuid4().hex)
        stage.mkdir(exist_ok=False);expected={r['path']:r for r in value['files']}
        with zipfile.ZipFile(archive) as source:
            entries=source.infolist();names=set()
            require(len(entries)==len(expected),'Retained archive entry count differs')
            for entry in entries:
                name=entry.filename;inside(stage,name)
                require(name.casefold() not in names,'Repeated or case-aliased ZIP destination');names.add(name.casefold())
                require(not entry.is_dir() and not entry.flag_bits&1,'Directory or encrypted retained ZIP entry')
                mode=entry.external_attr>>16
                require(stat.S_IFMT(mode) in (0,stat.S_IFREG),'Linked or special retained ZIP entry')
                require(name in expected and entry.file_size==expected[name]['size_bytes'],'Unexpected retained ZIP file or size')
            require({e.filename for e in entries}==set(expected),'Retained ZIP inventory differs')
            for entry in entries:
                require(not cancelled(),'Retained-runtime initialization cancelled')
                destination=inside(stage,entry.filename);destination.parent.mkdir(parents=True,exist_ok=True)
                digestor=hashlib.sha256();length=0
                with source.open(entry) as src,destination.open('xb') as dst:
                    while True:
                        block=src.read(1024*1024)
                        if not block:break
                        length+=len(block);require(length<=entry.file_size,'ZIP stream exceeded declared size')
                        dst.write(block);digestor.update(block)
                row=expected[entry.filename]
                require(length==row['size_bytes'] and digestor.hexdigest()==row['sha256'],'Retained ZIP payload differs')
                if os.name!='nt':destination.chmod((entry.external_attr>>16)&0o777 or 0o644)
        result=_verify(stage,value,full=True)
        require(not target.exists() and stage.resolve().is_relative_to(parent.resolve()) and target.resolve().is_relative_to(parent.resolve()),'Retained cache publication target changed')
        stage.rename(target)
        return target,result


def numerical_binding(root):
    """Verify source before a request is given to the retained C12 child."""
    value=config(root);verify(root,full=False)
    return value['bindings']['c12']


def workspace_artifacts(root):
    """Keep old source-index paths and all new attempts in one verified root."""
    base,_=verify(root,full=False)
    return base/'artifacts'


def workspace_location(root,path):
    """Validate a new service-owned location without touching retained inputs."""
    root=_root(root);value=config(root);base=inside(root,_cache_name(value))
    candidate=Path(path).absolute()
    try:name=candidate.relative_to(base).as_posix()
    except ValueError:raise ValueError('Service storage must be inside the retained workspace') from None
    candidate=inside(base,name)
    parts=Path(name).parts
    require(len(parts)>=2 and parts[0]=='artifacts','Service storage must be below retained artifacts')
    protected={tuple(Path(row['path']).parts[:2]) for row in value['files']
        if row['path'].startswith('artifacts/')}
    require(tuple(parts[:2]) not in protected,'Service storage overlaps retained indexed inputs')
    return candidate


def check_service_scratch_length(storage):
    """Native Windows child startup requires a bounded TEMP directory."""
    storage=Path(storage).absolute()
    prospective=storage/'attempts'/('f'*36)/('f'*36)/'.cache/tmp'
    # Keep room for native temporary filenames too. No alias or external TEMP
    # bypasses the existing whole-attempt filesystem/resource/cleanup scope.
    if os.name=='nt':
        require(len(str(prospective).encode('utf-16-le'))//2<=240,
            'Service installation/storage path is too long for native Windows TEMP; use a shorter new installation path')
    return storage


def service_storage(root,path):
    return check_service_scratch_length(workspace_location(root,path))
