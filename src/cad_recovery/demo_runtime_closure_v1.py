"""Conservative, purpose-labelled checkout closure; never silently drops guards."""
import ast
from collections import defaultdict
from pathlib import Path
from .dataset_layout_v1 import digest


def relative(root,name):
    if not isinstance(name,str) or not name or '\\' in name or ':' in name:
        raise ValueError('Plain relative path required')
    p=Path(name)
    if p.is_absolute() or any(c in ('','.','..') for c in name.split('/')):raise ValueError('Invalid relative path')
    candidate=root/p
    for ancestor in (candidate,*candidate.parents):
        if ancestor==root:break
        if ancestor.is_symlink() or getattr(ancestor,'is_junction',lambda:False)():raise ValueError('Linked dependency')
    if not candidate.resolve().is_relative_to(root.resolve()):raise ValueError('Dependency outside checkout')
    return candidate


def static_closure(root,roots):
    """Local absolute/relative imports, including cold function branches.

    Static reachability is conservative; it is not proof that a function ran.
    Third-party requirements and dynamic imports are separate evidence.
    """
    selected=set();reasons=defaultdict(set);todo=list(roots)
    while todo:
        name=todo.pop()
        if name in selected:continue
        path=relative(root,name)
        if not path.is_file():raise FileNotFoundError(path)
        selected.add(name)
        if path.suffix!='.py':continue
        tree=ast.parse(path.read_text(encoding='utf-8-sig'));dependencies=set()
        def include(base):
            for p in (base.with_suffix('.py'),base/'__init__.py'):
                if p.is_file() and p.resolve().is_relative_to(root.resolve()):dependencies.add(p.relative_to(root).as_posix())
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                for alias in node.names:
                    for base in (root/'src',root/'scripts'):include(base/alias.name.replace('.','/'))
            elif isinstance(node,ast.ImportFrom):
                if node.level:
                    base=path.parent
                    for _ in range(node.level-1):base=base.parent
                    base=base/(node.module or '').replace('.','/')
                    include(base)
                    for alias in node.names:
                        if alias.name!='*':include(base/alias.name)
                else:
                    for directory in (root/'src',root/'scripts'):
                        base=directory/(node.module or '').replace('.','/');include(base)
                        for alias in node.names:
                            if alias.name!='*':include(base/alias.name)
        for dependency in dependencies:
            reasons[dependency].add(name)
            if dependency not in selected:todo.append(dependency)
        for parent in path.parents:
            if parent in (root,root/'src',root/'scripts'):break
            init=parent/'__init__.py'
            if init.is_file():
                dependency=init.relative_to(root).as_posix()
                if dependency not in selected:todo.append(dependency)
    return selected,{k:sorted(v) for k,v in reasons.items()}


def role(name,observations,*,static=False,guard=False):
    if name.startswith('artifacts/models/') and name.endswith('.onnx'):return 'model'
    if name.startswith('tests/'):return 'historical_integrity_test'
    if name.startswith('artifacts/') and '/deps/' not in name and '/pgsql/' not in name:
        if observations and all(r['purpose']=='integrity_read' for r in observations):return 'historical_integrity_artifact'
        return 'historical_content_contract'
    if static or name.endswith('.py'):return 'python_runtime_or_source_guard'
    if name.startswith('configs/'):return 'configuration'
    if any('assets' in c for c in name.split('/')) or name.endswith(('.js','.css','.html')):return 'web_asset'
    return 'runtime_data'


def record(root,name,purpose,reasons):
    path=relative(root,name)
    if not path.is_file():raise FileNotFoundError(path)
    if name.startswith(('dataset/','ManualChecks/','.git/')):raise ValueError('Customer/history directory is not package input')
    return dict(source=name,destination=name,sha256=digest(path),size_bytes=path.stat().st_size,
        purpose=purpose,reasons=sorted(set(reasons)))


def validate_manifest(root,value):
    names=set();destinations=set()
    for row in value['files']:
        source=row['source'];destination=row['destination']
        if source.casefold() in names or destination.casefold() in destinations:raise ValueError('Repeated source/destination')
        names.add(source.casefold());destinations.add(destination.casefold());relative(root,destination)
        path=relative(root,source)
        if not row['purpose'] or not row['reasons']:raise ValueError('Missing dependency purpose')
        if path.stat().st_size!=row['size_bytes'] or digest(path)!=row['sha256']:raise ValueError('Changed dependency: '+source)
    return len(names)
