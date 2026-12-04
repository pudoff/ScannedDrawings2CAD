"""Deduplicate historical drawing pairs and prepare a review catalog."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import tempfile

from ezdxf import DXFError, readfile

from cad_recovery.cad_editor_learning_v1 import CURVES, ROLES
from cad_recovery.dataset_content_v1 import compare_pair
from cad_recovery.dataset_layout_v1 import DEPENDENCIES, SPLITS, audit_layout, encoded, scan_dataset


def layout():
    folders = (
        ('train_png', 'train', 'clear_sum_dataset/vse_png', 'clear_sum_dataset/vse_dxf', '.png'),
        ('train_pdf', 'train', 'pairs_pdf-dxf/pdf', 'pairs_pdf-dxf/dxf', '.pdf'),
        ('validation', 'validation', 'valid_png', 'valid_dxf', '.png'),
        ('test', 'test', 'test_png', 'test_dxf', '.png'),
    )
    return dict(schema_version='dataset-layout/1.0', dataset_root='dataset',
                split_authority='explicit_user_directory_assignment', training_eligible=False,
                independent_evaluation=False, dependencies=dict.fromkeys(DEPENDENCIES),
                bundles=[dict(id=name, split=split, input_dir=src, target_dir=dxf,
                              input_extension=ext, target_extension='.dxf')
                         for name, split, src, dxf, ext in folders])


def catalog(inventory):
    audit = audit_layout(inventory, layout(), {'files': []}, {'groups': []},
                         {'assignments': []}, {'exclusions': []})
    files = {row['path']: row for row in audit['files']}
    cross_split = {name for component in audit['cross_split_relationships'] for name in component['paths']}
    ambiguous = {files[name]['sha256'] for row in audit['ambiguous']
                 for name in row['input'] + row['target']}
    by_dxf, by_raster = defaultdict(list), defaultdict(set)
    for pair in audit['candidate_pairs']:
        source, = pair['input']
        target, = pair['target']
        source_sha, target_sha = files[source]['sha256'], files[target]['sha256']
        by_dxf[target_sha].append(dict(input=source, target=target, input_sha256=source_sha,
                                       declared_split=pair['declared_split'], bundle=pair['bundle']))
        by_raster[source_sha].add(target_sha)

    groups = []
    for target_sha, pairs in sorted(by_dxf.items()):
        pairs.sort(key=lambda row: (row['bundle'] == 'train_pdf', row['input']))
        blocked = any(row['input'] in cross_split or row['target'] in cross_split for row in pairs)
        incompatible = target_sha in ambiguous or any(
            row['input_sha256'] in ambiguous or len(by_raster[row['input_sha256']]) > 1 for row in pairs)
        status = 'cross_split' if blocked else 'ambiguous' if incompatible else 'awaiting_label_review'
        groups.append(dict(target_sha256=target_sha, status=status, canonical=pairs[0] if not (blocked or incompatible) else None,
                           members=pairs, training_eligible=False))
    duplicates = [d for d in audit['exact_duplicates'] if all(files[p]['role'] == 'target' for p in d['paths'])]
    stats = dict(source_files=len(inventory['files']), filename_pairs=sum(map(len, by_dxf.values())),
                 dxf_groups=len(groups), duplicate_dxf_groups=len(duplicates),
                 duplicate_dxf_groups_across_folders=sum(len({Path(p).parent for p in d['paths']}) > 1 for d in duplicates),
                 duplicate_dxf_groups_across_splits=sum(d['cross_split'] for d in duplicates),
                 groups_by_status=dict(Counter(g['status'] for g in groups)),
                 canonical_pairs_by_split={split: sum(g['canonical']['declared_split'] == split
                                                     for g in groups if g['canonical']) for split in SPLITS},
                 unmatched_groups=len(audit['unmatched']), ambiguous_name_groups=len(audit['ambiguous']))
    return dict(schema_version='cad-editor-historical-catalog/1.0', summary=stats, groups=groups,
                duplicate_targets=duplicates, unmatched=audit['unmatched'], ambiguous=audit['ambiguous'])


def screen(workspace, inventory, groups, count):
    files = {row['path']: row for row in inventory['files']}
    with tempfile.TemporaryDirectory(prefix='.review-', dir=workspace / 'artifacts/.cache') as folder:
        output = Path(folder)
        for split in SPLITS:
            selected = [g for g in groups if g['canonical'] and g['canonical']['declared_split'] == split]
            for group in selected[:count]:
                pair = group['canonical']
                target = workspace / 'dataset' / pair['target']
                result = compare_pair(workspace, pair, output, files, png=Path(pair['input']).suffix.lower() == '.png')
                try:
                    doc = readfile(target)
                    errors = doc.audit().errors
                    native = dict(dxf_status='ok' if not errors else 'audit_error', dxf_audit_errors=len(errors),
                                  modelspace_types=dict(Counter(entity.dxftype() for entity in doc.modelspace())))
                    layers = Counter(entity.dxf.layer for entity in doc.modelspace() if entity.dxftype() in CURVES)
                except (DXFError, OSError, ValueError, RuntimeError) as error:
                    native = dict(dxf_status='read_error', dxf_read_error=str(error))
                    layers = {}
                group['screening'] = dict(alignment_status=result['status'],
                                          alignment_reasons=result.get('comparison', {}).get('reasons', []),
                                          errors=result['errors'], **native, stroke_layers=dict(layers),
                                          strokes_on_editor_role_layers=sum(n for layer, n in layers.items() if layer in ROLES),
                                          role_labels_verified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--screen-per-split', type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.screen_per_split <= 20:
        parser.error('--screen-per-split must be between 0 and 20')
    workspace = args.workspace.resolve()
    inventory = scan_dataset(workspace, layout())
    result = catalog(inventory)
    directory = workspace / 'artifacts/.cache'
    directory.mkdir(parents=True, exist_ok=True)
    if args.screen_per_split:
        screen(workspace, inventory, result['groups'], args.screen_per_split)
    result['summary']['screening'] = dict(Counter(g['screening']['alignment_status']
                                                  for g in result['groups'] if 'screening' in g))
    (directory / 'cad-editor-historical-catalog.json').write_bytes(encoded(result))
    print(encoded(result['summary']).decode('ascii'), end='')


if __name__ == '__main__':
    main()
