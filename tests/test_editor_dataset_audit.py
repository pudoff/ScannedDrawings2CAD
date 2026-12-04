from hashlib import sha256

from scripts.audit_editor_dataset import catalog, layout


def test_historical_catalog_deduplicates_and_checks_both_pair_ends():
    folders = {row['id']: row for row in layout()['bundles']}
    files = []

    def pair(bundle, name, raster, dxf):
        row = folders[bundle]
        for directory, extension, contents in (
            (row['input_dir'], row['input_extension'], raster),
            (row['target_dir'], row['target_extension'], dxf),
        ):
            files.append(dict(path=f'{directory}/{name}{extension}', size_bytes=len(contents),
                              sha256=sha256(contents).hexdigest()))

    pair('train_png', 'same target', b'png view', b'same dxf')
    pair('train_pdf', 'same target', b'pdf view', b'same dxf')
    pair('train_png', 'cross1', b'cross raster', b'train target')
    pair('test', 'cross2', b'cross raster', b'test target')
    pair('validation', 'ambiguous1', b'one scan', b'first interpretation')
    pair('validation', 'ambiguous2', b'one scan', b'second interpretation')
    result = catalog(dict(dataset_root='dataset', files=files))

    assert result['summary']['groups_by_status'] == dict(awaiting_label_review=1, cross_split=2, ambiguous=2)
    assert result['summary']['duplicate_dxf_groups_across_folders'] == 1
    [group] = [row for row in result['groups'] if row['canonical']]
    assert group['canonical']['bundle'] == 'train_png'
    assert len(group['members']) == 2
    assert all(not row['training_eligible'] for row in result['groups'])
