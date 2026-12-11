"""Apply the bounded crossing-axis receiver to a fresh independent DXF path."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import cv2
from cad_recovery.cad_axis_crossing_export_v1 import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--page-packet', type=Path, required=True)
    parser.add_argument('--source-dxf', type=Path, required=True)
    parser.add_argument('--output-dxf', type=Path, required=True)
    args = parser.parse_args()
    experimental = args.page_packet/'experimental'
    gray = cv2.imread(str(experimental/'gray.png'), cv2.IMREAD_GRAYSCALE)
    roles = cv2.imread(str(experimental/'roles.png'), cv2.IMREAD_GRAYSCALE)
    if gray is None or roles is None:
        parser.error('page-packet must contain experimental/gray.png and roles.png')
    geometry = json.loads((experimental/'geometry.json').read_text('utf8'))
    heads = json.loads((experimental/'heads.json').read_text('utf8'))
    receipt = export(args.source_dxf, args.output_dxf, gray, roles, geometry, heads)
    print(json.dumps(dict(output=str(args.output_dxf), added_axes=len(receipt['axis_crossing']['accepted']),
                          audit_errors=receipt['audit_errors'], audit_fixes=receipt['audit_fixes']), ensure_ascii=False))


if __name__ == '__main__':
    main()
