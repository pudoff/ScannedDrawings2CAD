"""Bind a losslessly normalized PDF result back to its authoritative source.

Only document provenance changes. Rendered pixels, OCR bindings, DXF and every
per-page coordinate transform remain those of the verified analysis document.
"""
from copy import deepcopy
from pathlib import Path
from .dataset_layout_v1 import digest,read
from .pipeline import write_json
from .search_completeness_v1 import validate


def identity(meta,proof,source):
    value=deepcopy(meta)
    value.update(original_path=str(source),original_name=source.name,sha256=proof['original_sha256'],
        analysis_path=proof['analysis_path'],analysis_sha256=proof['analysis_sha256'])
    if 'source' in value:
        value['source'].update(path=str(source),sha256=proof['original_sha256'],bytes=proof['original_bytes'])
    value['pdf_input_normalization']=proof
    return value


def rebind(output,report,source,proof):
    output=Path(output);source=Path(source).resolve()
    if (digest(source)!=proof['original_sha256'] or report['source_sha256']!=proof['analysis_sha256']
            or digest(Path(proof['analysis_path']))!=proof['analysis_sha256']):
        raise ValueError('PDF source/analysis identity differs')
    if report['page_count']!=proof['page_count'] or len(report['pages'])!=proof['page_count']:
        raise ValueError('Normalized PDF page count differs')
    report['source_sha256']=proof['original_sha256'];report['analysis_source_sha256']=proof['analysis_sha256']
    report['dch_candidate']['original_source_sha256']=proof['original_sha256']
    for key,filename in (('common_input',None),('input_adaptation','input-adaptation.json')):
        if key in report:
            report[key]=identity(report[key],proof,source)
            if filename:write_json(output/filename,report[key])
    if 'input_compatibility' in report:
        report['input_compatibility'].update(source_sha256=proof['original_sha256'],original_name=source.name,
            pdf_input_normalization_sha256=proof['analysis_sha256'])
        write_json(output/'input-compatibility.json',report['input_compatibility'])
    for page in report['pages']:
        prefix=f"page-{page['page_index']+1:03d}"
        graph_path=output/page['artifacts']['graph'];graph=read(graph_path)
        if graph['source']['sha256']!=proof['analysis_sha256']:raise ValueError('Graph source differs from normalized PDF')
        graph['source'].update(path=str(source),sha256=proof['original_sha256'])
        graph.setdefault('provenance',{})['pdf_input_normalization']=proof
        if 'demo_input_adaptation' in graph['provenance']:
            graph['provenance']['demo_input_adaptation']=identity(graph['provenance']['demo_input_adaptation'],proof,source)
        write_json(graph_path,graph)
        coverage=page.get('search_completeness')
        if coverage is not None:
            coverage['source_sha256']=proof['original_sha256'];validate(coverage,report,page)
            write_json(output/page['artifacts']['search_completeness'],coverage)
        page['source_document']=dict(source_sha256=proof['original_sha256'],analysis_sha256=proof['analysis_sha256'],
            page_index=page['page_index'],page_frame_preserved=True)
        write_json(output/(prefix+'-report.json'),page)
    write_json(output/'pdf-input-normalization.json',proof)
    return report
