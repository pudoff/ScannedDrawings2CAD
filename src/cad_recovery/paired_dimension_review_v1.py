"""Native review-only DIMENSION for validated geometric relation drafts.

Existing visible CAD/ink/text are unchanged. This is not a replacement exporter
or proof of semantic roles, OCR transcription, physical scale or association.
"""
from copy import deepcopy
from pathlib import Path
import shutil
import ezdxf
from ezdxf.lldxf.tagwriter import TagCollector
from .paired_linear_relations_v1 import produce
from .native_dimension_entity_v2 import dimension
from .native_annotation_export_v1 import provenance,snapshot,APPID,STYLE
from .part_admission_v1 import object_sha

LAYER='PAIRED_DIMENSIONS_REVIEW'


def tags(entity):return repr(TagCollector.dxftags(entity))


def preservation(before,after,added):
    old=list(before.modelspace());old_handles={e.dxf.handle for e in old}
    if any(after.entitydb.get(e.dxf.handle) is None or tags(e)!=tags(after.entitydb[e.dxf.handle]) for e in old):
        raise ValueError('Preexisting visible/hidden entity changed')
    extra={e.dxf.handle for e in after.modelspace()}-old_handles
    if extra!=set(added):raise ValueError('Unexpected new modelspace entities')
    for name in ('layers','styles','linetypes','dimstyles','appids'):
        table=getattr(after,name)
        for entity in getattr(before,name):
            if entity.dxf.name not in table or tags(entity)!=tags(table.get(entity.dxf.name)):
                raise ValueError('Existing CAD resource changed: '+name)
    for block in before.blocks:
        if block.name.lower().startswith(('*model_space','*paper_space')):continue
        if block.name not in after.blocks or [tags(e) for e in block]!=[tags(e) for e in after.blocks.get(block.name)]:
            raise ValueError('Existing CAD block changed')
    return dict(preexisting_modelspace_entities_exact=len(old),source_SOLIDs_TEXT_geometry_and_layers_preserved=True)


def export_review(baseline,target,packet,annotations,relations):
    baseline,target=Path(baseline),Path(target)
    if target.exists() or baseline.resolve()==target.resolve():raise FileExistsError(target)
    if object_sha(produce(packet,annotations))!=object_sha(relations):raise ValueError('Relations stale/foreign or modified')
    before=ezdxf.readfile(baseline);doc=ezdxf.readfile(baseline)
    if doc.units!=0 or APPID not in doc.appids or STYLE not in doc.styles:raise ValueError('Existing unitless native annotation baseline required')
    added=[];records=[]
    if relations['relations']:
        if LAYER in doc.layers:raise ValueError('Review layer collision')
        doc.layers.new(LAYER,dxfattribs={'color':6,'lineweight':13,'plot':0}).off()
        if 'DIMENSIONS_DRAFT' not in doc.layers:raise ValueError('Existing annotation layers required')
        for relation in relations['relations']:
            row=deepcopy(relation)
            row.update(typed_source_binding=dict(contract='paired-linear-geometric-gap-draft/1.0',
                relation_sha256=object_sha(relation),producer_sha256=object_sha(relations),
                intentional_extension_gap_not_observed_ink=True,semantic_and_ownership_admission=False))
            entity,record=dimension(doc,row,packet['gray'].shape[0],annotations)
            entity.dxf.layer=LAYER;added.append(entity.dxf.handle)
            # Layer is visibility authority; annotate it separately from the factory record.
            records.append(dict(handle=entity.dxf.handle,type=entity.dxftype(),subtype=entity.dxf.dimtype&7,
                relation_id=relation['id'],computed_measurement_px=record['native_measurement'],
                observed_OCR=record['observed_texts'],snapshot=snapshot(entity),visible=False))
        doc.saveas(target)
    else:shutil.copyfile(baseline,target)
    again=ezdxf.readfile(target);audit=again.audit()
    if audit.errors or audit.fixes:raise ValueError('Review DXF requires repair')
    preserved=preservation(before,again,added)
    for row in records:
        entity=again.entitydb[row['handle']];proof=provenance(entity)
        if snapshot(entity)!=row['snapshot'] or entity.dxftype()!='DIMENSION' or (entity.dxf.dimtype&7)!=row['subtype']:
            raise ValueError('Native dimension roundtrip differs')
        if not again.layers.get(entity.dxf.layer).is_off() or again.layers.get(entity.dxf.layer).dxf.plot:
            raise ValueError('Review-only dimension unexpectedly visible/printed')
        if not entity.dxf.geometry or not list(again.blocks.get(entity.dxf.geometry)):raise ValueError('Native display block missing')
        if proof['CAD_associative_to_contour'] or proof['physical_scale_confirmed']:raise ValueError('False physical/association authority')
    return dict(schema_version='paired-dimension-review/1.0',records=records,preservation=preserved,
        native_review_dimensions=len(records),new_visible_dimensions=0,source_ink_consumed=0,
        raw_OCR_changed=False,audit_errors=0,audit_fixes=0,Web_updated=False,
        review_layer=LAYER,source_semantic_roles_confirmed=False,physical_units_confirmed=False)
