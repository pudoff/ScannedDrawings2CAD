"""One unchanged OCR reread of a source-resolution isolated glyph rectangle."""
from pathlib import Path
import math
import cv2
import numpy as np
from .native_sheet_source_v1 import prepare,NativePage
from .native_resolution_probe_v1 import registration,transform
from .demo_input_v1 import _orientation_matrix
from .residual_text_publication_v1 import literal,shape_veto
from .grid_role_revision_v1 import sha
from .pipeline import write_json

POLICY=dict(version='source-text-reread/1.0',maximum_crop_pixels=4000000,maximum_side=2000,
    additional_source_halo_px=1,resize_applied=False,morphology_applied=False,
    source_queries_per_proposal=1,confidence_filtering=False,case_correction=False)


class NativeRereader:
    def __init__(self,source,folder,expected_sha,packet,adaptation,preprocessing,engine):
        binding=registration(adaptation,preprocessing,packet['summary'],
            _orientation_matrix(adaptation['exif_orientation'],*adaptation['original_size_px']))
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=False)
        metadata=prepare(source,self.folder/'native-source')
        if metadata['source']['sha256']!=expected_sha or len(metadata['pages'])!=1:
            raise ValueError('Pinned single original page required')
        self.page=NativePage(metadata['pages'][0]);self.engine=engine;self.source_sha=expected_sha
        self.working_sha=sha(packet['gray']);self.queries=[]
        self.matrix=np.asarray(binding['working_to_oriented']);self.metadata=metadata

    def __call__(self,line,box,working_sha):
        if working_sha!=self.working_sha:raise ValueError('Native reread belongs to another working frame')
        evidence=dict(ocr_line_id=line['id'],working_source_sha256=working_sha,source_sha256=self.source_sha,
            native_source_integrity_validated=True,confirmed=False,raw=None,policy=POLICY)
        l,t,r,b=box
        p=transform([[l,t],[r-1,t],[r-1,b-1],[l,b-1]],self.matrix)
        low=np.floor(p.min(0)).astype(int)-1;high=np.ceil(p.max(0)).astype(int)+2
        w,h=map(int,high-low)
        evidence.update(source_box=[*map(int,low),*map(int,high)])
        if ((low<0).any() or high[0]>self.page.width or high[1]>self.page.height
                or min(w,h)<=0 or w*h>POLICY['maximum_crop_pixels'] or max(w,h)>POLICY['maximum_side']):
            evidence['reason']='native_crop_boundary_or_budget'
            self.queries.append(evidence);return evidence
        gray=self.page.crop(evidence['source_box']);evidence['native_gray_sha256']=sha(gray)
        _,raw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
        count,labels,stats,_=cv2.connectedComponentsWithStats(raw,connectivity=8)
        components=[]
        for identity in range(1,count):
            x,y,cw,ch,area=map(int,stats[identity])
            if x==0 or y==0 or x+cw==w or y+ch==h:
                evidence['reason']='native_component_boundary_censored';self.queries.append(evidence);return evidence
            yy,xx=np.nonzero(labels[y:y+ch,x:x+cw]==identity)
            components.append(np.c_[xx+x,yy+y].astype(float))
        direction=self.matrix[:2,:2]@(np.asarray(line['polygon_px'][1])-line['polygon_px'][0])
        veto=shape_veto(components,direction) if components else 'no_native_foreground'
        if veto:
            evidence['reason']='native_'+veto;self.queries.append(evidence);return evidence
        readings=self.engine.recognize(np.repeat(gray[:,:,None],3,axis=2))
        if sha(gray)!=evidence['native_gray_sha256']:raise ValueError('OCR changed native input')
        evidence['readings']=readings
        if len(readings)!=1:
            evidence['reason']='native_reading_not_single'
        else:
            evidence['raw']=readings[0]['raw'];evidence['confirmed']=literal(evidence['raw'])==literal(line['raw'])
            evidence['reason']='same_literal_original_reading' if evidence['confirmed'] else 'native_literal_disagreement'
        self.queries.append(evidence)
        return evidence

    def close(self):
        self.page.close()
        write_json(self.folder/'native-queries.json',dict(policy=POLICY,source_sha256=self.source_sha,
            working_source_sha256=self.working_sha,engine=self.engine.provenance,queries=self.queries,
            resize_applied=False,reference_text_used_in_inference=False))
