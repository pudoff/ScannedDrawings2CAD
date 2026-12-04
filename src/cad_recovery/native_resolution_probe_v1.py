"""Resolution-only geometry probe with pixel-centre registration, no admission.

No role/ownership or baseline geometry is changed by these observations.
"""
from copy import deepcopy
import math
import numpy as np
import cv2
from skimage.morphology import skeletonize
from .centerline_comparison_v1 import foreground
from .simplification_qa_v1 import source_paths
from .grid_role_revision_v1 import sha
from .cad_object_export_v2 import read_provenance

POLICY=dict(version='native-resolution-probe/1.0',maximum_window_pixels=4000000,
    maximum_side=2000,maximum_windows=32,maximum_total_pixels=16000000,
    selector='non-nested existing CIRCLE bounds; no source name or expected geometry',
    morphology='unchanged local Otsu, CC area >=6, Zhang',
    geometry_only=True,semantic_roles_assigned=False,baseline_changed=False)


def baseline_circles(document,gray,input_to_export):
    matrix=np.asarray(input_to_export,float)
    if matrix.shape!=(3,3) or not np.isfinite(matrix).all() or document.units!=0:
        raise ValueError('Working-pixel native DXF binding required')
    linear=matrix[:2,:2]
    scales=np.linalg.svd(linear,compute_uv=False)
    if not np.allclose(scales,1,rtol=0,atol=1e-10):raise ValueError('Unscaled pixel CAD required')
    objects=[];source_sha=sha(gray)
    for entity in document.modelspace().query('CIRCLE'):
        if not entity.has_xdata('CADRECOVERY_OBJECT'):continue
        proof=read_provenance(entity)
        if proof['source_sha256']!=source_sha or proof['kind']!='circle':raise ValueError('Stale native source binding')
        if abs(entity.dxf.center.z)>1e-10 or not np.allclose(entity.dxf.extrusion,[0,0,1],rtol=0,atol=1e-10):
            raise ValueError('Planar native CIRCLE required')
        center=transform([list(entity.dxf.center)[:2]],np.linalg.inv(matrix))[0]
        objects.append(dict(id=proof['object_id'],kind='circle',center_px=center.tolist(),radius_px=entity.dxf.radius))
    return dict(objects=objects)


def transform(points,matrix):
    p=np.asarray(points,float);m=np.asarray(matrix,float)
    if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all() or m.shape!=(3,3) or not np.isfinite(m).all():
        raise ValueError('Finite pixel-centre transform required')
    q=np.c_[p,np.ones(len(p))]@m.T
    if not np.allclose(q[:,2],1,rtol=0,atol=1e-12):raise ValueError('Affine registration required')
    return q[:,:2]


def registration(adaptation,preprocessing,cv_summary,oriented_matrix):
    if not adaptation.get('source_integrity_validated') or not adaptation.get('native_windows_available'):
        raise ValueError('Verified native source required')
    if (preprocessing['input_size_px']!=adaptation['analysis_size_px']
            or preprocessing['processed_size_px']!=cv_summary['input_size_px']):
        raise ValueError('Native preprocessing frame differs')
    source_to_working=(np.asarray(cv_summary['input_to_working'])
        @np.asarray(preprocessing['transforms']['input_to_processed'])
        @np.asarray(adaptation['source_pixel_to_analysis_px']))
    oriented_to_working=source_to_working@np.linalg.inv(np.asarray(oriented_matrix,float))
    if not np.allclose(oriented_to_working[2],[0,0,1],rtol=0,atol=1e-12):raise ValueError('Affine mapping required')
    # This version isolates resolution; rotated/perspective crops need their own experiment.
    if (np.max(np.abs(oriented_to_working[:2,:2]-np.diag(np.diag(oriented_to_working[:2,:2]))))>1e-10
            or np.any(np.diag(oriented_to_working[:2,:2])<=0)):
        raise ValueError('Positive axis-aligned native registration required')
    width,height=adaptation['oriented_size_px'];corners=np.array([[0,0],[width-1,0],[0,height-1],[width-1,height-1]])
    restored=transform(transform(corners,oriented_to_working),np.linalg.inv(oriented_to_working))
    error=float(np.max(np.abs(corners-restored)))
    if error>1e-8:raise ValueError('Native coordinate roundtrip failed')
    return dict(oriented_to_working=oriented_to_working.tolist(),working_to_oriented=np.linalg.inv(oriented_to_working).tolist(),
        source_sha256=adaptation['sha256'],oriented_size_px=[width,height],roundtrip_max_px=error,
        physical_geometry_approved=False)


def select(assembly,binding,working_shape):
    width,height=binding['oriented_size_px'];inverse=np.asarray(binding['working_to_oriented'])
    circles=sorted((o for o in assembly['objects'] if o['kind']=='circle'),key=lambda o:(-o['radius_px'],o['id']))
    selected=[];deferred=[];area=0
    for circle in circles:
        center=np.asarray(circle['center_px']);radius=float(circle['radius_px'])
        if not math.isfinite(radius) or radius<=0 or not np.isfinite(center).all():raise ValueError('Invalid source CIRCLE')
        if any(np.linalg.norm(center-np.asarray(o['center_px']))+radius<=o['radius_px'] for o in selected):continue
        points=transform(np.array([center-radius,center+radius]),inverse)
        # Half-open bounds cover the same observed centres; one centre halo avoids a crop-edge cut.
        lo=np.maximum(0,np.floor(points.min(0)).astype(int)-1);hi=np.minimum([width,height],np.ceil(points.max(0)).astype(int)+2)
        box=[*map(int,lo),*map(int,hi)];w,h=hi-lo;pixels=int(w*h)
        if (min(w,h)<=0 or max(w,h)>POLICY['maximum_side'] or pixels>POLICY['maximum_window_pixels']
                or area+pixels>POLICY['maximum_total_pixels'] or len(selected)>=POLICY['maximum_windows']):
            deferred.append(dict(id=circle['id'],reason='explicit_native_window_budget',box=box));continue
        mapped=transform(np.array([lo,hi-1]),binding['oriented_to_working'])
        wl,wt=np.maximum(0,np.floor(mapped.min(0)).astype(int));wr,wb=np.minimum(working_shape[::-1],np.ceil(mapped.max(0)).astype(int)+1)
        selected.append(dict(id=circle['id'],center_px=center.tolist(),radius_px=radius,
            source_box=box,working_box=list(map(int,[wl,wt,wr,wb]))));area+=pixels
    return dict(policy=deepcopy(POLICY),regions=selected,deferred=deferred,selection_complete=not deferred,
        native_pixels_selected=area,semantic_accuracy_claimed=False)


def observe(gray):
    if (gray.dtype!=np.uint8 or gray.ndim!=2 or not 0<gray.size<=POLICY['maximum_window_pixels']
            or max(gray.shape)>POLICY['maximum_side']):raise ValueError('Bounded exact grayscale crop required')
    threshold,binary=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    mask=foreground(gray)>0;skeleton=skeletonize(mask,method='zhang')
    paths,topology=source_paths(skeleton.astype(np.uint8)*255,np.eye(3))
    geometry=[dict(id='native-probe/'+p['id'],path_id=p['path_id'],kind='polyline',support_points=p['points_px'],
        points_px=p['points_px'],source_index_interval=[0,len(p['points_px'])-1]) for p in paths]
    return dict(gray=gray,binary=binary,foreground=mask,skeleton=skeleton,geometry=geometry,
        report=dict(threshold=float(threshold),size_px=list(gray.shape[::-1]),gray_sha256=sha(gray),
            foreground_pixels=int(mask.sum()),skeleton_pixels=int(skeleton.sum()),source_paths=len(paths),
            topology=topology,roles_assigned=False))
