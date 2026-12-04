"""Shared complete interval packet contract for versioned role receivers.

65535 is the largest one-based owner representable by the retained uint16 maps;
zero remains unassigned. Source-point/raster resource limits are independent.
"""
import numpy as np
from .continued_interval_support_v1 import checkpoint

MAX_INTERVALS=65535
MAX_POINTS=2000000


def validate_intervals(intervals,shape):
    if len(intervals)>MAX_INTERVALS:raise ValueError('interval_owner_index_capacity')
    if len({i['id'] for i in intervals})!=len(intervals):raise ValueError('Duplicate source interval IDs')
    points=0
    for item in intervals:
        checkpoint('receiver_packet_validation')
        p=np.asarray(item['points_px'],float);points+=len(p)
        if points>MAX_POINTS:raise ValueError('receiver_source_point_budget')
        if p.ndim!=2 or p.shape[1]!=2 or not len(p) or not np.isfinite(p).all():
            raise ValueError('Finite nonempty source interval required')
        span=item['source_index_interval']
        if (len(span)!=2 or any(type(v) is not int for v in span) or span[0]<0
                or span[1]<span[0] or span[1]-span[0]+1!=len(p)):
            raise ValueError('Source-index interval differs from retained points')
        if (p<0).any() or (p[:,0]>shape[1]-1).any() or (p[:,1]>shape[0]-1).any():
            raise ValueError('Source interval outside receiver raster')
        width=item['width_px']
        if not np.isfinite(width) or width<=0:raise ValueError('Finite positive source width required')
    return dict(intervals=len(intervals),source_points=points,owner_dtype='uint16',unassigned_owner=0)


def validate_packet(previous,gray):
    if gray.ndim!=2 or gray.dtype!=np.uint8 or not 0<gray.size<=4194304:
        raise ValueError('Bounded aligned receiver raster required')
    value=validate_intervals(previous['proposals'],gray.shape)
    ids={i['id'] for i in previous['proposals']}
    tracks=previous['tracks']
    if len({t['id'] for t in tracks})!=len(tracks):raise ValueError('Duplicate track IDs')
    for track in tracks:
        if not set(track['interval_ids'])<=ids:raise ValueError('Foreign track interval reference')
    bounds=previous['boundaries']['boundaries']
    if len(bounds)>512:raise ValueError('Boundary receiver capacity')
    for boundary in bounds:
        if not set(boundary['owners'])<=ids:raise ValueError('Foreign boundary owner')
    return {**value,'tracks':len(tracks),'boundaries':len(bounds)}
