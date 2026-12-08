"""Bounded digital-edge feasibility shared by the source ruling proof."""
import numpy as np

POLICY = {'version': 'native-frame/1.0', 'maximum_sides': 96, 'maximum_columns': 4096,
          'maximum_cross_section_pixels': 256, 'maximum_source_samples': 4000000,
          'minimum_sections': 24, 'maximum_polygon_vertices': 8192,
          'production_admitted': False, 'native_prediction_transfer': False}


def clip_polygon(polygon, normal, bound):
    output = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        da, db = float(a @ normal-bound), float(b @ normal-bound)
        if da <= 0: output.append(a)
        if (da <= 0) != (db <= 0): output.append(a+(b-a)*(da/(da-db)))
    return np.asarray(output, float).reshape(-1, 2)


def digital_edge(x, y, all_x):
    """Solve y=floor(m*x+b) on source observations, without target labels."""
    origin = float(x.mean()); scale = max(1., float(np.ptp(x))/2)
    t = (x-origin)/scale; m, b = np.polyfit(t, y, 1)
    polygon = np.array([[-2., -2.], [2., -2.], [2., 2.], [-2., 2.]])
    # Interleave observations across the segment so early constraints span it.
    order = np.r_[np.arange(0, len(x), 2), np.arange(1, len(x), 2)]
    for i in order:
        low = float(y[i]-(m*t[i]+b)); n = np.array([t[i], 1.])
        polygon = clip_polygon(polygon, -n, -low-1e-7)
        if not len(polygon): return None
        polygon = clip_polygon(polygon, n, low+1-1e-7)
        if not len(polygon) or len(polygon) > POLICY['maximum_polygon_vertices']: return None
    tt = (all_x-origin)/scale
    predictions = (m*tt+b)[:, None]+tt[:, None]*polygon[:, 0]+polygon[:, 1]
    midpoint = polygon.mean(0)
    mid = np.floor(m*tt+b+midpoint[0]*tt+midpoint[1]+1e-9).astype(int)
    lo = np.floor(predictions.min(1)+1e-9).astype(int); hi = np.floor(predictions.max(1)+1e-9).astype(int)
    return {'mid': mid, 'minimum': lo, 'maximum': hi, 'vertices': len(polygon),
            'models': polygon+np.array([m, b]), 'origin': origin, 'scale': scale,
            'source_points': len(x), 'source_fit_exact': bool(np.array_equal(np.floor(m*t+b+midpoint[0]*t+midpoint[1]+1e-9).astype(int), y))}


def couple_edges(top, bottom, x, lo, hi, all_x):
    """Both edges of one straight stroke must admit the same slope."""
    lower = max(top['models'][:, 0].min(), bottom['models'][:, 0].min())
    upper = min(top['models'][:, 0].max(), bottom['models'][:, 0].max())
    if lower > upper: return None
    slope = (lower+upper)/2; output = []
    for edge, observed in ((top, lo), (bottom, hi)):
        p = clip_polygon(edge['models'], np.array([-1., 0.]), -lower)
        if not len(p): return None
        p = clip_polygon(p, np.array([1., 0.]), upper)
        if not len(p): return None
        intercepts = []
        for a, b in zip(p, np.roll(p, -1, axis=0)):
            if abs(a[0]-slope) < 1e-12: intercepts.append(a[1])
            if (a[0]-slope)*(b[0]-slope) < 0: intercepts.append(a[1]+(b[1]-a[1])*(slope-a[0])/(b[0]-a[0]))
        if not intercepts: return None
        intercept = (min(intercepts)+max(intercepts))/2
        t = (all_x-edge['origin'])/edge['scale']; values = t[:, None]*p[:, 0]+p[:, 1]
        observed_t = (x-edge['origin'])/edge['scale']
        exact = np.array_equal(np.floor(slope*observed_t+intercept+1e-9).astype(int), observed)
        output.append({'mid': np.floor(slope*t+intercept+1e-9).astype(int),
                       'minimum': np.floor(values.min(1)+1e-9).astype(int), 'maximum': np.floor(values.max(1)+1e-9).astype(int),
                       'vertices': len(p), 'source_fit_exact': bool(exact)})
    return output


