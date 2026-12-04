"""Edit the published drawing in its native DXF coordinates."""
import io
import math
import re

import ezdxf
from ezdxf.lldxf import validator
from ezdxf.math import Vec2, Vec3
from ezdxf.path import make_path
from ezdxf.render.mleader import ConnectionSide
from ezdxf.tools.text import plain_mtext

DXF_LIMIT = 16 * 1024**2
ENTITY_LIMIT = 80000
VERTEX_LIMIT = 2000
LINEWEIGHTS = [-1, -2, -3, 0, 5, 9, 13, 15, 18, 20, 25, 30, 35, 40, 50, 53, 60, 70, 80, 90, 100,
               106, 120, 140, 158, 200, 211]
ROLES = {
    'PART_CV': ('Основной контур', 'CONTINUOUS', 35),
    'CAD_THIN': ('Сплошная тонкая', 'CONTINUOUS', 13),
    'CAD_HIDDEN': ('Невидимый контур', 'DASHED', 18),
    'AXES_CV': ('Осевая / центровая', 'CENTER', 13),
    'CAD_CHAIN_THICK': ('Штрихпунктирная утолщённая', 'CENTER', 35),
    'CAD_CHAIN_DOUBLE': ('Штрихпунктирная с двумя точками', 'PHANTOM', 13),
    'CAD_CUTTING': ('Разомкнутая линия сечения', 'CONTINUOUS', 50),
    'CAD_BREAK': ('Волнистая линия обрыва', 'CONTINUOUS', 13),
    'CAD_BREAK_LONG': ('Линия обрыва с изломами', 'CONTINUOUS', 13),
    'DIMENSION_LINES_CV': ('Размерная линия', 'CONTINUOUS', 13),
    'EXTENSION_LINES_CV': ('Выносная линия размера', 'CONTINUOUS', 13),
    'LEADERS_CV': ('Выноска', 'CONTINUOUS', 13),
    'HATCH_STROKES_CV': ('Штриховка', 'CONTINUOUS', 13),
    'FRAME_CV': ('Рамка', 'CONTINUOUS', 35),
    'TITLE_GRID_CV': ('Таблица / основная надпись', 'CONTINUOUS', 13),
    'DIMENSIONS_DRAFT': ('Размеры', 'CONTINUOUS', 13),
    'TEXT_DRAFT': ('Текст', 'CONTINUOUS', 13),
}
LINE_TYPES = {
    'DASHED': ('Штриховая', [12, 8, -4]),
    'CENTER': ('Штрихпунктирная', [26, 16, -4, 2, -4]),
    'PHANTOM': ('Штрихпунктирная с двумя точками', [28, 14, -4, 1, -4, 1, -4]),
    'DOTTED': ('Точечная', [5, 0, -5]),
    'DASHDOT': ('Штрих-точка', [15, 7, -4, 0, -4]),
    'DIVIDE': ('Штрих-две точки', [20, 8, -4, 0, -4, 0, -4]),
    'HIDDEN': ('Короткая штриховая', [8, 5, -3]),
    'BORDER': ('Граница', [24, 8, -4, 8, -2, 0, -2]),
}
for name in ('DASHED', 'DOTTED', 'CENTER', 'PHANTOM', 'DASHDOT', 'DIVIDE', 'HIDDEN', 'BORDER'):
    label, pattern = LINE_TYPES[name]
    LINE_TYPES[name + '2'] = (label + ' ×½', [v*.5 for v in pattern])
    LINE_TYPES[name + 'X2'] = (label + ' ×2', [v*2 for v in pattern])
POINT_FIELDS = {
    'LINE': ('start', 'end'), 'CIRCLE': ('center',), 'ARC': ('center',),
    'ELLIPSE': ('center', 'major_axis'), 'POINT': ('location',),
    'TEXT': ('insert',), 'MTEXT': ('insert',), 'INSERT': ('insert',),
}
NUMBER_FIELDS = {
    'CIRCLE': ('radius',), 'ARC': ('radius', 'start_angle', 'end_angle'),
    'ELLIPSE': ('ratio', 'start_param', 'end_param'), 'TEXT': ('height', 'rotation', 'width'),
    'MTEXT': ('char_height', 'rotation', 'width'), 'INSERT': ('rotation', 'xscale', 'yscale'),
}
CREATE = {'LINE', 'CIRCLE', 'ARC', 'ELLIPSE', 'POINT', 'LWPOLYLINE', 'TEXT', 'MTEXT',
          'SOLID', 'LEADER', 'MULTILEADER', 'DIMENSION', 'HATCH', 'SPLINE'}
DISPLAY_ATTRS = {'layer', 'linetype', 'lineweight'}
COMMON = DISPLAY_ATTRS | {'linetype_scale'}
DIMENSIONS = {'DIMENSION', 'ARC_DIMENSION'}
DIM_SOURCE_APPID = 'CAD_EDITOR_DIM_SOURCE'
TEXT_FONT = 'DejaVuSans.ttf'
OBLIQUE_TEXT_FONT = 'DejaVuSans-Oblique.ttf'
TEXT_STYLE = 'CAD_EDITOR_UNICODE'
WINDOWS_TEXT_FONT = 'l_10646.ttf'
WINDOWS_TEXT_FACE = 'Lucida Sans Unicode'
SERVICE_EXPORT_FONTS = (TEXT_FONT.casefold(), OBLIQUE_TEXT_FONT.casefold(), 'cambria.ttc')


def annotation_style(doc):
    if TEXT_STYLE not in doc.styles:
        doc.styles.new(TEXT_STYLE, dxfattribs={'font': TEXT_FONT})
    return TEXT_STYLE


def supported_text_style(doc, name):
    if name in doc.styles and doc.styles.get(name).dxf.font.lower() not in ('', 'txt', 'txt.shx'):
        return name
    return annotation_style(doc)


def read_dxf(data):
    if len(data) > DXF_LIMIT:
        raise OverflowError('DXF слишком велик для редактора.')
    doc = ezdxf.read(io.StringIO(data.decode('utf-8-sig')))
    if len(doc.modelspace()) > ENTITY_LIMIT:
        raise OverflowError('Превышен предел объектов редактора.')
    return doc


def write_dxf(doc):
    stream = io.StringIO()
    doc.write(stream)
    data = stream.getvalue().encode('utf-8')
    if len(data) > DXF_LIMIT:
        raise OverflowError('Исправленный DXF слишком велик.')
    return data


def dxf_with_bundled_fonts(data):
    doc = read_dxf(data)
    fonts = {TEXT_FONT}
    changed = False
    for style in doc.styles:
        if style.dxf.flags & 1:
            continue
        font = style.dxf.font.casefold()
        if font == 'cambria.ttc':
            style.dxf.font = TEXT_FONT
            style.set_extended_font_data('DejaVu Sans')
            changed = True
        elif font == OBLIQUE_TEXT_FONT.casefold():
            fonts.add(OBLIQUE_TEXT_FONT)
    return write_dxf(doc) if changed else data, sorted(fonts)


def windows_dxf(data):
    """Use a Windows TrueType face in exported service annotations."""
    doc = read_dxf(data)
    names, handles, inclined = set(), set(), set()
    for style in doc.styles:
        font = style.dxf.font.casefold()
        if font not in SERVICE_EXPORT_FONTS or style.dxf.flags & 1:
            continue
        name = style.dxf.name.casefold()
        names.add(name)
        handles.add(style.dxf.handle)
        if font == OBLIQUE_TEXT_FONT.casefold():
            style.dxf.oblique = style.dxf.oblique or 15.
            inclined.add(name)
        style.dxf.font = WINDOWS_TEXT_FONT
        style.set_extended_font_data(WINDOWS_TEXT_FACE)
    if not names:
        return data

    # AutoCAD defines U+2205 as the diameter sign. The Windows face has this glyph.
    def diameter(value):
        return re.sub(r'\\[uU]\+2300', '∅', value.replace('⌀', '∅'))

    for entity in doc.entitydb.values():
        kind = entity.dxftype()
        if kind in ('TEXT', 'ATTRIB', 'ATTDEF', 'MTEXT'):
            name = entity.dxf.style.casefold()
            if name not in names:
                continue
            if kind == 'MTEXT':
                entity.text = diameter(entity.text)
            else:
                entity.dxf.text = diameter(entity.dxf.text)
                if name in inclined and not entity.dxf.oblique:
                    entity.dxf.oblique = doc.styles.get(entity.dxf.style).dxf.oblique
        elif kind in DIMENSIONS:
            style = entity.override()
            if (style.get('dimtxsty', '') or '').casefold() in names:
                entity.dxf.text = diameter(entity.dxf.text)
                post = style.get('dimpost', '')
                if post and diameter(post) != post:
                    style['dimpost'] = diameter(post)
                    style.commit()
        elif kind == 'MULTILEADER':
            content = entity.context.mtext
            if content and (content.style_handle in handles or entity.dxf.text_style_handle in handles):
                content.default_content = diameter(content.default_content)
    return write_dxf(doc)


def xy(value):
    return [float(value[0]), float(value[1])]


def dimension_source(entity):
    if entity.has_xdata(DIM_SOURCE_APPID):
        tags = entity.get_xdata(DIM_SOURCE_APPID)
        if len(tags) == 1 and tags[0].code == 1005:
            return tags[0].value
    return None


def dimension_fields(entity):
    d = entity.dxf
    if entity.dimtype in (0, 1):
        style = entity.override()
        return dict(kind='aligned' if entity.dimtype == 1 else 'linear', a=xy(d.defpoint2), b=xy(d.defpoint3),
                    position=xy(d.defpoint), angle=d.get('angle', 0), text=d.text,
                    factor=style.get('dimlfac', 1.), text_height=style.get('dimtxt', 2.5),
                    arrow_size=style.get('dimasz', 2.5))
    if entity.dimtype in (3, 4):
        style = entity.override()
        result = dict(kind='radius' if entity.dimtype == 4 else 'diameter', a=xy(d.defpoint if entity.dimtype == 4
                    else (d.defpoint + d.defpoint4) / 2), b=xy(d.defpoint4 if entity.dimtype == 4 else d.defpoint),
                    position=xy(d.text_midpoint), text=d.text, factor=style.get('dimlfac', 1.))
        if entity.dimtype == 3 and style.dimstyle_attribs.get('dimtoh'):
            elbow = Vec2(d.text_midpoint)
            for line in entity.virtual_entities():
                if line.dxftype() != 'LINE':
                    continue
                start, end = Vec2(line.dxf.start), Vec2(line.dxf.end)
                if abs(start.y - end.y) < 1e-6 and (start.isclose(elbow) or end.isclose(elbow)):
                    if start.distance(end) > 1e-6:
                        result['shelf_length'] = start.distance(end)
                        break
        return result
    if entity.dimtype in (5, 8):
        return dict(kind='arc_length' if entity.dxftype() == 'ARC_DIMENSION' else 'angular',
                    a=xy(d.defpoint4), b=xy(d.defpoint2), c=xy(d.defpoint3),
                    position=xy(d.defpoint), text=d.text)
    if entity.dimtype == 6:
        return dict(kind='ordinate_x' if d.dimtype & 64 else 'ordinate_y', a=xy(d.defpoint),
                    b=xy(d.defpoint2), position=xy(d.defpoint3), angle=-d.get('horizontal_direction', 0), text=d.text)
    return {}


def fields(entity):
    kind, d = entity.dxftype(), entity.dxf
    result = {key: xy(d.get(key, d.get_default(key))) for key in POINT_FIELDS.get(kind, ())}
    for key in NUMBER_FIELDS.get(kind, ()):
        value = d.get(key, d.get_default(key))
        result[key] = float(0 if value is None else value)
    if kind == 'MTEXT':
        result['rotation'] = entity.get_rotation()
        result['text_layout'] = dict(attachment=d.attachment_point, spacing=d.line_spacing_factor)
    if kind == 'TEXT':
        alignment, anchor, end = entity.get_placement()
        layout = dict(alignment=alignment.name, offset=xy(anchor - d.insert))
        if end is not None:
            layout['baseline'] = xy(end - anchor)
        result['text_layout'] = layout
    if kind in ('TEXT', 'MTEXT'):
        result['text'] = entity.plain_text() if kind == 'MTEXT' else d.text
    elif kind in DIMENSIONS:
        result.update(dimension_fields(entity))
        if result:
            result['source'] = dimension_source(entity)
            if 'text_height' not in result:
                style = entity.override()
                result.update(text_height=style.get('dimtxt', 2.5), arrow_size=style.get('dimasz', 2.5))
    elif kind == 'LWPOLYLINE':
        if len(entity) <= VERTEX_LIMIT:
            result.update(vertices=[list(map(float, p)) for p in entity.get_points('xyseb')], closed=entity.closed)
    elif kind == 'SOLID':
        result['vertices'] = [xy(p) for p in entity.vertices()]
    elif kind == 'LEADER' and len(entity.vertices) <= VERTEX_LIMIT:
        result['vertices'] = [xy(p) for p in entity.vertices]
    elif kind == 'MULTILEADER' and entity.context.mtext is not None:
        context = entity.context
        lines = [line for leader in context.leaders for line in leader.lines]
        if len(lines) == 1 and 1 <= len(lines[0].vertices) <= VERTEX_LIMIT:
            content = context.mtext
            result.update(vertices=[xy(p) for p in lines[0].vertices], insert=xy(content.insert),
                          char_height=context.char_height, rotation=math.degrees(content.rotation),
                          text=plain_mtext(content.default_content))
    elif kind == 'SPLINE' and 3 <= len(entity.fit_points) <= VERTEX_LIMIT:
        result['vertices'] = [xy(p) for p in entity.fit_points]
    elif kind == 'HATCH':
        loops = [getattr(boundary, 'vertices', ()) for boundary in entity.paths]
        if loops and all(len(loop) >= 3 for loop in loops) and sum(map(len, loops)) <= VERTEX_LIMIT:
            if len(loops) == 1 and all(p[2] == 0 for p in loops[0]):
                result['vertices'] = [xy(p) for p in loops[0]]
            else:
                result['boundaries'] = [[list(map(float, p)) for p in loop] for loop in loops]
        result['solid_fill'] = bool(d.solid_fill)
        result['scale'] = d.get('pattern_scale', 1.)
        result['pattern_angle'] = d.get('pattern_angle', 0.)
        result['hatch_layout'] = dict(style=d.hatch_style, flags=[p.path_type_flags for p in entity.paths])
        if not d.solid_fill:
            result['hatch_layout'].update(scale=d.pattern_scale, angle=d.pattern_angle,
                pattern=[[line.angle, xy(line.base_point), xy(line.offset), list(line.dash_length_items)]
                         for line in entity.pattern.lines[:64]] if entity.pattern else [])
    return result


def paths(entity, props, *, depth=0):
    """Preview native entities and block geometry without flattening the saved DXF."""
    kind = entity.dxftype()
    if kind == 'LINE':
        return [dict(points=[props['start'], props['end']])]
    if kind == 'POINT':
        return [dict(points=[props['location']])]
    if kind in ('TEXT', 'MTEXT') and props:
        path = dict(text=props['text'], at=props['insert'], height=props.get('height', props.get('char_height')),
                    angle=props.get('rotation', 0), width=props.get('width', 0), top=kind == 'MTEXT',
                    **props['text_layout'])
        if kind == 'TEXT':
            path['at'] = xy(Vec2(props['insert']) + Vec2(path.pop('offset')))
        return [path]
    if kind == 'SOLID':
        return [dict(points=props['vertices'], closed=True, fill=True)]
    if kind in ('ARC', 'CIRCLE', 'ELLIPSE', 'LWPOLYLINE', 'POLYLINE', 'SPLINE', 'HATCH'):
        try:
            if kind == 'HATCH':
                from ezdxf.path import from_hatch_boundary_path
                draw = []
                for boundary in entity.paths:
                    outline = from_hatch_boundary_path(boundary, entity.ocs(), entity.dxf.elevation.z)
                    for path in outline.sub_paths() if outline.has_sub_paths else (outline,):
                        draw.append(dict(points=[xy(p) for p in path.flattening(.25, segments=8)],
                                         closed=True, flags=boundary.path_type_flags))
                return draw
            return [dict(points=[xy(p) for p in make_path(entity).flattening(.25, segments=8)],
                         closed=bool(kind == 'CIRCLE' or props.get('closed')))]
        except (TypeError, ValueError, ZeroDivisionError, NotImplementedError):
            return []
    if kind in ('INSERT', 'DIMENSION', 'ARC_DIMENSION', 'LEADER', 'MULTILEADER') and depth < 3:
        try:
            return [p for child in entity.virtual_entities() if child.dxftype() != 'POINT'
                    for p in paths(child, fields(child), depth=depth+1)]
        except (TypeError, ValueError, ZeroDivisionError, NotImplementedError):
            return []
    return []


def describe(doc):
    layers = {}
    for layer in doc.layers:
        style = ROLES.get(layer.dxf.name)
        layers[layer.dxf.name] = dict(label=style[0] if style else layer.dxf.name,
            linetype=layer.dxf.linetype.upper(), recommended=style[1] if style else None,
            lineweight=layer.dxf.lineweight, off=layer.is_off() or layer.is_frozen())
    for name, (label, linetype, lineweight) in ROLES.items():
        layers.setdefault(name, dict(label=label, linetype=linetype, recommended=linetype, lineweight=lineweight, off=False))
    line_types = {name: dict(label=label, pattern=pattern[1:]) for name, (label, pattern) in LINE_TYPES.items()}
    for entry in doc.linetypes:
        name = entry.dxf.name.upper()
        line_types.setdefault(name, dict(label=name, pattern=[]))
        if not entry.pattern_tags.is_complex_type():
            line_types[name]['pattern'] = list(entry.simplified_line_pattern())
    line_types.update(BYLAYER=dict(label='По слою', pattern=[]), BYBLOCK=dict(label='По блоку', pattern=[]),
                      CONTINUOUS=dict(label='Сплошная', pattern=[]))
    entities, vertices = [], 0
    for entity in doc.modelspace():
        d = entity.dxf
        props = fields(entity)
        draw = paths(entity, props)
        vertices += sum(len(path.get('points', ())) for path in draw)
        if vertices > 500000:
            raise OverflowError('Превышен предел точек предпросмотра.')
        entities.append(dict(id=d.handle, type=entity.dxftype(), layer=d.layer, linetype=d.linetype.upper(),
                             linetype_scale=d.ltscale if math.isfinite(d.ltscale) and d.ltscale > 0 else 1.,
                             lineweight=d.lineweight, props=props, paths=draw))
    scale = doc.header.get('$LTSCALE', 1.)
    return dict(entities=entities, layers=layers, linetypes=line_types, lineweights=LINEWEIGHTS, units=doc.units,
                linetype_scale=scale if math.isfinite(scale) and scale > 0 else 1.)


def number(value):
    if type(value) not in (float, int) or not -1e8 <= value <= 1e8:
        raise ValueError('В координатах и параметрах нужны конечные числа.')
    return float(value)


def point(value):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError('Укажите координаты X и Y.')
    return tuple(map(number, value))


def points(value, minimum=2, maximum=VERTEX_LIMIT):
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise ValueError('Неверное количество вершин.')
    return [point(p) for p in value]


def text_value(value):
    if not isinstance(value, str) or len(value) > 2000 or any(ord(c) < 32 and c != '\n' or
            0xD800 <= ord(c) <= 0xDFFF for c in value):
        raise ValueError('Неверное значение текста.')
    return value


def mtext(value):
    return text_value(value).replace('\\', '\\\\').replace('{', '\\{').replace('}', '\\}').replace('\n', '\\P')


def positive(value):
    result = number(value)
    if result <= 0:
        raise ValueError('Укажите положительное значение.')
    return result


def ensure_linetype(doc, name):
    if name in LINE_TYPES and name not in doc.linetypes:
        label, pattern = LINE_TYPES[name]
        doc.linetypes.new(name, dxfattribs={'description': label, 'pattern': pattern})
    if name not in ('BYLAYER', 'BYBLOCK') and name not in doc.linetypes:
        raise ValueError('Неизвестный тип линии.')


def common(doc, attrs):
    layer = attrs.get('layer', '0')
    if not isinstance(layer, str) or not 1 <= len(layer) <= 64 or not validator.is_valid_layer_name(layer):
        raise ValueError('Неверное имя слоя.')
    if layer not in doc.layers:
        _, linetype, weight = ROLES.get(layer, ('', 'CONTINUOUS', 25))
        ensure_linetype(doc, linetype)
        doc.layers.new(layer, dxfattribs=dict(linetype=linetype, lineweight=weight))
    linetype = attrs.get('linetype', 'BYLAYER')
    if not isinstance(linetype, str):
        raise ValueError('Неверный тип линии.')
    ensure_linetype(doc, linetype)
    weight = attrs.get('lineweight', -1)
    if type(weight) is not int or weight not in LINEWEIGHTS:
        raise ValueError('Неверная толщина линии.')
    result = {k: v for k, v in dict(layer=layer, linetype=linetype, lineweight=weight).items() if k in attrs}
    if 'linetype_scale' in attrs:
        result['ltscale'] = positive(attrs['linetype_scale'])
    return result


def polyline_vertices(value):
    if not isinstance(value, list) or not 2 <= len(value) <= VERTEX_LIMIT:
        raise ValueError('Полилиния должна содержать от 2 до 2000 вершин.')
    result = []
    for p in value:
        if isinstance(p, list) and len(p) == 5:
            row = tuple(map(number, p))
            if min(row[2:4]) < 0:
                raise ValueError('Ширина полилинии должна быть неотрицательной.')
            result.append(row)
        else:
            result.append((*point(p), 0, 0, 0))
    return result


def hatch_boundaries(value):
    if not isinstance(value, list) or not value:
        raise ValueError('Добавьте хотя бы один контур штриховки.')
    loops = []
    for loop in value:
        if not isinstance(loop, list) or len(loop) < 3:
            raise ValueError('У контура штриховки должно быть не менее трёх вершин.')
        vertices = []
        for p in loop:
            if isinstance(p, list) and len(p) == 3:
                vertices.append(tuple(map(number, p)))
            else:
                vertices.append((*point(p), 0.))
        loops.append(vertices)
    if sum(map(len, loops)) > VERTEX_LIMIT:
        raise ValueError('Превышен предел вершин штриховки.')
    return loops


def dimension_text(value, kind):
    label = text_value(value).replace('\n', ' ')
    if kind == 'radius':
        label = re.sub(r'[RР]\s*(?=<>)', '', label, count=1, flags=re.IGNORECASE)
        return re.sub(r'^\s*(?=\d)', 'R', label)
    if kind == 'diameter':
        label = re.sub(r'(?:[⌀Øø∅]|%%c)\s*(?=<>)', '', label, count=1, flags=re.IGNORECASE)
        return re.sub(r'^\s*(?=\d)', '%%c', label)
    if kind == 'angular':
        label = re.sub(r'<>\s*°', '<>', label, count=1)
        return re.sub(r'^(\s*\d+(?:[.,]\d+)?)\s*$', r'\1°', label)
    if kind == 'arc_length':
        return re.sub(r'^[⌒⏜]\s*', '', label, count=1)
    return label


def add_arc_length_mark(entity):
    block = entity.get_geometry_block()
    text = next(iter(block.query('MTEXT')), None)
    if text is None or not text.plain_text().strip():
        return
    height = text.dxf.char_height
    rotation = text.get_rotation()
    offset = Vec2.from_deg_angle(rotation + 90, height * .6)
    block.add_arc(Vec2(text.dxf.insert) + offset, height * .42, rotation + 35, rotation + 145,
                  dxfattribs={'layer': text.dxf.layer, 'color': text.dxf.color,
                              'lineweight': entity.override().get('dimlwd', -2)})


def render_outside_diameter(renderer):
    """Keep both arrows and the complete diameter with an outside label."""
    first = renderer._add_arrow_1(rotate=True)
    second = renderer._add_arrow_2(rotate=False)
    renderer.add_diameter_dim_line(first, second)
    placement = renderer.measurement.user_location
    near_first = (placement - renderer.center).dot(renderer.dim_line_vec) >= 0
    near = first if near_first else second
    if renderer.measurement.text_outside_horizontal:
        renderer.add_horiz_ext_line_user(near)
    else:
        if not near_first:
            renderer.dim_line_vec = -renderer.dim_line_vec
        renderer.add_radial_ext_line_user(near)
        if not near_first:
            renderer.dim_line_vec = -renderer.dim_line_vec


def dimension(model, props, attrs, original=None, *, extension_overhang=None):
    a, b = point(props['a']), point(props['b'])
    placement = point(props['position'])
    geom = props['kind']
    span = math.dist(a, b) if geom in ('ordinate_x', 'ordinate_y') else positive(math.dist(a, b))
    dimtxt = max(.5, min(14., span * .08))
    style = dict(dimtxt=dimtxt, dimasz=dimtxt*.8, dimdec=2, dimlwd=13, dimlwe=13,
                 dimtad=1, dimlfac=1., dimzin=8, dimdsep=ord('.'))
    options = {}
    if original is not None:
        style.update(original.override().dimstyle_attribs)
        options['dimstyle'] = original.dxf.dimstyle
    else:
        style.update(dimblk='', dimtsz=0., dimsah=0, dimtxsty=annotation_style(model.doc))
        if geom == 'diameter':
            style['dimtofl'] = 1
    if 'text_height' in props:
        style['dimtxt'] = positive(props['text_height'])
    if 'arrow_size' in props:
        style['dimasz'] = positive(props['arrow_size'])
    if extension_overhang is not None:
        style['dimexe'] = positive(extension_overhang)
    shelf_length = positive(props['shelf_length']) if geom == 'diameter' and 'shelf_length' in props else None
    if shelf_length is not None:
        style['dimtoh'] = 1
    if geom in ('linear', 'aligned', 'radius', 'diameter') and 'factor' in props:
        style['dimlfac'] = number(props['factor'])
    if geom in ('linear', 'aligned'):
        angle = math.degrees(math.atan2(b[1]-a[1], b[0]-a[0])) if geom == 'aligned' else number(props.get('angle', 0))
        dim = model.add_linear_dim(base=placement, p1=a, p2=b, angle=angle, override=style, dxfattribs=attrs, **options)
        if geom == 'aligned':
            dim.dimension.dxf.dimtype = (dim.dimension.dxf.dimtype & ~7) | 1
    elif geom in ('radius', 'diameter'):
        factory = model.add_radius_dim if geom == 'radius' else model.add_diameter_dim
        dim = factory(center=a, mpoint=b, override=style, dxfattribs=attrs, **options)
        if math.dist(a, placement) > 0:
            dim.user_location_override(placement)
    elif geom in ('angular', 'arc_length'):
        c = point(props['c'])
        u, v = Vec3(b)-Vec3(a), Vec3(c)-Vec3(a)
        if v.magnitude < 1e-9 or math.dist(a, placement) < 1e-9:
            raise ValueError('Укажите второй луч и положение размерной дуги.')
        if u.normalize().isclose(v.normalize(), abs_tol=1e-9):
            raise ValueError('Лучи размера должны иметь разные направления.')
        if geom == 'arc_length':
            c = xy(Vec3(a) + v.normalize(span))
            style['dimarcsym'] = 1
        factory = model.add_arc_dim_3p if geom == 'arc_length' else model.add_angular_dim_3p
        dim = factory(base=placement, center=a, p1=b, p2=c, override=style, dxfattribs=attrs, **options)
    elif geom in ('ordinate_x', 'ordinate_y'):
        rotation = number(props.get('angle', 0))
        a, b, placement = Vec2(a), Vec2(b), Vec2(placement)
        feature = a + (b-a).rotate_deg(-rotation)
        offset = (placement-b).rotate_deg(-rotation)
        factory = model.add_ordinate_x_dim if geom == 'ordinate_x' else model.add_ordinate_y_dim
        dim = factory(feature_location=feature, offset=offset, origin=a, rotation=rotation,
                      override=style, dxfattribs=attrs, **options)
    else:
        raise ValueError('Неизвестный вид размера.')
    dim.dimension.dxf.text = dimension_text(props.get('text', '<>'), geom)
    preserve_no_rounding = dim.get('dimrnd') == 0
    if preserve_no_rounding or geom == 'diameter':
        # DXF uses zero to disable rounding. The ezdxf renderer rounds it to an integer.
        if preserve_no_rounding:
            dim['dimrnd'] = None
        renderer = dim.get_renderer()
        if preserve_no_rounding:
            dim['dimrnd'] = 0.
        if (geom == 'diameter' and renderer.outside_text_force_dimline and renderer.measurement.text_is_outside
                and renderer.measurement.user_location is not None):
            if shelf_length is not None:
                renderer._total_text_width = shelf_length
                renderer.measurement.text_location = renderer.get_text_location()
                renderer.geometry.set_text_box(renderer.init_text_box())
            renderer.render_user_location = lambda: render_outside_diameter(renderer)
        block = model.doc.blocks.new_anonymous_block(type_char='D')
        dim.dimension.dxf.geometry = block.name
        renderer.render(block)
        renderer.finalize()
        dim.commit()
    else:
        dim.render()
    if geom == 'arc_length':
        # ezdxf omits DIMARCSYM=1 from the rendered block. Keep the native style
        # for CAD regeneration and draw the mark in the cached representation.
        add_arc_length_mark(dim.dimension)
    return dim.dimension


def measured_anchors(props, source):
    kind = props['kind']
    dxf = source.dxf
    entity_type = source.dxftype()
    if entity_type == 'LINE' and kind in ('linear', 'aligned'):
        return dict(a=xy(dxf.start), b=xy(dxf.end))
    if entity_type == 'ARC' and kind in ('angular', 'arc_length'):
        center = Vec2(dxf.center)
        return dict(a=xy(center), b=xy(center + Vec2.from_deg_angle(dxf.start_angle, dxf.radius)),
                    c=xy(center + Vec2.from_deg_angle(dxf.end_angle, dxf.radius)))
    if entity_type in ('ARC', 'CIRCLE') and kind in ('radius', 'diameter'):
        center = Vec2(dxf.center)
        ray = Vec2(props['b'])-Vec2(props['a'])
        ray = ray.normalize(dxf.radius) if ray.magnitude else Vec2(dxf.radius, 0)
        return dict(a=xy(center), b=xy(center+ray))
    return None


def display_attributes(entity):
    return {key: entity.dxf.get(key, entity.dxf.get_default(key)) for key in DISPLAY_ATTRS | {'color', 'ltscale'}}


def update_dimension_sources(model, pending, client_handles, touched, removed, handle_map=None):
    drawings = {e.dxf.handle: e for e in model}
    for handle, entity in drawings.items():
        if entity.dxftype() not in DIMENSIONS:
            continue
        previous = dimension_source(entity)
        reference = pending.get(handle, previous)
        if reference is None:
            if previous is not None:
                entity.discard_xdata(DIM_SOURCE_APPID)
            continue
        if not isinstance(reference, str):
            raise ValueError('Некорректная ссылка на опоры размера.')
        target = client_handles.get(reference, reference)
        if handle not in pending and target not in touched and target not in removed:
            continue
        source = drawings.get(target)
        props = dimension_fields(entity)
        anchors = measured_anchors(props, source) if source is not None and props else None
        if anchors is None:
            if handle in pending and target not in removed:
                raise ValueError('Объект не подходит для связи с размером.')
            if previous is not None:
                entity.discard_xdata(DIM_SOURCE_APPID)
                touched.add(handle)
            continue
        if any(math.dist(props[key], value) > 1e-7 for key, value in anchors.items()):
            updated = dimension(model, {**props, **anchors}, display_attributes(entity), entity)
            model.delete_entity(entity)
            touched.discard(handle)
            touched.add(updated.dxf.handle)
            removed.add(handle)
            entity = updated
            if handle_map is not None:
                for key, value in list(handle_map.items()):
                    if value == handle:
                        handle_map[key] = entity.dxf.handle
        if DIM_SOURCE_APPID not in model.doc.appids:
            model.doc.appids.new(DIM_SOURCE_APPID)
        entity.set_xdata(DIM_SOURCE_APPID, [(1005, target)])


def multileader(model, props, attrs, original=None):
    vertices = [Vec2(p) for p in points(props['vertices'], 1)]
    insertion = Vec2(point(props['insert']))
    height = positive(props['char_height'])
    rotation = number(props.get('rotation', 0))
    text = mtext(props['text'])
    if not text.strip():
        raise ValueError('Введите надпись выноски.')
    style = 'Standard'
    text_style = None
    if original is not None:
        record = model.doc.entitydb.get(original.dxf.style_handle)
        if record is not None:
            style = record.dxf.name
        record = model.doc.entitydb.get(original.context.mtext.style_handle) if original.context.mtext else None
        if record is not None and record.dxftype() == 'STYLE':
            text_style = record.dxf.name
    leader = model.add_multileader_mtext(style=style, dxfattribs=attrs)
    leader.set_content(text, char_height=height,
                       style=supported_text_style(model.doc, text_style or 'Standard'))
    leader.set_arrow_properties(size=height*.65)
    leader.set_connection_properties(landing_gap=height*.35, dogleg_length=height)
    side = ConnectionSide.left if (insertion-vertices[-1]).rotate_deg(-rotation).x >= 0 else ConnectionSide.right
    leader.add_leader_line(side, vertices)
    leader.build(insertion, rotation=rotation)
    return leader.multileader


def set_geometry(entity, props):
    kind, d = entity.dxftype(), entity.dxf
    for key in POINT_FIELDS.get(kind, ()):
        if key in props:
            val = point(props[key])
            if kind == 'TEXT' and key == 'insert' and d.hasattr('align_point'):
                d.align_point += Vec3(val)-d.insert
            setattr(d, key, Vec3(*val, getattr(d.get(key), 'z', 0)))
    for key in NUMBER_FIELDS.get(kind, ()):
        if key in props:
            value = number(props[key])
            if key in ('radius', 'height', 'char_height', 'ratio') or key == 'width' and kind == 'TEXT':
                positive(value)
            if (key == 'ratio' and value > 1 or key == 'width' and value < 0 or
                    key in ('xscale', 'yscale') and value == 0):
                raise ValueError('Недопустимый масштаб или пропорция.')
            if key == 'rotation' and kind == 'MTEXT':
                entity.set_rotation(value)
            else:
                setattr(d, key, value)
    if 'text' in props:
        if kind in ('TEXT', 'MTEXT'):
            d.style = supported_text_style(entity.doc, d.style)
        if kind == 'MTEXT':
            entity.text = mtext(props['text'])
        else:
            d.text = text_value(props['text']).replace('\n', ' ')
    if kind == 'LWPOLYLINE':
        if 'vertices' in props:
            entity.set_points(polyline_vertices(props['vertices']), format='xyseb')
        if 'closed' in props:
            if type(props['closed']) is not bool:
                raise ValueError('Неверное состояние замкнутости.')
            entity.closed = props['closed']
    if kind == 'SOLID' and 'vertices' in props:
        vertices = points(props['vertices'], 3, 4)
        if len(vertices) == 4:
            vertices[2], vertices[3] = vertices[3], vertices[2]
        for i, p in enumerate(vertices + vertices[-1:] * (4-len(vertices))):
            setattr(d, f'vtx{i}', p)
    if kind == 'LEADER' and 'vertices' in props:
        entity.set_vertices(points(props['vertices']))
    if kind == 'SPLINE' and 'vertices' in props:
        entity.fit_points = points(props['vertices'], 3)
    if kind == 'HATCH':
        if 'solid_fill' in props:
            if type(props['solid_fill']) is not bool:
                raise ValueError('Проверьте тип заполнения.')
            if props['solid_fill'] and not d.solid_fill:
                entity.set_solid_fill(color=d.color, style=d.hatch_style)
            if not props['solid_fill'] and d.solid_fill:
                entity.set_pattern_fill('ANSI31', color=d.color, style=d.hatch_style)
        if 'scale' in props and not d.solid_fill:
            entity.set_pattern_scale(positive(props['scale']))
        if 'pattern_angle' in props and not d.solid_fill:
            entity.set_pattern_angle(number(props['pattern_angle']))
        boundaries = props.get('boundaries')
        if 'vertices' in props:
            boundaries = [props['vertices']]
        if boundaries is not None:
            loops = hatch_boundaries(boundaries)
            if len(loops) != len(entity.paths):
                raise ValueError('При правке штриховки сохраните количество контуров.')
            for boundary, vertices in zip(entity.paths, loops, strict=True):
                boundary.set_vertices(vertices, is_closed=True)
                boundary.source_boundary_objects.clear()
            d.associative = 0
    if kind == 'LINE':
        positive(d.start.distance(d.end))
    if kind == 'ELLIPSE':
        positive(d.major_axis.magnitude)
    if kind == 'ARC' and (d.end_angle - d.start_angle) % 360 < 1e-8:
        raise ValueError('Укажите разные углы дуги.')
    return entity


def create_entity(model, kind, props, attrs):
    if kind == 'DIMENSION':
        return dimension(model, props, attrs)
    if kind == 'MULTILEADER':
        return multileader(model, props, attrs)
    if kind == 'HATCH':
        loops = hatch_boundaries(props['boundaries'] if 'boundaries' in props else [props['vertices']])
        entity = model.add_hatch(dxfattribs=attrs)
        if props.get('solid_fill') is True:
            entity.set_solid_fill(color=entity.dxf.color)
        else:
            entity.set_pattern_fill('ANSI31', color=entity.dxf.color,
                                    scale=positive(props.get('scale', 1)), angle=number(props.get('pattern_angle', 0)))
        for index, vertices in enumerate(loops):
            entity.paths.add_polyline_path(vertices, is_closed=True, flags=1 if index == 0 else 0)
        return entity
    if kind == 'SPLINE':
        return model.add_spline(fit_points=points(props['vertices'], 3), dxfattribs=attrs)
    if kind == 'SOLID':
        entity = model.add_solid([(0, 0)] * 3, dxfattribs=attrs)
    elif kind == 'LEADER':
        return model.add_leader(points(props['vertices']), dxfattribs=attrs)
    else:
        entity = model.new_entity(kind, dxfattribs=attrs)
    return set_geometry(entity, props)


def apply(doc, operations, *, handle_map=None):
    """Apply edits; an optional map preserves client identity for read-only previews."""
    model = doc.modelspace()
    existing = {e.dxf.handle: e for e in model}
    if handle_map is not None:
        handle_map.update({handle: handle for handle in existing})
    touched, removed, role_touched = set(), set(), set()
    pending_sources, client_handles = {}, {}
    for op in operations:
        if not isinstance(op, dict) or not isinstance(op.get('attrs', {}), dict) or not isinstance(op.get('props', {}), dict):
            raise ValueError('Некорректная операция.')
        action, handle = op.get('op'), op.get('id')
        attrs, props = op.get('attrs', {}), op.get('props', {})
        confirm = op.get('confirm_role', False)
        if type(confirm) is not bool or confirm and action not in ('add', 'update'):
            raise ValueError('Некорректное подтверждение роли.')
        if set(attrs) - COMMON:
            raise ValueError('Неизвестное свойство объекта.')
        if action == 'add':
            kind = op.get('type')
            if not isinstance(kind, str) or kind not in CREATE:
                raise ValueError('Неизвестный тип объекта.')
            entity = create_entity(model, kind, props, common(doc, attrs))
            client_id = op.get('client_id')
            if client_id is not None:
                if not isinstance(client_id, str) or not re.fullmatch(r'new-[1-9][0-9]{0,9}', client_id) or client_id in client_handles:
                    raise ValueError('Недопустимый идентификатор нового объекта.')
                client_handles[client_id] = entity.dxf.handle
                if handle_map is not None:
                    handle_map[client_id] = entity.dxf.handle
            if kind == 'DIMENSION' and props.get('source') is not None:
                pending_sources[entity.dxf.handle] = props['source']
        else:
            if not isinstance(handle, str) or handle not in existing:
                raise ValueError('Объект отсутствует или уже изменён.')
            entity = existing.pop(handle)
            if action == 'delete':
                model.delete_entity(entity)
                removed.add(handle)
                continue
            if action != 'update':
                raise ValueError('Неизвестное действие.')
            prior = fields(entity)
            if set(props) - prior.keys() or {'text_layout', 'hatch_layout'} & props.keys():
                raise ValueError('Геометрия этого объекта недоступна для изменения.')
            attrs = common(doc, attrs)
            if props and entity.dxftype() in DIMENSIONS | {'MULTILEADER'}:
                factory = multileader if entity.dxftype() == 'MULTILEADER' else dimension
                updated = {**prior, **props}
                replacement = factory(model, updated, {**display_attributes(entity), **attrs}, entity)
                model.delete_entity(entity)
                entity = replacement
                removed.add(handle)
                if handle_map is not None:
                    handle_map[handle] = entity.dxf.handle
                if entity.dxftype() in DIMENSIONS and updated.get('source') is not None:
                    pending_sources[entity.dxf.handle] = updated['source']
            else:
                if props:
                    set_geometry(entity, props)
                entity.update_dxf_attribs(attrs)
        touched.add(entity.dxf.handle)
        if 'layer' in attrs or confirm:
            role_touched.add(entity.dxf.handle)
    update_dimension_sources(model, pending_sources, client_handles, touched, removed, handle_map)
    if len(model) > ENTITY_LIMIT:
        raise OverflowError('Превышен предел объектов редактора.')
    audit = doc.audit()
    if audit.errors or audit.fixes:
        raise ValueError('Исправленный DXF не прошёл аудит.')
    return write_dxf(doc), sorted(touched), sorted(removed), sorted(role_touched)


def preview_operations(doc, operations):
    """Render complex edits with exactly the native save/reopen path, in memory only.

    DIMENSION recreation changes DXF handles. Return the original browser ids so
    previewing does not disturb selection, undo history, or later save operations.
    """
    handles = {}
    raw, _, _, _ = apply(doc, operations, handle_map=handles)
    original_ids = {current: original for original, current in handles.items()}
    drawing = describe(read_dxf(raw))
    return [dict(id=original_ids[row['id']], paths=row['paths'])
            for row in drawing['entities']
            if row['type'] in DIMENSIONS | {'SPLINE'} and row['id'] in original_ids]
