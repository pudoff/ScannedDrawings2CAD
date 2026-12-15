"""Lossless PDF stream compression with bounded byte and identity checks.

Large source bytes stay authoritative. This adapter does not render, resample,
extract CAD objects, rewrite text, or read any dataset/reference DXF.
"""
import hashlib,math,re,zlib
from pathlib import Path
import fitz
from .dataset_layout_v1 import digest,encoded
from .raster_stream_v2 import RasterInputError

POLICY=dict(version='lossless-pdf-input/1.0',maximum_source_bytes=512*1024*1024,
    maximum_analysis_bytes=50*1024*1024,maximum_pages=20,maximum_xrefs=10000,
    maximum_stream_bytes=256*1024*1024,maximum_total_stream_bytes=768*1024*1024)


def decoded_hash(raw,filter_name):
    if filter_name in ('null',''):
        return hashlib.sha256(raw).hexdigest(),len(raw)
    if filter_name!='/FlateDecode':raise RasterInputError('pdf_filter','Changed PDF filter cannot be verified losslessly')
    decoder=zlib.decompressobj();total=0;sha=hashlib.sha256()
    for offset in range(0,len(raw),65536):
        chunk=raw[offset:offset+65536]
        while chunk:
            data=decoder.decompress(chunk,65536);sha.update(data);total+=len(data)
            if total>POLICY['maximum_stream_bytes']:raise RasterInputError('pdf_stream_budget','PDF stream exceeds bounded decode')
            if decoder.eof and (decoder.unused_data or decoder.unconsumed_tail):
                raise RasterInputError('pdf_stream_format','Concatenated PDF stream')
            chunk=decoder.unconsumed_tail
    if not decoder.eof or decoder.unused_data:raise RasterInputError('pdf_stream_format','Incomplete or concatenated PDF stream')
    return sha.hexdigest(),total


def metadata(doc,index):
    if not doc.xref_is_stream(index):return doc.xref_object(index,compressed=True)
    return {k:doc.xref_get_key(index,k) for k in sorted(doc.xref_get_keys(index)) if k not in ('Length','Filter')}


def _encoded_length(doc,index):
    """Resolve a direct integer or a reference to an integer before reading bytes."""
    kind,value=doc.xref_get_key(index,'Length')
    if kind=='xref':
        # KOMPAS / Haru writes the length after the stream, e.g. /Length 6 0 R.
        ref=re.fullmatch(r'([0-9]+) [0-9]+ R',value)
        if not ref or not 0<int(ref[1])<doc.xref_length():
            raise RasterInputError('pdf_stream_format','Invalid PDF stream length reference')
        value=doc.xref_object(int(ref[1]),compressed=True)
    if kind not in ('int','xref') or not re.fullmatch(r'[+-]?[0-9]{1,20}',value):
        raise RasterInputError('pdf_stream_format','PDF stream length must be an integer')
    length=int(value)
    if not 0<=length<=POLICY['maximum_stream_bytes']:
        raise RasterInputError('pdf_stream_budget','PDF encoded stream length exceeds policy')
    return length


def stream(doc,index):
    length=_encoded_length(doc,index)
    raw=doc.xref_stream_raw(index)
    if raw is None or len(raw)!=length:raise RasterInputError('pdf_stream_format','PDF stream length differs')
    kind,value=doc.xref_get_key(index,'Filter')
    # MuPDF saves a one-element Flate filter array as the equivalent name.
    if kind=='array' and re.fullmatch(r'\[\s*/FlateDecode\s*\]',value):
        value='/FlateDecode'
    return raw,value


def page_frames(doc):
    rows=[]
    for page in doc:
        rect=list(page.rect)
        if not all(math.isfinite(x) for x in rect) or page.rect.is_empty:
            raise RasterInputError('pdf_page_frame','Finite nonempty PDF page required')
        rows.append(dict(mediabox=list(page.mediabox),cropbox=list(page.cropbox),rotation=page.rotation,
            rect=rect,contents=page.get_contents(),images=page.get_images(full=True)))
    return rows


def normalize(source,folder):
    source=Path(source).resolve();folder=Path(folder)
    if source.suffix.lower()!='.pdf':raise RasterInputError('input_extension','PDF required')
    size=source.stat().st_size
    if not 0<size<=POLICY['maximum_source_bytes']:raise RasterInputError('input_bytes','PDF byte budget exceeded')
    with source.open('rb') as file:
        if not file.read(1024).lstrip().startswith(b'%PDF-'):raise RasterInputError('input_signature','PDF signature required')
    original_sha=digest(source)
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir(parents=True)
    target=folder/'analysis.pdf'
    with fitz.open(source) as before:
        if before.needs_pass or not 1<=len(before)<=POLICY['maximum_pages']:
            raise RasterInputError('pdf_pages','Unencrypted bounded PDF required')
        if before.xref_length()>POLICY['maximum_xrefs']:raise RasterInputError('pdf_objects','PDF object budget exceeded')
        before.save(target,garbage=0,deflate=True,clean=False)
        if target.stat().st_size>POLICY['maximum_analysis_bytes']:
            raise RasterInputError('pdf_analysis_bytes','Lossless PDF still exceeds core byte budget')
        streams=[];total=0
        with fitz.open(target) as after:
            # Compression changes /Filter in image dictionaries; get_images()
            # includes that field, so compare page coordinates/content refs
            # here and check image dictionaries/streams below instead.
            frames_a=page_frames(before);frames_b=page_frames(after)
            if [{k:v for k,v in r.items() if k!='images'} for r in frames_a]!=[{k:v for k,v in r.items() if k!='images'} for r in frames_b]:
                raise RasterInputError('pdf_page_frame','PDF page frame or contents changed')
            if before.xref_length()!=after.xref_length():raise RasterInputError('pdf_objects','PDF object domain changed')
            for index in range(1,before.xref_length()):
                if before.xref_is_stream(index)!=after.xref_is_stream(index) or metadata(before,index)!=metadata(after,index):
                    raise RasterInputError('pdf_objects','PDF object metadata changed')
                if not before.xref_is_stream(index):continue
                a,fa=stream(before,index);b,fb=stream(after,index)
                if fa==fb and a==b:
                    sha=hashlib.sha256(a).hexdigest();length=len(a);mode='identical_encoded_bytes'
                else:
                    sha,length=decoded_hash(a,fa);other,amount=decoded_hash(b,fb)
                    if sha!=other or length!=amount:raise RasterInputError('pdf_stream_identity','PDF stream content changed')
                    mode='same_stream_after_FlateDecode'
                total+=length
                if total>POLICY['maximum_total_stream_bytes']:raise RasterInputError('pdf_stream_budget','PDF aggregate stream budget exceeded')
                streams.append(dict(xref=index,sha256=sha,bytes=length,verification=mode))
                del a,b
    if digest(source)!=original_sha:raise RasterInputError('input_integrity','Original PDF changed')
    proof=dict(schema_version='lossless-pdf-input/1.0',policy=POLICY,original_path=str(source),
        original_sha256=original_sha,original_bytes=size,analysis_path=str(target),analysis_sha256=digest(target),
        analysis_bytes=target.stat().st_size,page_count=len(frames_a),page_frames=frames_a,
        streams=streams,decoded_pixels_resampled=False,document_objects_changed=False,
        physical_geometry_approved=False)
    (folder/'normalization.json').write_bytes(encoded(proof))
    return target,proof
