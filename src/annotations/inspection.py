"""Inventario/previsualización conservadora; no asume esquema de anotaciones."""
from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd
ANNOTATION_EXTENSIONS = {'.xml','.csv','.tsv','.txt','.json','.mid','.midi','.gp3','.gp4','.gp5','.gpx','.musicxml','.mxl'}
def find_annotation_files(root):
    root=Path(root)
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in ANNOTATION_EXTENSIONS) if root.exists() else []
def preview_annotation(path, max_rows=12):
    path=Path(path); ext=path.suffix.lower()
    if ext in {'.csv','.tsv'}:
        df=pd.read_csv(path, sep='\t' if ext=='.tsv' else None, engine='python', nrows=max_rows)
        return {'kind':'table','columns':list(df.columns),'preview':df}
    if ext=='.xml':
        root=ET.parse(path).getroot(); items=[]
        for e in root.iter():
            if e is not root and (e.attrib or (e.text or '').strip()):
                items.append({'tag':e.tag,'attributes':dict(e.attrib),'text':(e.text or '').strip()[:120]})
            if len(items)>=max_rows: break
        return {'kind':'xml','root_tag':root.tag,'root_attributes':dict(root.attrib),'elements':items}
    if ext in {'.txt','.json'}:
        return {'kind':'text','preview':path.read_text(encoding='utf-8',errors='replace')[:4000]}
    return {'kind':'special','message':f'{ext}: requiere un lector específico.'}
