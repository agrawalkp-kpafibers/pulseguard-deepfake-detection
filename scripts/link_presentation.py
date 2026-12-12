"""Add native PowerPoint slide-jump actions to named quiz text objects."""
import sys,zipfile
from lxml import etree as E
P='http://schemas.openxmlformats.org/presentationml/2006/main'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PKG='http://schemas.openxmlformats.org/package/2006/relationships'
with zipfile.ZipFile(sys.argv[1]) as z:
    data={n:z.read(n) for n in z.namelist()}
for page,name,target in [(2,'quiz-answer',3),(9,'return-rules',6)]:
    key=f'ppt/slides/slide{page}.xml'; relkey=f'ppt/slides/_rels/slide{page}.xml.rels'
    xml=E.fromstring(data[key]);rels=E.fromstring(data[relkey]);rid='rIdPulseGuardJump'
    shape=xml.xpath(f'//p:cNvPr[@name="{name}"]',namespaces={'p':P})
    assert len(shape)==1,(page,name)
    link=E.SubElement(shape[0],'{'+A+'}hlinkClick');link.set('{'+R+'}id',rid);link.set('action','ppaction://hlinksldjump')
    rel=E.SubElement(rels,'{'+PKG+'}Relationship');rel.set('Id',rid);rel.set('Type',R+'/slide');rel.set('Target',f'slide{target}.xml')
    data[key]=E.tostring(xml,xml_declaration=True,encoding='UTF-8',standalone=True);data[relkey]=E.tostring(rels,xml_declaration=True,encoding='UTF-8',standalone=True)
with zipfile.ZipFile(sys.argv[2],'w',zipfile.ZIP_DEFLATED) as z:
    for name,content in data.items():z.writestr(name,content)
