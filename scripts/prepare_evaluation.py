"""Prepare a deterministic, small research evaluation subset from official sources."""
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request
import zipfile
import cv2
import numpy as np
import io

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation" / "data"
DATA.mkdir(parents=True, exist_ok=True)


class RemoteZipReader(io.RawIOBase):
    """Read only selected ZIP byte ranges, serially, from the author's server."""
    def __init__(self, url, local_prefix=None):
        self.url, self.position, self.cache = url, 0, []
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'),timeout=45) as response:
            self.length=int(response.headers['Content-Length'])
        self.prefix=local_prefix if local_prefix and local_prefix.exists() else None
        self.prefix_size=self.prefix.stat().st_size if self.prefix else 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.position
    def seek(self, offset, whence=0):
        self.position = offset if whence==0 else self.position+offset if whence==1 else self.length+offset
        return self.position

    def prefetch(self,start,end):
        end=min(end,self.length)
        if end <= self.prefix_size: return
        print('Fetching selected ZIP range',round((end-start)/1e6,2),'MB',flush=True)
        req=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end-1}'})
        with urllib.request.urlopen(req,timeout=90) as response:
            if response.status!=206: raise RuntimeError('Server did not honour byte range')
            data=response.read()
        if len(data)!=end-start: raise RuntimeError('Incomplete ZIP range')
        self.cache.append((start,end,data))

    def read(self,n=-1):
        end=self.length if n<0 else min(self.position+n,self.length)
        start=self.position
        if start>=end: return b''
        if end<=self.prefix_size:
            with self.prefix.open('rb') as stream:
                stream.seek(start); result=stream.read(end-start)
        else:
            hit=next((item for item in self.cache if item[0]<=start and item[1]>=end),None)
            if hit is None:
                self.prefetch(start,end); hit=self.cache[-1]
            result=hit[2][start-hit[0]:end-hit[0]]
        self.position=end
        return result


def download(url, path):
    if path.exists():
        return
    print("Downloading", path.name, flush=True)
    partial = path.with_suffix(path.suffix + '.part')
    with urllib.request.urlopen(url, timeout=90) as response, partial.open('wb') as out:
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
    partial.replace(path)
    print("Saved", path.name, path.stat().st_size, flush=True)


def build_subset(archive):
    rows = []
    with tarfile.open(archive) as tar:
        videos = [m for m in tar.getmembers() if m.isfile() and '/higher_quality/' in m.name and m.name.endswith('.avi')]
        subjects = sorted({Path(m.name).parent.name for m in videos})
        selected = [s for prefix in ['f', 'm'] for s in subjects if s.startswith(prefix)]
        selected = [s for s in selected if s in [x for x in subjects if x.startswith('f')][:2] + [x for x in subjects if x.startswith('m')][:2]]
        print('SELECTED SUBJECTS', selected, flush=True)
        for subject in selected:
            zip_path = DATA / f'{subject}.zip'
            # The data provider requests serial downloads; selected ranges are serial too.
            source=zip_path if zip_path.exists() else RemoteZipReader(f'https://www.conradsanderson.id.au/vidtimit/zips/{subject}.zip',zip_path.with_suffix('.zip.part'))
            with zipfile.ZipFile(source) as original:
                utterances = sorted([m for m in videos if Path(m.name).parent.name == subject], key=lambda m:m.name)[:5]
                for member in utterances:
                    utterance = Path(member.name).name.split('-video-')[0]
                    prefix = f'{subject}/video/{utterance}/'
                    images = sorted([n for n in original.namelist() if n.startswith(prefix) and Path(n).name.isdigit()])
                    if not images:
                        raise ValueError(f'No matching original frames for {subject}/{utterance}; sample selection must be reviewed')
                    if isinstance(source,RemoteZipReader):
                        infos=[original.getinfo(n) for n in images]
                        lo=min(i.header_offset for i in infos)
                        hi=max(i.header_offset+30+len(i.filename.encode())+len(i.extra)+i.compress_size+256 for i in infos)
                        source.prefetch(lo,hi)
                    destination = DATA / 'subset'
                    destination.mkdir(exist_ok=True)
                    real_path = destination / f'{subject}_{utterance}_real.avi'
                    fake_path = destination / f'{subject}_{utterance}_fake.avi'
                    first = cv2.imdecode(np.frombuffer(original.read(images[0]), np.uint8), cv2.IMREAD_COLOR)
                    writer = cv2.VideoWriter(str(real_path), cv2.VideoWriter_fourcc(*'FFV1'), 25, (first.shape[1],first.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError('Lossless FFV1 video encoder is unavailable')
                    for name in images:
                        img = cv2.imdecode(np.frombuffer(original.read(name),np.uint8),cv2.IMREAD_COLOR)
                        writer.write(img)
                    writer.release()
                    fake_path.write_bytes(tar.extractfile(member).read())
                    for label,path in [('real',real_path),('fake',fake_path)]:
                        rows.append({'id':path.stem,'label':label,'subject':subject,'utterance':utterance,'pair_id':f'{subject}_{utterance}',
                                     'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                                     'source_archive':f'https://www.conradsanderson.id.au/vidtimit/zips/{subject}.zip' if label=='real' else str(archive.relative_to(ROOT)),
                                     'source_member':prefix if label=='real' else member.name})
                    print('Prepared',subject,utterance,len(images),'original frames',flush=True)
    (ROOT/'evaluation'/'samples.json').write_text(json.dumps(rows,indent=2))
    print('Prepared',len(rows),'labelled clips',flush=True)


if __name__ == '__main__':
    archive=DATA/'DeepfakeTIMIT.tar.gz'
    download('https://zenodo.org/records/4068245/files/DeepfakeTIMIT.tar.gz?download=1',archive)
    assert hashlib.md5(archive.read_bytes()).hexdigest() == '79b5dcee896ab825db43f1dfbdc8fdb5', 'Archive checksum mismatch'
    with tarfile.open(archive) as tar:
        members=tar.getmembers()
        print('ARCHIVE SAMPLE',[(m.name,m.size) for m in members[:30]],flush=True)
        for m in members:
            if m.isfile() and m.size < 20000 and m.name.lower().endswith(('.txt','.md')):
                print('DOCUMENT',m.name,tar.extractfile(m).read().decode(errors='replace'),flush=True)
    download('https://www.conradsanderson.id.au/vidtimit/zips/vidtimit_documentation.pdf', DATA/'vidtimit_documentation.pdf')
    build_subset(archive)
