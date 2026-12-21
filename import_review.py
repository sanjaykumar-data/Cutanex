"""Import an authorized private CutaneX export to a separate, unlabelled SQLite review queue."""
import base64,hashlib,io,json,sqlite3,sys
from pathlib import Path
from PIL import Image

def stage(src,dest):
    if src.stat().st_size>48*1024*1024:
        raise ValueError("Export too large")
    data=json.loads(src.read_text())
    if data.get('format')!='cutanex-review-v1' or data.get('status')!='unverified' or not 1<=len(data['images'])<=10:
        raise ValueError("Invalid review export")
    with sqlite3.connect(dest) as db:
        db.execute("create table if not exists pending_images(digest text primary key, jpeg blob not null, status text not null default 'unverified')")
        for entry in data['images']:
            url=entry['image']
            if not url.startswith('data:image/jpeg;base64,') or hashlib.sha256(url.encode()).hexdigest()!=entry['id']:
                raise ValueError("Invalid JPEG or checksum")
            b=base64.b64decode(url.split(',',1)[1],validate=True)
            with Image.open(io.BytesIO(b)) as im:
                if im.format!='JPEG' or max(im.size)>1280:
                    raise ValueError("Invalid dimensions or type")
                rgb=im.convert('RGB')
                digest=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
                out=io.BytesIO()
                rgb.save(out,format='JPEG',quality=94)
                db.execute('insert or ignore into pending_images(digest,jpeg) values (?,?)',(digest,out.getvalue()))
        return db.total_changes

if __name__=='__main__':
    print(stage(Path(sys.argv[1]),Path(sys.argv[2])), 'images staged for review. No change to training data.')
