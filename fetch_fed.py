"""Download Fed-ISIC-2019 from Flower, CC BY-NC 4.0, research only."""
import hashlib,sys,urllib.request
from pathlib import Path
root=Path(sys.argv[1])
root.mkdir(exist_ok=True,parents=True)
for split,checksum in [('train','526fa80125cdbc0ce6668a662a6c67f9e9e7ef45b35e6ddcff84d07aa7177a45'),('test','b586eef78f39cb51a7e9bd179d5bef3094bf650fd0b51db819adaed3ade23083')]:
    dest=root/('fed'+split)
    if not dest.exists():
        urllib.request.urlretrieve('https://huggingface.co/datasets/flwrlabs/fed-isic2019/resolve/main/data/'+split+'-00000-of-00001.parquet',dest)
    if hashlib.sha256(dest.read_bytes()).hexdigest()!=checksum:
        raise ValueError('Unexpected data: '+split)
