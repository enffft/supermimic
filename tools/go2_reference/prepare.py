"""Pin current Go2W runtime, apply the Go2 overlay and freeze native Go2 asset."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
WORKSPACE=REPO.parent
GO2_SHA='d9eee9b3f248e5300e636c433255db2c1c3e086a'
sys.path.insert(0,str(ROOT.parent/'go2w_reference'))
from reference_source import aligned_source, REFERENCE_SHA


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    dest=args.output.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    reference=WORKSPACE/'go2w-supermimic-reference'
    with aligned_source(reference,accelerated=True,optimization_config=ROOT.parent/'go2w_reference/precision_optimization_config.json') as source:
        shutil.copytree(source,dest,dirs_exist_ok=True)
    subprocess.run(['git','apply',str(ROOT/'go2_adapter.patch')],cwd=dest,check=True)
    shutil.copyfile(ROOT/'go2_gait.py',dest/'go2w_supermimic/core/go2_gait.py')
    archive=subprocess.check_output(['git','-C',str(WORKSPACE/'go2-supermimic-reference'),'archive',
                                    GO2_SHA,'go2_supermimic/robot','go2_supermimic/__init__.py','LICENSE'])
    with tarfile.open(fileobj=io.BytesIO(archive)) as f:
        for member in f.getmembers():
            if member.name=='LICENSE':
                member.name='GO2_REFERENCE_LICENSE'
            f.extract(member,dest,filter='data')
    for name in ('train.py','go2_task.py','precision_config.json','train_config.json','go2_adapter.patch','verify.py','evaluate.py','export.py'):
        shutil.copyfile(ROOT/name,dest/name)
    manifest=dict(repo_commit=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
                  go2w_reference=REFERENCE_SHA,go2_asset_reference=GO2_SHA,
                  files={str(p.relative_to(dest)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in dest.rglob('*') if p.is_file()})
    (dest/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(dest)


if __name__=='__main__':
    main()
