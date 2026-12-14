"""Install pinned browser-side landmark extraction resources, outside public static/."""
import hashlib, json, shutil, subprocess, urllib.request
from pathlib import Path
root=Path(__file__).resolve().parents[1]
assets=root/'.state'/'camera_assets'
assets.mkdir(parents=True,exist_ok=True)
version='0.10.22-rc.20250304'
pkg=assets/'node_modules/@mediapipe/tasks-vision'
if not (pkg/'vision_bundle.mjs').exists() or json.loads((pkg/'package.json').read_text())['version']!=version:
    subprocess.run([shutil.which('npm.cmd') or 'npm','install','--ignore-scripts','--no-audit','--no-fund',
        '--prefix',str(assets),'--save-exact','@mediapipe/tasks-vision@'+version],check=True)
path=assets/'holistic.task'
digest='e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8'
if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
    tmp=path.with_suffix('.part')
    with urllib.request.urlopen('https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task',timeout=90) as src,tmp.open('wb') as dest:
        shutil.copyfileobj(src,dest)
    if hashlib.sha256(tmp.read_bytes()).hexdigest()!=digest:raise ValueError('Unexpected camera model checksum')
    tmp.replace(path)
print('Local vision assets verified')
