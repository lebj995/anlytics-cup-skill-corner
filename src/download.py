"""Download SkillCorner open data (events via git, tracking via the LFS media URLs)."""
import os, subprocess, urllib.request
root = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(root, exist_ok=True)
repo = os.path.join(root, 'opendata')
if not os.path.exists(repo):
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/SkillCorner/opendata.git', repo],
                   env={**os.environ, 'GIT_LFS_SKIP_SMUDGE': '1'}, check=True)
mdir = os.path.join(repo, 'data', 'matches')
for m in sorted(os.listdir(mdir)):
    f = os.path.join(mdir, m, f'{m}_tracking_extrapolated.jsonl')
    if os.path.exists(f) and os.path.getsize(f) > 10_000: continue
    url = f'https://media.githubusercontent.com/media/SkillCorner/opendata/master/data/matches/{m}/{m}_tracking_extrapolated.jsonl'
    print('downloading', m); urllib.request.urlretrieve(url, f)
