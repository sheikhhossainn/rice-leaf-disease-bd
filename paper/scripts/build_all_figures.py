"""Rebuild the figures cited in the single manuscript from packaged inputs."""
import runpy,re,json
from pathlib import Path
here=Path(__file__).resolve().parent
p=here.parent
out=p/'figures/visual'
for script in ['build_primary.py','build_methods.py','build_contrasts.py']:
    runpy.run_path(str(here/script),run_name='__main__')
names=re.findall(r'\{visual/([^}]+)\.pdf\}',(p/'main.tex').read_text(encoding='utf8'))
for n in names:
    assert (out/(n+'.pdf')).exists() and '<text' in (out/(n+'.svg')).read_text(encoding='utf8')
(out/'active_figures.json').write_text(json.dumps(names,indent=2))
print('Checked',len(names),'cited figures in the single manuscript.')
