from build_train_lookup import ROOT, STAGE, BASE, check,require_memory_floor
from pathlib import Path
import subprocess
require_memory_floor()
tests=STAGE.parent/'qa_ui'/'tests'
tests.mkdir(exist_ok=True,parents=True)
flow=(BASE.parent/'tests/auto-flow.test.mjs').read_text('utf8')
flow=flow.replace("['core','speech','sentence']","['core','speech','sentence','lookup']")
flow+='\n'+(ROOT/'scripts/local_g2t/extra-tests.txt').read_text('utf8')
flow=flow.replace('../dist/',STAGE.as_uri()+'/')
(tests/'local_ui.test.mjs').write_text(flow,'utf8')
subprocess.run(['node','--test','--test-reporter=spec',str(tests/'local_ui.test.mjs')],check=True)
