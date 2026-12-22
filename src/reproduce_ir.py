"""Reproduce the retrieval audit with external caches and an empty output directory."""
from pathlib import Path
import sys,os,argparse,subprocess,tempfile
HERE=Path(__file__).resolve().parent

def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,help='external raw files and model cache')
    p.add_argument('--out',type=Path,help='a new or empty output directory')
    p.add_argument('--lexical-only',action='store_true',help='skip the neural control')
    p.add_argument('--saved-scores',action='store_true',help='use recorded neural output vectors')
    a=p.parse_args()
    if a.saved_scores and a.lexical_only:p.error('choose one option')
    d=a.out.resolve() if a.out else Path(tempfile.mkdtemp(prefix='retrieval-'))
    d.mkdir(exist_ok=True,parents=True)
    if next(d.iterdir(),None) is not None:p.error('need an empty new directory')
    cache=a.cache.resolve() if a.cache else d/'external'
    cache.mkdir(exist_ok=True,parents=True)
    print('Outputs in',d,'Cache',cache,flush=True)
    env=dict(os.environ,PYTHONUTF8='1',PYTHONOPTIMIZE='0',PYTHONDONTWRITEBYTECODE='1',
       OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',POLARS_MAX_THREADS='4',
       TOKENIZERS_PARALLELISM='false')
    def step(key,*args):
        print('Running',key,flush=True)
        cmd=[sys.executable,'-u','-X','utf8',str(HERE/(key+'.py')),*map(str,args)]
        subprocess.run(cmd,cwd=d,env=env,check=True)
    step('ties')
    step('ir_inputs',cache)
    step('ir_replay',cache)
    step('ir_pairs')
    step('ir_class')
    step('ir_probe',cache)
    if not a.lexical_only:
        if a.saved_scores:
            import shutil
            from ir_neural import NAMES
            for name in NAMES:
                shutil.copyfile(HERE/f'ir_neural_{name}.npz',d/f'ir_neural_{name}.npz')
        else:step('ir_neural',cache)
        step('ir_compare',cache)
        step('ir_versions',cache)
        step('test_rank_report',d)
    step('check_ir',d,*(['--lexical-only'] if a.lexical_only else []))

if __name__=='__main__':run()
