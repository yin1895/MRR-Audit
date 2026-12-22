"""Run the fixed two-stage retrieval follow-up, independent of the other launchers."""
import argparse,os,sys,tempfile,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,help='location for raw BEIR archives, ONNX files and wheels')
    p.add_argument('--out',type=Path,help='empty folder for numeric output')
    p.add_argument('--saved-scores',action='store_true',help='reuse supplied BEIR predictions, verifying only the metric stage')
    a=p.parse_args()
    out=a.out.resolve() if a.out else Path(tempfile.mkdtemp(prefix='rank-transfer-'))
    out.mkdir(parents=True,exist_ok=True)
    if next(out.iterdir(),None) is not None:p.error('specify an empty results directory')
    cache=a.cache.resolve() if a.cache else out/'external'
    cache.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONUTF8='1',PYTHONOPTIMIZE='0',PYTHONDONTWRITEBYTECODE='1',
             TOKENIZERS_PARALLELISM='false',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    print('Outputs in',out,'cache',cache,flush=True)
    def step(key,*args):
        print('Running',key,flush=True)
        cmd=[sys.executable,'-X','utf8','-u',str(HERE/(key+'.py')),*map(str,args)]
        subprocess.run(cmd,cwd=out,env=env,check=True)
    if a.saved_scores:
        import shutil
        from external import DATA
        for tag in DATA:
            f='ext_'+tag+'.npz';shutil.copyfile(HERE/f,out/f)
    else:step('external',cache)
    if not a.saved_scores:
        step('external_index',cache)
    step('external_report',cache)
    if not a.saved_scores:
        step('external_controls',cache)
    step('external_sensitivity',out,HERE)
    step('deletion',out,HERE)
    step('check_external',out,*([] if a.saved_scores else ['--require-controls']))

if __name__=='__main__':main()
