"""Run from the pinned script directory or a clean copy. Never overwrite the recorded CSVs.
Usage: python reproduce.py math
       python reproduce.py audit --cache EXTERNAL_CACHE
       python reproduce.py full --cache EXTERNAL_CACHE --gpu-python CUDA_PYTHON
"""
from pathlib import Path
import subprocess,sys,os,argparse,tempfile
HERE=Path(__file__).resolve().parent
def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('mode',choices=['math','audit','traces','full'])
    arg.add_argument('--cache',type=Path)
    arg.add_argument('--out',type=Path)
    arg.add_argument('--gpu-python',type=Path)
    arg.add_argument('--recorded-sthn',action='store_true',help='restore the six archived fits in the external cache')
    a=arg.parse_args()
    if a.recorded_sthn and a.mode!='full':arg.error('recorded fits apply to full mode')
    if a.mode=='full' and (a.gpu_python is None or not a.gpu_python.is_file()):
        arg.error('full uses a CUDA environment, see README')
    out=(a.out.resolve() if a.out else Path(tempfile.mkdtemp(prefix='rank-verify-')))
    out.mkdir(exist_ok=True,parents=True)
    if next(out.iterdir(),None) is not None:arg.error('use an empty output directory for a new run')
    cache=(a.cache.resolve() if a.cache else out/'external')
    if a.mode!='math':cache.mkdir(exist_ok=True,parents=True)
    print('Results in',out,flush=True)
    env=dict(os.environ,PYTHONUTF8='1',PYTHONOPTIMIZE='0',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',POLARS_MAX_THREADS='4')
    def step(key,*arguments,gpu=False):
        exe=str(a.gpu_python.resolve()) if gpu else sys.executable
        cmd=[exe,'-u','-X','utf8','-W','once::FutureWarning',str(HERE/(key+'.py')),*map(str,arguments)]
        print('Checking',key,*arguments,flush=True)
        subprocess.run(cmd,cwd=out,env=env,check=True)
    for key in ('repair','pair_bound','robust','test_exact','verify_bound','verify_pooled','verify_robust','exact_oracle','separation'):
        step(key)
    step('test_api')
    step('stage','--test')
    step('roles','--test')
    if a.mode=='math':return
    step('test_shapes')
    for key in ('sources','packages','cross_sources','preflight','cross','endpoints','profile_pooled',
                'run_cert','robust_bench','resolution'):
        step(key,cache)
    if a.mode=='audit':return
    datasets=('software','github')
    for key in ('fetch_trace','trace','replay','real_baselines'):
        step(key,cache,*datasets)
    step('collisions',cache)
    step('edge_sources',cache)
    for name in datasets:step('edge_control',cache,name)
    step('edge_verify',cache)
    step('fb_data',cache)
    step('smoke',cache)
    step('learned',cache,'prepare',*datasets)
    step('verify_inputs',cache)
    step('boundary',cache)
    step('history',cache)
    if a.mode=='traces':return
    step('fetch_trace',cache,'forum','myket')
    step('trace',cache,'forum','myket')
    step('thgl_coverage',cache)
    step('role_caps',cache)
    step('support',cache)
    if a.recorded_sthn:step('weights_io',cache,'restore',gpu=True)
    step('learned',cache,'cuda',*datasets,gpu=True)
    for name in datasets:
        for seed in (123,124,125):step('sthn_control',cache,name,seed,'cuda',0,2,0,gpu=True)
        for stage in ([],['--full']):step('assembly',cache,name,'cuda',*stage,gpu=True)
        for seed in (124,125):
            step('assembly',cache,name,'cuda','--full','--seed',seed,gpu=True)
        for seed in (123,124,125):
            step('native',cache,name,seed,'cuda',gpu=True)
            step('shapes',cache,name,seed,'cuda',gpu=True)
    step('fp_stats')
    step('shape_stats')
    step('shuffle')
    step('roles')
    step('stage')
    step('batch_stage',cache,'--build')
    step('pure')
    if a.recorded_sthn:step('witness','--data',out,'--device','cpu','--device','cuda','--save',out/'witness.csv',gpu=True)
    step('kg_check',cache,'cuda',15,51,52,53,gpu=True)
    step('distribution',cache,gpu=True)
    step('statistics_blocks')
    step('assembly_stats')
    step('decisions')
    step('path_comparison')
    step('weight_cert',cache)
    step('check_results',out)
if __name__=='__main__':main()
