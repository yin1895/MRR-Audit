"""Small public evaluation modules. Only run selected methods after source verification."""
import sys,hashlib,requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

FILES={
    'drug':'DeepGraphLearning/torchdrug/6066fbd82360abb5f270cba1eca560af01b8cc90/torchdrug/tasks/reasoning.py',
    'nbf':'DeepGraphLearning/NBFNet/eb49ff2770d1629edb04e96c9a6d7fee809097f2/nbfnet/task.py',
    'ultra':'DeepGraphLearning/ULTRA/427966ad8ed60420eef034063d44f3153addff90/ultra/tasks.py',
    'dgl':'awslabs/dgl-ke/e00bccfc4638db8b1f703ecedbf8db81faedb2bb/python/dglke/models/general_models.py',
    'ultrarun':'DeepGraphLearning/ULTRA/427966ad8ed60420eef034063d44f3153addff90/script/run.py',
    'tgbseq':'TGB-Seq/TGB-Seq/c1ee801ea4301c2f944f5b3da10cbc5310fa4f68/tgb_seq/LinkPred/evaluator.py',
    'keer':'pykeen/pykeen/8f46b83ed4ab115e419f869e05cdc7a5c04b4352/src/pykeen/evaluation/ranks.py',
    'tgbbank':'shenyangHuang/TGB/d25e8c1cd9e9a43b8ce01e55452a61e1ab219be7/examples/linkproppred/tgbl-wiki/edgebank.py',
    'tgbtgn':'shenyangHuang/TGB/d25e8c1cd9e9a43b8ce01e55452a61e1ab219be7/examples/linkproppred/tgbl-wiki/tgn.py',
    'tgbrrg':'shenyangHuang/TGB/d25e8c1cd9e9a43b8ce01e55452a61e1ab219be7/modules/rrgcn.py',
    'tgbseqex':'TGB-Seq/TGB-Seq/c1ee801ea4301c2f944f5b3da10cbc5310fa4f68/examples/evaluate_models_utils_mrr.py',
    'ogbmlp':'snap-stanford/ogb/61e9784ca76edeaa6e259ba0f836099608ff0586/examples/linkproppred/citation2/mlp.py',
    'pyg':'pyg-team/pytorch_geometric/45d0d08c62e787291af7cb2e107930795e44481f/torch_geometric/nn/kge/base.py',
    'cog':'THUDM/CogDL/281f47424d58844b167ccbe41d9829c1f77689f8/cogdl/wrappers/model_wrapper/link_prediction/triple_link_prediction_mw.py',
}

def folder(root):return root/'crossrank'

def pull(root,name):
    dst=folder(root)/(name+'.py');dst.parent.mkdir(exist_ok=True,parents=True)
    if not dst.exists():
        r=requests.get('https://raw.githubusercontent.com/'+FILES[name],timeout=35)
        r.raise_for_status()
        dst.write_bytes(r.content)
    return hashlib.sha256(dst.read_bytes()).hexdigest()+'  '+name+'.py'

def check(root):
    base=folder(root)
    lines=Path(__file__).with_name('cross_sources.sha256').read_text().splitlines()
    assert len(lines)==len(FILES)
    for line in lines:
        sha,name=line.split()
        assert hashlib.sha256((base/name).read_bytes()).hexdigest()==sha,name
    return base
if __name__=='__main__':
    root=Path(sys.argv[1])
    with ThreadPoolExecutor(4) as pool:
        out='\n'.join(pool.map(lambda f:pull(root,f),FILES))+'\n'
    loc=Path(__file__).with_name('cross_sources.sha256')
    if loc.exists():assert loc.read_text()==out
    else:loc.write_text(out,encoding='ascii',newline='\n')
    check(root);print(len(FILES),'pinned files OK')
