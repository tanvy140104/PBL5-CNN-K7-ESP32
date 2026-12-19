from pathlib import Path
import sys,json,time,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from data import HomeFireDataset
from k7_fpn import build_model,initialize_from_k7
config=json.loads((Path(__file__).parent/'config.json').read_text())
torch.set_num_threads(4)
source=torch.load(ROOT/'outputs/experiments/after12_manual_03/HF-014/best.pt',map_location='cpu',weights_only=True)
model=build_model(config);migration=initialize_from_k7(model,source);del source
model.cuda().train()
for module in model.modules():
 if isinstance(module,torch.nn.BatchNorm2d):module.eval()
dataset=HomeFireDataset('train');samples=[dataset[i] for i in range(config['batch_size'])]
images=[image.cuda() for image,target in samples];targets=[{k:v.cuda() for k,v in target.items()} for image,target in samples]
torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
losses=model(images,targets);loss=sum(losses.values());loss.backward();torch.cuda.synchronize()
report={'batch_size':config['batch_size'],'all_existing_tensors_migrated':True,'new_tensor_count':migration['new_tensors'],'loss':float(loss.detach()),
 'finite_loss':bool(torch.isfinite(loss)),'CUDA_peak_MiB':round(torch.cuda.max_memory_allocated()/1024**2),
 'first_training_step_seconds':round(time.perf_counter()-began,2),'no_pretrained':True}
assert report['finite_loss']
(root_path:=ROOT/'improvement/probe_result.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2),flush=True)
