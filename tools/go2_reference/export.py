"""Export a Go2 225D Blind Actor with embedded normalizer and Tanh."""
import argparse
import json
from pathlib import Path
import torch
from go2w_supermimic.core.policy import load_actor,actor_observation_schema


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    if args.output.exists() or args.output.with_suffix('.json').exists():
        p.error('Choose a new export path')
    ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=load_actor(ckpt)
    sample=torch.randn(2,225)
    if args.output.suffix=='.onnx':
        torch.onnx.export(model,sample,str(args.output),input_names=['history'],output_names=['action'],
                          dynamic_axes={'history':{0:'batch'},'action':{0:'batch'}},opset_version=17)
    elif args.output.suffix=='.pt':
        traced=torch.jit.trace(model,sample)
        torch.testing.assert_close(traced(sample),model(sample))
        traced.save(str(args.output))
    else:p.error('Expected .onnx or .pt export')
    args.output.with_suffix('.json').write_text(json.dumps(dict(observation_schema=actor_observation_schema(model.history,False),
        action_names=[f'{leg}_{joint}_joint' for leg in ('FL','FR','RL','RR') for joint in ('hip','thigh','calf')],
        dt=.02,input_dim=225,output_dim=12),indent=2)+'\n')


if __name__=='__main__':
    main()
