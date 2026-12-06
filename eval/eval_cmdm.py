"""
Generate a large batch of image samples from a model and save them as a large
numpy array. This can be used to produce samples for FID evaluation.
"""
import os
import torch
import re

from utils import dist_util
from model.cfg_sampler import ClassifierFreeSampleModel
from data_loaders.get_data import get_dataset_loader
from eval.a2m.tools import save_metrics
from utils.parser_util import evaluation_parser
from utils.fixseed import fixseed
from utils.model_util import create_model_and_diffusion, load_model_wo_clip
import math

def evaluate(args, model, diffusion, data, rec_model_path, setting, acc_only, auto_regressive=False):
    scale = None
    if args.guidance_param != 1:
        model = ClassifierFreeSampleModel(model)  # wrapping model with the classifier-free sampler
        scale = {
            'action': torch.ones(args.batch_size) * args.guidance_param,
        }
    model.to(dist_util.dev())
    model.eval()  # disable random masking

    folder, ckpt_name = os.path.split(args.model_path)
    if args.dataset == "ntu" or args.dataset == 'chi3d':
        from eval.a2m.stgcn_eval import evaluate
        print("setting:", setting)
        eval_results = evaluate(args, model, diffusion, data, rec_model_path, setting, acc_only, auto_regressive=auto_regressive)
    else:
        raise NotImplementedError("This dataset is not supported.")

    # save results
    iter = int(re.findall('\d+', ckpt_name)[0])
    scale = 1 if scale is None else scale['action'][0].item()
    scale = str(scale).replace('.', 'p')
    auto = 'auto' if auto_regressive else 'not_auto'
    metricname = "evaluation_results_bs{}_iter{}_samp{}_scale{}_a2m_{}_{}_{}.yaml".format(args.batch_size, iter, args.num_samples, scale, auto, args.timestep_respacing, args.eval_mode)
    evalpath = os.path.join(folder, metricname)
    print(f"Saving evaluation: {evalpath}")
    save_metrics(evalpath, eval_results)

    return eval_results


def main():
    args = evaluation_parser()
    fixseed(args.seed)
    dist_util.setup_dist()

    # args.eval_mode = 'debug'
    print(f'Eval mode [{args.eval_mode}]')
    assert args.eval_mode in ['debug', 'full'], f'eval_mode {args.eval_mode} is not supported for dataset {args.dataset}'
    if args.eval_mode == 'debug':
        args.num_samples = 100
        args.num_seeds = 1
        acc_only = True
    elif args.eval_mode == 'full':
        args.num_samples = 1000
        args.num_seeds = 20
        acc_only = False

    if args.dataset == 'ntu':
        num_frames = 60
    elif args.dataset == 'chi3d':
        num_frames = 150

    # Data
    print(args.data_dir)
    data_path = args.data_path
    print(args.dataset)
    print("json data path:", data_path)
    print("batch_size:", args.batch_size)
    print("num_frames:", num_frames)
    print("num person:", args.num_person)
    # data_path = "dataset/chi3d/chi3d_smplx_train.h5"
    data_path = "dataset/ntu/xsub.train.h5"
    print("data path:", data_path)
    data_loader = get_dataset_loader(name=args.dataset, num_frames=num_frames, batch_size=args.batch_size, num_person=args.num_person, data_path=data_path, pose_rep=args.pose_rep,
                                    body_model='smplx', setting='cmdm')

    # Model
    print("dynamic:", args.dynamic)
    if args.dynamic == "diffusion":
        print("creating model and diffusion...")
    elif args.dynamic == "flow":
        print("creating model and flow...")
    print(args.arch)
    if args.arch == "online":
        args.auto_regressive = True
    print("auto regressive:", args.auto_regressive)
    print("use ddim:", args.use_ddim)
    print("use reprojection guidance:", args.use_guidance)
    model, diffusion = create_model_and_diffusion(args, data_loader)

    print(f"Loading checkpoints from [{args.model_path}]...")
    state_dict = torch.load(args.model_path, map_location='cpu')
    load_model_wo_clip(model, state_dict)

    print("split", data_loader.dataset.split) # train
    eval_results = evaluate(args, model, diffusion, data_loader.dataset, args.rec_model_path, setting='cmdm', acc_only=acc_only, auto_regressive=args.auto_regressive)
        
    print("mean:")
    fid_to_print = {k : sum([float(vv) for vv in v])/len(v) for k, v in eval_results['feats'].items() if 'fid' in k and 'gen' in k}
    print(fid_to_print)

    acc_to_print = {k : sum([float(vv) for vv in v])/len(v) for k, v in eval_results['feats'].items() if 'accuracy' in k and 'gen' in k}
    print(acc_to_print)

    div_to_print = {k : sum([float(vv) for vv in v])/len(v) for k, v in eval_results['feats'].items() if 'diversity' in k and 'gen' in k}
    print(div_to_print)

    mul_to_print = {k : sum([float(vv) for vv in v])/len(v) for k, v in eval_results['feats'].items() if 'multimodality' in k and 'gen' in k}
    print(mul_to_print)

    # div2_to_print = {k : sum([float(vv) for vv in v])/len(v) for k, v in eval_results['feats'].items() if 'diversity' in k and 'gt' in k}
    # print(div2_to_print)

    # mul2_to_print = {k : sum([float(vv) for vv in v])/len(v) for k, v in eval_results['feats'].items() if 'multimodality' in k and 'gt' in k}
    # print(mul2_to_print)

    # gt
    print("gt_mean:")
    fid2_to_print = {k : sum([float(vv) for vv in v])/len(v) for k, v in eval_results['feats'].items() if 'fid' in k and 'gt' in k}
    print(fid2_to_print)

    acc2_to_print = {k : sum([float(vv) for vv in v])/len(v) for k, v in eval_results['feats'].items() if 'accuracy' in k and 'gt' in k}
    print(acc2_to_print)

    div2_to_print = {k : sum([float(vv) for vv in v])/len(v) for k, v in eval_results['feats'].items() if 'diversity' in k and 'gt' in k}
    print(div2_to_print)

    mul2_to_print = {k : sum([float(vv) for vv in v])/len(v) for k, v in eval_results['feats'].items() if 'multimodality' in k and 'gt' in k}
    print(mul2_to_print)

    # std
    print("std:")
    fid_to_print_std = {k : 0.4*math.sqrt( sum([ (float(vv) - fid_to_print['fid_gen_test'])**2  for vv in v])/(len(v)-1) ) for k, v in eval_results['feats'].items() if 'fid' in k and 'gen' in k}
    print(fid_to_print_std)

    acc_to_print_std = {k : 0.4*math.sqrt( sum([ (float(vv) - acc_to_print['accuracy_gen_test'])**2  for vv in v])/(len(v)-1) ) for k, v in eval_results['feats'].items() if 'accuracy' in k and 'gen' in k}
    print(acc_to_print_std)

    div_to_print_std = {k : 0.4*math.sqrt( sum([ (float(vv) - div_to_print['diversity_gen_test'])**2  for vv in v])/(len(v)-1) ) for k, v in eval_results['feats'].items() if 'diversity' in k and 'gen' in k}
    print(div_to_print_std)

    mul_to_print_std = {k : 0.4*math.sqrt( sum([ (float(vv) - mul_to_print['multimodality_gen_test'])**2  for vv in v])/(len(v)-1) ) for k, v in eval_results['feats'].items() if 'multimodality' in k and 'gen' in k}
    print(mul_to_print_std)

if __name__ == '__main__':
    main()
