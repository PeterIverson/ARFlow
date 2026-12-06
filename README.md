<div align="center">

# ARFlow: Human Action-Reaction Flow Matching with Physical Guidance
<p align="center">
  <a href='https://arxiv.org/abs/2503.16973v3'><img src='https://img.shields.io/badge/arXiv-2503.16973-b31b1b.svg'></a><a href='https://arxiv.org/pdf/2503.16973v3'><img src='https://img.shields.io/badge/Paper-PDF-yellow?style=flat&logo=arXiv&logoColor=yellow'></a><a href='https://arflow2025.github.io/'><img src='https://img.shields.io/badge/Project-Page-blue'></a><a href="" target='_blank'><img src="https://visitor-badge.laobi.icu/badge?page_id=PeterIverson.ARFlow&left_color=gray&right_color=orange"></a>
</p>

</div>

This repository contains the official implementation of "ARFlow: Human Action-Reaction Flow Matching with Physical Guidance".

## 🔍 Overview

ARFlow enables 3D digital humans to interact with users in real-time. We propose Human Action-Reaction Flow Matching (ARFlow), which directly establishes a mapping between the action and reaction distribution.  The new modeling paradigm is simple and effective, requiring only minor code modifications to significantly enhance the performance and computational efficiency of diffusion-based methods. Moreover, our sampling process is further guided by our efficient reprojection guidance method which is a general algorithm that can incorporate various physical constraints.

<img src="assets/teaser.png" alt="teaser" width="100%">

## 📣News
- [2026.12.07] We release the checkpoints.
- [2026.12.06] We release the training, inference and evaluation code.
- [2025.03.22] We release the paper and project page of ARFlow.

## 🌟System Framework

<img src="assets/framework.png" alt="framework" width="100%">

To demonstrate the effectiveness of our method, our code is based on [ReGenNet](https://github.com/liangxuy/ReGenNet) — A diffusion-based online human action-reaction generation method,  to ensure a sufficiently fair comparison.

## 🛠️Environment Setup

1. First, please clone the repository by the following command:

   ```
   git clone https://github.com/PeterIverson/ARFlow
   cd ARFlow
   ```

2. Setup the environment

   <details>
     <summary>1. Setup the conda environment with the following commands:</summary>


     * Install ffmpeg (if not already installed)
    
       ```
       sudo apt update
       sudo apt install ffmpeg
       ```
    
     * Setup conda environment
    
       ```
       conda env create -f environment.yml
       conda activate arflow
       python -m spacy download en_core_web_sm
       pip install git+https://github.com/openai/CLIP.git
       ```
    
     * Install mpi4py (multiple GPUs)
    
       ```
       sudo apt-get install libopenmpi-dev openmpi-bin
       pip install mpi4py
       ```
    
       </details>

   We also provide a Dockerfile (docker/Dockerfile) if you want to build your own docker environment.

## 📦Pretrained Models and Required Files

* You can download the pretrained models of the NTU dataset at [Hugging Face](https://huggingface.co/jskuba/ARFlow) and move them to `save` folder to reproduce the results.
* You need to download the action recognition models at [Google drive](https://drive.google.com/drive/folders/1oi1LCNMz3bQoiOktUEeyZRVb6VXEFohP?usp=sharing) and move them to `recognition_training` for evaluation.
* Download the SMPL neutral models from the [SMPL website](https://smpl.is.tue.mpg.de/) and the SMPL-X models from the [SMPL-X website](https://smpl-x.is.tue.mpg.de/) and then move them to `body_models/smpl` and `body_models/smplx`. We also provide a copy [here](https://drive.google.com/drive/folders/1OSLli1j7EBk79tvWk0Ep_adbCM20k8ZV?usp=sharing) for the convenience.

## 🗃️Data Preparation

### NTU RGB+D 120

Since the license of NTU RGB+D 120 dataset does not allow us to distribute its data and annotations, we cannot release the processed NTU RGB+D 120 dataset publicly. If someone is interested at the processed data, please email [the author](liangxuy96@gmail.com).

### Chi3D

You can download the original dataset [here](https://ci3d.imar.ro/download) and the actor-reactor order annotations [here](https://drive.google.com/file/d/1OvdOGgH1JpVL7viTgPOKHzJSVRB3NczN/view?usp=sharing).

You can also download the processed dataset at [Google Drive](https://drive.google.com/drive/folders/1wPStrZgZaOa42ilADZRvv-_U7gBNjQEr?usp=sharing) and put them under the folder of `dataset/chi3d`.

### InterHuman

You can download the original dataset [here](https://tr3e.github.io/intergen-page/) and the actor-reactor order annotations [here](https://drive.google.com/file/d/10nLfK4uYNblHUhFXKHZWIbFvnRr7G805/view?usp=sharing) and put them under the folder of `dataset/interhuman`.


## 🔄Training

We provide the script to train the model of the `online` and `unconstrained` setting for human action-reaction synthesis on the `NTU120-AS` dataset. `--arch`, `--unconstrained`,`--dataset` can be customized for different settings and  `--dynamic` can be customized for different methods.

* Training with 1 GPU:

  ```
  # NTU RGB+D 120 Dataset
  python -m train.train_mdm --setting cmdm --save_dir save/cmdm/ntu_smplx --dataset ntu --cond_mask_prob 0 --num_person 2 --layers 8 --num_frames 60 --arch online --overwrite --pose_rep rot6d --body_model smplx --data_path PATH/TO/xsub.train.h5 --train_platform_type TensorboardPlatform --vel_threshold 0.03 --unconstrained --batch_size 32 --dynamic flow
  ```

  ```
  # Chi3D dataset
  python -m train.train_mdm --setting cmdm --save_dir save/cmdm/chi3d_smplx --dataset chi3d --cond_mask_prob 0 --num_person 2 --layers 8 --num_frames 150 --arch online --overwrite --pose_rep rot6d --body_model smplx --data_path PATH/TO/chi3d_smplx_train.h5 --train_platform_type TensorboardPlatform --vel_threshold 0.01 --unconstrained --dynamic flow
  ```

* Training with multiple GPUs (4 GPUs in the example):

  ```
  mpiexec -n 4 --allow-run-as-root python -m train.train_mdm --setting cmdm --save_dir save/cmdm/ntu_smplx --dataset ntu --cond_mask_prob 0 --num_person 2 --layers 8 --num_frames 60 --arch online --overwrite --pose_rep rot6d --body_model smplx --data_path PATH/TO/xsub.train.h5 --train_platform_type TensorboardPlatform --vel_threshold 0.03 --unconstrained --dynamic flow
  ```

## 📝Evaluation

### Evaluation of Motion Metrics

For the action recognition model, you can 

1. Directly download the trained action recognition model [here](https://drive.google.com/drive/folders/1oi1LCNMz3bQoiOktUEeyZRVb6VXEFohP?usp=sharing);

2. Or you can train your action recognition model:

   The code of training the action recognition model is based on the [ACTOR](https://github.com/Mathux/ACTOR) repository.

   <details>
     <summary>Commands for training your own action recognition model:</summary>


     ```python
     cd actor-x;
     # Before training, you need to set up the `dataset` and SMPL-X model folder `models/smplx`
     ### NTU RGB+D 120 ###
     python -m src.train.train_stgcn --dataset ntu120_2p_smplx --pose_rep rot6d --num_epochs 100 --snapshot 10 --batch_size 64 --lr 0.0001 --num_frames 60 --sampling conseq --sampling_step 1 --glob --translation --folder recognition_training/ntu_smplx --datapath PATH/TO/xsub.train.h5 --num_person 2 --body_model smplx
       
     ### Chi3D ###
     python -m src.train.train_stgcn --dataset chi3d --pose_rep rot6d --num_epochs 100 --snapshot 10 --batch_size 64 --lr 0.0001 --num_frames 150 --sampling conseq --sampling_step 1 --glob --translation --folder recognition_training/chi3d_smplx --datapath PATH/TO/chi3d_smplx_train.h5 --num_person 2 --body_model smplx
     ```

   </details>

The following script will evaluate the trained model of `PATH/TO/model_XXXX.pt`, the `rec_model_path` is the action recognition model. The results will be written to `PATH/TO/evaluation_results_XXXX_full.yaml`. We use `ddim5` to accelerate the evaluation process.

```
python -m eval.eval_cmdm --model_path PATH/TO/model_XXXX.pt  --eval_mode full --rec_model_path PATH/TO/checkpoint_0100.pth.tar --use_ddim --timestep_respacing ddim5 --batch_size 32 --dynamic flow
```

If you want to use reprojection guidance method to incorporate various physical constraints (e.g. Body Penetration Loss), you can add  `--use_guidance` and design the loss function you want in the  `diffusion/condition_method.py` file.

```
python -m eval.eval_cmdm --model PATH/TO/model_XXXX.pt --eval_mode full --rec_model_path PATH/TO/checkpoint_0100.pth.tar --use_ddim --timestep_respacing ddim5 batch_size 32 --dynamic flow --use_guidance
```

###  Evaluation of Physical Metrics

1. Generate the samples, and the results will be saved to `results.npy`.

   ```
   python -m sample.cgenerate --model_path PATH/TO/model_XXXX.pt --action_file assets/action_names_XXX.txt --num_repetitions 10 --dataset ntu --body_model smplx --num_person 2 --pose_rep rot6d --data_path PATH/TO/xsub.test.h5 --output_dir XXX --use_ddim --timestep_respacing ddim5 batch_size 32 --dynamic flow
   ```

   If you want to use reprojection guidance method to incorporate various physical constraints (e.g. Body Penetration Loss), you can add  `--use_guidance` and design the loss function you want in the  `diffusion/condition_method.py` file.

   ```
   python -m sample.cgenerate --model_path PATH/TO/model_XXXX.pt --action_file assets/action_names_XXX.txt --num_repetitions 10 --dataset ntu --body_model smplx --num_person 2 --pose_rep rot6d --data_path PATH/TO/xsub.test.h5 --output_dir XXX --use_ddim --timestep_respacing ddim5 batch_size 32 --dynamic flow --use_guidance
   ```

2. Calculate physical metrics

   Install additional dependencies [PyMesh](https://pymesh.readthedocs.io/en/latest/installation.html)

   ```
   git clone https://github.com/PyMesh/PyMesh.git
   cd PyMesh
   git submodule update --init
   export PYMESH_PATH=`pwd`
   ./setup.py install
   pip install trimesh
   ```
   
   ```
   python -m render.volume --data_path PATH/TO/results.npy --num_person 2 --setting cmdm --body_model smplx
   ```

### Evaluation of  Visualization

1. First, generate samples as described above.

2. Render the results

   Install additional dependencies

   ```
   pip install trimesh
   pip install pyrender
   pip install imageio-ffmpeg
   ```

   ```
   python -m render.crendermotion --data_path PATH/TO/results.npy --num_person 2 --setting cmdm --body_model smplx
   ```

## License

Note that our code depends on other libraries, including CLIP, SMPL, SMPL-X, PyTorch3D, PyMesh, and uses datasets that each have their own respective licenses that must also be followed.

## 📝 Citation

If you find our work useful, please consider citing:

```bibtex
@article{jiang2025arflow,
  	title={ARFlow: Human Action-Reaction Flow Matching with Physical Guidance},
    author={Jiang, Wentao and Wang, Jingya and Ji, Kaiyang and Jia, Baoxiong and Huang, Siyuan and Shi, Ye},
    journal={arXiv preprint arXiv:2503.16973},
    year={2025}
}
```

