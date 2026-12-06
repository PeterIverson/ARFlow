# Before training, you need to set up the `dataset` and SMPL-X model folder `models/smplx`
### NTU RGB+D 120 ###
CUDA_VISIBLE_DEVICES=0 python -m src.train.train_stgcn --dataset ntu120_2p_smplx --pose_rep rot6d --num_epochs 100 --snapshot 10 --batch_size 64 --lr 0.0001 --num_frames 60 --sampling conseq --sampling_step 1 --glob --translation --folder recognition_training/ntu_smplx --datapath /data/ARFlow/dataset/ntu/xsub.train.h5 --num_person 2 --body_model smplx
### Chi3D ###
# CUDA_VISIBLE_DEVICES=0 python -m src.train.train_stgcn --dataset chi3d --pose_rep rot6d --num_epochs 100 --snapshot 10 --batch_size 64 --lr 0.0001 --num_frames 150 --sampling conseq --sampling_step 1 --glob --translation --folder recognition_training/chi3d_smplx --datapath /data/ARFlow/dataset/chi3d/chi3d_smplx_train.h5 --num_person 2 --body_model smplx
