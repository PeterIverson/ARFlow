import numpy as np
import imageio
import os
import torch
import argparse
from tqdm import tqdm
from .renderer import get_renderer
import utils.rotation_conversions as geometry
from utils.misc import to_torch
from model.rotation2xyz import Rotation2xyz, Rotation2xyz_x
from scipy.ndimage import gaussian_filter1d
import pymesh
import trimesh

SMPLX_MODEL_DIR = "/data/ARFlow/body_models/smplx"

def get_smplx_faces():
    return np.load(os.path.join(SMPLX_MODEL_DIR, "smplxfaces.npy"))

def get_rotation(theta=np.pi/3):
    axis = torch.tensor([0, 1, 0], dtype=torch.float)
    axisangle = theta*axis
    matrix = geometry.axis_angle_to_matrix(axisangle)
    return matrix.numpy()

def get_rotation(view):
    theta = - view * np.pi/4
    axis = torch.tensor([1, 0, 0], dtype=torch.float)
    axisangle = theta*axis
    matrix = geometry.axis_angle_to_matrix(axisangle)
    return matrix

def get_sample(data_path, num_person, body_model):
    params = {"pose_rep": "rot6d",
            "translation": True,
            "glob": True,
            "jointstype": "a2m",
            "vertstrans": True,
            "num_frames": 60,
            "sampling": "conseq",
            "sampling_step": 1}
    param2xyz = {"pose_rep": 'rot6d',
                "glob_rot": [3.141592653589793, 0, 0],
                "glob": True,
                "jointstype": body_model,
                "translation": True,
                "vertstrans": True,
                "num_person": 1, 
                "fixrot": False}
    if body_model == 'smpl':
        rot2xyz = Rotation2xyz(device='cuda')
    elif body_model == 'smplx':
        rot2xyz = Rotation2xyz_x(device='cuda')

    data = np.load(data_path, allow_pickle=True)
    action_text = data.item()['text']
    cmo  = data.item()['cmotion']
    data = data.item()['output'] # (1, 25, 6, 60)
    data = np.concatenate((cmo, data), axis=2)
    data = gaussian_filter1d(data, sigma=3, axis=-1)
    param2xyz.update({'num_person': num_person})
    frame_ix = range(60)
    ret_xyzs = []
    ret_actions = []
    for ind in range(data.shape[0]):
        ret = to_torch(data[ind])
        mask = torch.ones((1, ret.shape[-1]), dtype=torch.bool).cuda()
        ret_xyz = rot2xyz(ret.unsqueeze(0).cuda(), mask, **param2xyz) 
        ret_xyzs.append(ret_xyz)
        ret_actions.append(action_text[ind])
    return ret_xyzs, ret_actions

def compute_foot_horizontal_displacement(meshes, body_model='smplx'):
    """
    计算脚部帧之间的水平位移平均值
    
    Args:
        meshes: 形状为 [1, num_vertices, 3 * num_person, frames] 的张量
        body_model: 身体模型类型 ('smpl' 或 'smplx')
    
    Returns:
        avg_displacement: 所有样本人的平均脚部水平位移
    """
    num_person = meshes.shape[2] // 3
    print("计算人物数量：", num_person)
    
    # 根据身体模型定义脚部关节索引
    if body_model == 'smplx':
        # SMPL-X 模型的脚部关节索引
        l_ankle_idx, r_ankle_idx, l_foot_idx, r_foot_idx = 7, 8, 10, 11
    elif body_model == 'smpl':
        # SMPL 模型的脚部关节索引
        l_ankle_idx, r_ankle_idx, l_foot_idx, r_foot_idx = 7, 8, 10, 11
    else:
        raise ValueError(f"不支持的body_model: {body_model}")
    
    relevant_joints = [l_ankle_idx, l_foot_idx, r_ankle_idx, r_foot_idx]
    
    all_person_displacements = []
    
    for person_idx in range(num_person):
        # 提取当前人的关节坐标 [1, num_vertices, 3, frames]
        person_mesh = meshes[:, :, 3*person_idx:3*person_idx+3, :]
        
        # 提取脚部关节坐标 [1, 4, 3, frames]
        foot_joint_xyz = person_mesh[:, relevant_joints, :, :]
        
        # 计算水平位移 (只考虑x和z坐标)
        # foot_joint_xyz[:, :, [0, 2], 1:] - foot_joint_xyz[:, :, [0, 2], :-1] 形状: [1, 4, 2, frames-1]
        foot_joint_vel = torch.linalg.norm(
            foot_joint_xyz[:, :, [0, 2], 1:] - foot_joint_xyz[:, :, [0, 2], :-1], 
            dim=2
        )  # 形状: [1, 4, frames-1]
        
        # 计算所有脚部关节和所有帧的平均位移
        avg_displacement_per_person = foot_joint_vel.mean().item()
        all_person_displacements.append(avg_displacement_per_person)
    
    # 返回所有样本人的平均位移
    return np.mean(all_person_displacements)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path")
    parser.add_argument("--num_person")
    parser.add_argument("--setting", default='mdm', choices=['mdm', 'cmdm'], type=str,
                       help="Use mdm mode for interactive motion generation or cmdm for conditional motion generation")
    parser.add_argument("--body_model", default='smpl', choices=['smpl', 'smplx'], type=str,
                       help="Use SMPL model or SMPl-X model.")
    opt = parser.parse_args()
    data_path = opt.data_path
    num_person = int(opt.num_person)

    output, actions = get_sample(data_path, num_person, opt.body_model)

    all_sample_displacements = []
    
    print(f"处理 {len(output)} 个样本...")
    for ind in range(len(output)):
        # print("output shape:", output[ind].shape) # torch.Size([1, 55, 6, 60])
        # vidmeshes = output[ind].squeeze()  # [num_vertices, 3 * num_person, frames]
        
        # 添加批次维度 [1, num_vertices, 3 * num_person, frames]
        # meshes = vidmeshes.unsqueeze(dim=0)
        meshes = output[ind][:,:,3:6,:]
        # 计算当前样本的脚部水平位移平均值
        avg_displacement = compute_foot_horizontal_displacement(meshes, opt.body_model)
        all_sample_displacements.append(avg_displacement)
        
        action = actions[ind]
        print(f"样本 {ind} (动作: {action}): 平均脚部水平位移 = {avg_displacement:.6f}")
    
    # 计算所有样本的平均值
    final_avg_displacement = np.mean(all_sample_displacements)
    print(f"\n所有样本的平均脚部水平位移: {final_avg_displacement:.6f}")

if __name__ == "__main__":
    main()