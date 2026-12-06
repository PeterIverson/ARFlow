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


def render_video(meshes, key, action, renderer, savepath, background, num_person, cam=(0.75, 0.75, 0, 0.10), color=[0.11, 0.53, 0.8]):
    writer = imageio.get_writer(savepath, fps=30)
    # center the first frame
    print(meshes.shape, meshes[0].shape, meshes[0].mean(axis=0).shape)
    mean_value = meshes[0,:,0:3].mean(axis=0)
    for ii in range(num_person):
        meshes[:,:,3*ii:3*ii+3] = meshes[:,:,3*ii:3*ii+3] - mean_value
    imgs = []
    for mesh in tqdm(meshes, desc=f"Visualize {key}, action {action}"):
        img = renderer.render(background, mesh, cam, color=color)
        imgs.append(img)
        # show(img)

    imgs = np.array(imgs)
    masks = ~(imgs/255. > 0.96).all(-1)

    coords = np.argwhere(masks.sum(axis=0))
    y1, x1 = coords.min(axis=0)
    y2, x2 = coords.max(axis=0)

    for cimg in imgs[:, y1:y2, x1:x2]:
        writer.append_data(cimg)
    writer.close()

def get_rotation(view):
    theta = - view * np.pi/4
    # axis = torch.tensor([0, 1, 0], dtype=torch.float)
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
                "jointstype": 'vertices',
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
    # print("cmo shape", cmo.shape) # (260, 56, 6, 60)
    # print("data shape", data.shape) # (260, 56, 6, 60)
    data = np.concatenate((cmo, data), axis=2)
    data = gaussian_filter1d(data, sigma=3, axis=-1)
    # print(data.shape) # (260, 56, 12, 60)
    param2xyz.update({'num_person': num_person})
    frame_ix = range(60)
    ret_xyzs = []
    ret_actions = []
    for ind in range(data.shape[0]):
        ret = to_torch(data[ind])
        # print(ret.shape) # torch.Size([56, 12, 60])
        # print(ret.unsqueeze(0).shape) # torch.Size([1, 56, 12, 60])
        mask = torch.ones((1, ret.shape[-1]), dtype=torch.bool).cuda()
        ret_xyz = rot2xyz(ret.unsqueeze(0).cuda(), mask, **param2xyz) 
        # print(ret_xyz.shape) # torch.Size([1, 10475, 6, 60])
        ret_xyzs.append(ret_xyz)
        ret_actions.append(action_text[ind])
        # breakpoint()
    return ret_xyzs, ret_actions


# 假设 mesh1 和 mesh2 是两个形状为 [1, 10475, 3, 60] 的 PyTorch 张量
# 这里我们假设 mesh1 和 mesh2 的顶点坐标是相对于世界坐标系的
def compute_overlapping_volume_pymesh(mesh1, mesh2):
    # 初始化重叠体积列表
    total_overlapping_volume = 0
    total_nums = 0
    all_overlapping_volume = torch.zeros(mesh1.size(3), dtype=torch.float32)
    face = get_smplx_faces()
    # print(face)
    # 遍历每一帧
    for t in range(mesh1.size(3)):
        print("t:", t)
        vertices1 = mesh1[:, :, :, t].squeeze(0)
        vertices2 = mesh2[:, :, :, t].squeeze(0)

        # 将顶点转换为 trimesh 格式
        # print(vertices1.shape)
        # mesh1_t = trimesh.Trimesh(vertices=vertices1.cpu(), faces=face, process=False)
        # mesh2_t = trimesh.Trimesh(vertices=vertices2.cpu(), faces=face, process=False)
        mesh1_t = pymesh.form_mesh(vertices=vertices1.cpu(), faces=face)
        mesh2_t = pymesh.form_mesh(vertices=vertices2.cpu(), faces=face)
        # print("type:", type(mesh1_t)) # <class 'pymesh.Mesh.Mesh'>

        # 计算两个网格的交集（Intersection）
        intersection = pymesh.boolean(mesh1_t, mesh2_t, operation="intersection")

        # 计算交集的体积
        overlap_volume = intersection.volume

        if overlap_volume == 0.0:
            total_nums = total_nums + 1

        # print(f"重叠部分的体积为: {overlap_volume}")
        all_overlapping_volume[t] = overlap_volume
        total_overlapping_volume = total_overlapping_volume + overlap_volume
        # print("当前帧的交叉体积", overlap_volume)
    return total_overlapping_volume, total_nums

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path")
    # parser.add_argument("--savefolder")
    parser.add_argument("--num_person")
    parser.add_argument("--setting", default='mdm', choices=['mdm', 'cmdm'], type=str,
                       help="Use mdm mode for interactive motion generation or cmdm for conditional motion generation")
    parser.add_argument("--body_model", default='smpl', choices=['smpl', 'smplx'], type=str,
                       help="Use SMPL model or SMPl-X model.")
    opt = parser.parse_args()
    data_path = opt.data_path
    num_person = int(opt.num_person)

    output, actions = get_sample(data_path, num_person, opt.body_model)

    overlapping_volume = 0
    nums = 0

    print(len(output))
    for ind in range(0, len(output)):
        vidmeshes = output[ind].squeeze() # [6890, 3, 60]
        # print("vidmeshes shape", vidmeshes.shape) torch.Size([10475, 6, 60]) 2 person

        action = actions[ind]
        # print("vidmeshes ", vidmeshes.shape)
        # meshes = vidmeshes.transpose(2, 0, 1)
        meshes = vidmeshes.unsqueeze(dim=0)
        # meshes = vidmeshes
        # print("meshes shape", meshes.shape) # torch.Size([1, 10475, 6, 60])
        # meshes = torch.permute(vidmeshes, (2, 0, 1)).cpu()
        # [1, 10475, 6, 60] 的 PyTorch 张量
        mesh1 = meshes[:,:,:3,:]
        mesh2 = meshes[:,:,3:,:]
        #[1, 10475, 6, 60] 的 PyTorch 张量
        # print("mesh1:",mesh1.shape) #torch.Size([1, 10475, 3, 60])
        # print("mesh2:",mesh2.shape) #torch.Size([1, 10475, 3, 60])

        # [1, 10475, 3, 60] 的 PyTorch 张量
        total_overlapping_volume, total_nums = compute_overlapping_volume_pymesh(mesh1, mesh2)
        overlapping_volume = overlapping_volume + total_overlapping_volume
        nums = nums + total_nums
        # meshes: [T, 6890, 3]
        # print(meshes.shape) #torch.Size([60, 10475, 6])
    num_frames = 60
    num_samples = 260
    print("mean intersection volume:", overlapping_volume/(num_frames * num_samples))
    print("mean intersection frequency:", 1 - nums/(num_frames * num_samples))

if __name__ == "__main__":
    main()
