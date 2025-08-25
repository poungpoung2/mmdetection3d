import torch
from functools import reduce
import numpy as np
from .gaussian_utils import inverse_sigmoid, build_covariance_from_scaling_rotation
from torch import nn
import os
import gsplat

class GaussianModule:
    def setup(self):
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, 
            cfg,
            voxel_size=(0.075,0.075,0.2)    
        ):
        self.cfg = cfg
        self.feat_dim = cfg.feat_dim
        self.n_offsets = cfg.n_offsets
        self.device = cfg.device
        self.num_camera = cfg.num_camera
        
        self.voxel_size = torch.tensor(voxel_size).view(1,1,3)

        self.mlp_feature_bank = nn.Sequential(
            nn.Linear(4, self.feat_dim),
            nn.ReLU(),
            nn.Linear(self.feat_dim, 3),
            nn.Softmax(dim=-1)
        ).to(self.device)

        self.cam_embedding = nn.Embedding(self.num_camera, self.feat_dim).to(self.device)

        self.mlp_offset = nn.Sequential(
            nn.Linear(self.feat_dim + 4, self.feat_dim), nn.ReLU(True),
            nn.Linear(self.feat_dim, 3 * self.n_offsets), nn.Tanh()
        ).to(self.device)

        self.mlp_oppacity = nn.Sequential(
            nn.Linear(4, self.feat_dim),
            nn.ReLU(),
            nn.Linear(self.feat_dim, self.n_offsets),
            nn.Tanh()
        ).to(self.device)


        self.mlp_cov = nn.Sequential(
            nn.Linear(self.feat_dim + 4, self.feat_dim),
            nn.ReLU(True),
            nn.Linear(self.feat_dim, 7 * self.n_offsets),
        ).to(self.device)

        self.mlp_color = nn.Sequential(
            nn.Linear(self.feat_dim + 4 + self.appearance_dim, self.feat_dim),
            nn.ReLU(True),
            nn.Linear(self.feat_dim, 3 * self.n_offsets),
            nn.Sigmoid()
        ).to(self.device)

    def eval(self):
        self.mlp_feature_bank.eval()
        self.mlp_oppacity.eval()
        self.mlp_cov.eval()
        self.mlp_color.eval()

    def train(self):
        self.mlp_feature_bank.train()
        self.mlp_oppacity.train()
        self.mlp_cov.train()
        self.mlp_color.train()

    def get_gaussian_params(self):
        return {
            'mlp_feature_bank': self.mlp_feature_bank.parameters(),
            'mlp_oppacity': self.mlp_oppacity.parameters(),
            'mlp_cov': self.mlp_cov.parameters(),
            'mlp_color': self.mlp_color.parameters(),
            'cam_embedding': self.cam_embedding.parameters()
        }

    def get_color(self, feat):
        return self.mlp_color(feat)
    
    def get_offsets(self, feat):
        return self.mlp_offset(feat)

    def get_cov(self, feat):
        return self.mlp_cov(feat)

    def get_opacity(self, feat):
        return self.mlp_oppacity(feat)

    def get_gaussians(self, feats, cords, sizes, cam_id, cam_origin):
        """
        Args
        feats:        [M, C]   per-voxel features (after VFE/mean reduce)
        cords:  [M, 3]   voxel centers in *meters* (NOT indices)
        cam_id:       int or LongTensor[M]  camera id(s)
        cam_origin:   [3] or [M,3] camera center in same coord frame as cords

        Returns dict with:
        mu:      [M, K, 3]
        scales:  [M, K, 3]
        rot:     [M, K, 4]  (unit quaternion)
        rgb:     [M, K, 3]
        opacity: [M, K, 1]
        """
        M = feats.shape[0]
        K = self.n_offsets

        # ---- view geometry: dir + distance (for conditioning) ----
        if cam_origin.dim() == 1:
            view_dir = cords - cam_origin.view(1, 3)
        else:
            view_dir = cords - cam_origin
        view_dist = view_dir.norm(dim=1, keepdim=True)
        view_dir = view_dir / (view_dist + 1e-8)                     # [M,3]
        view_feat = torch.cat([view_dir, view_dist], dim=1)              # [M,4]

        bank_weight = self.get_featurebank_mlp(view_feat).unsqueeze(dim=1) # [n, 1, 3]

        ## multi-resolution feat
        feats = feats.unsqueeze(dim=-1)
        feats = feats[:,::4, :1].repeat([1,4,1])*bank_weight[:,:,:1] + \
            feats[:,::2, :1].repeat([1,2,1])*bank_weight[:,:,1:2] + \
            feats[:,::1, :1]*bank_weight[:,:,2:]
        feats = feats.squeeze(dim=-1) # [n, c] n个锚点 c个特征维度
   
        united_features = torch.cat([feats, view_feat], dim=1)  # [M, C+4]

        offsets = self.mlp_offset(united_features).view(M, K, 3).tanh()         # [-1,1]
        xys  = cords.view(M, 1, 3) + 0.5 * sizes * offsets                       # [M,K,3]

        cov = self.mlp_cov(united_features).view(M, K, 7)
        delta_log_s = cov[..., :3]                                   # [M,K,3]
        quat = cov[..., 3:]                                          # [M,K,4]
        rot = self.rotation_activation(quat)                         # normalize quat

        # Semi-fixed scales around 0.5 * voxel_size, with clamped residuals
        base_log = torch.log(0.5 * sizes.expand(M, K, 3))
        log_s = (base_log + 0.5 * delta_log_s).clamp_(
            min=np.log(0.01), max=np.log(1.0)
        )
        scales = torch.exp(log_s)                                    # [M,K,3]

    
        cam_id = torch.full((M,), cam_id, device=self.device, dtype=torch.long)
        cam_emb = self.cam_embedding(cam_id)                     # [M, A]
        color_in = torch.cat([feats, united_features, cam_emb], dim=1)     # [M, C+4+A]
        
        colors = self.mlp_color(color_in).view(M, K, 3)                 # [M,K,3] in [0,1]

        op_logits = self.mlp_opacity(united_features)                          # [M, K]
        opacity = self.opacity_activation(op_logits).view(M, K, 1)   # [M,K,1]

        return {
            "xyz": xys,            # [M,K,3]
            "scales": scales,      # [M,K,3]
            "rot": rot,            # [M,K,4]
            "rgb": colors,         # [M,K,3]
            "opacity": opacity      # [M,K,1]
        }

    