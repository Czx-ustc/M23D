import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np

from vision3d.models.geotransformer import SuperPointMatchingMutualTopk, SuperPointProposalGenerator
from vision3d.ops import (
    back_project,
    batch_mutual_topk_select,
    create_meshgrid,
    index_select,
    pairwise_cosine_similarity,
    point_to_node_partition,
    render,
)

# isort: split
from fusion_module import CrossModalFusionModule
from fusion_module1 import CrossModalFusionModule1
from fusion_module2 import CrossModalFusionModule2
from image_backbone import FeaturePyramid, ImageBackbone
from point_backbone import PointBackbone
from utils import get_2d3d_node_correspondences, patchify
from timm.models.vision_transformer import Block
from timm.models.layers import DropPath, trunc_normal_
from vision3d.ops import mutual_topk_select, pairwise_distance
from torch.autograd import Function
from encoders import *


class Middlelayer(nn.Module):
    def __init__(self,cfg):
        super(Middlelayer, self).__init__()
        self.grl = GRL(cfg)

    def forward(self, x):
        x = self.grl(x)
        return x
    
class SimpleClassifier(nn.Module):
    def __init__(self):
        super(SimpleClassifier, self).__init__()
        self.fc1 = nn.Linear(256, 128)  # 第一个全连接层
        self.fc2 = nn.Linear(128, 64)   # 第二个全连接层
        self.fc3 = nn.Linear(64, 2)     # 输出层
       
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    

    



class GradientReverseFunction(Function):
    """
    重写自定义的梯度计算方式
    """
    @staticmethod
    def forward(ctx, input: torch.Tensor, coeff=1.0) -> torch.Tensor:
        ctx.coeff = coeff
        return input.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.neg() * ctx.coeff, None

class GRL(nn.Module):
    def __init__(self, cfg):
        super(GRL, self).__init__()
        self.coeff = cfg.model.coeff

    def forward(self, input: torch.Tensor):
        return GradientReverseFunction.apply(input, self.coeff)


class PointMAEencoder(nn.Module):
    def __init__(self, cfg, embed_dim=512, depth=8, num_heads=4,
                 mlp_ratio=4., norm_layer=nn.LayerNorm, dim_feedforward=128, dropout=0.1,
                 trans_dim=512):
        super().__init__()
        # Define the transformer argparse
        self.mask_ratio = cfg.model.maskratio_point
        self.trans_dim = trans_dim  # 使用传入的 trans_dim
        self.depth = depth
        self.drop_path_rate = 0.1
        self.num_heads = num_heads
        self.encoder_dims = embed_dim

        # # Transformer encoder layer
        # encoder_layer = out_encoderlayer(
        #     d_model=self.trans_dim,
        #     nhead=self.num_heads,
        #     dim_feedforward=dim_feedforward,
        #     dropout=dropout,
        # )

        # # Transformer blocks
        # self.blocks = out_encoder(encoder_layer=encoder_layer, num_layers=self.depth)

        # Positional embedding
        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.trans_dim),
        )

        # Normalization
        self.norm = nn.LayerNorm(self.trans_dim)
        self.apply(self._init_weights)
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0) 

    def _mask_center_block(self, center, noaug=False):
        '''
            center : B G 3
            --------------
            mask : B G (bool)
        '''
        # skip the mask
        if noaug or self.mask_ratio == 0:
            return torch.zeros(center.shape[:2]).bool()
        # mask a continuous part
        mask_idx = []
        for points in center:
            # G 3
            points = points.unsqueeze(0)  # 1 G 3
            index = random.randint(0, points.size(1) - 1)
            distance_matrix = torch.norm(points[:, index].reshape(1, 1, 3) - points, p=2,
                                         dim=-1)  # 1 1 3 - 1 G 3 -> 1 G

            idx = torch.argsort(distance_matrix, dim=-1, descending=False)[0]  # G
            ratio = self.mask_ratio
            mask_num = int(ratio * len(idx))
            mask = torch.zeros(len(idx))
            mask[idx[:mask_num]] = 1
            mask_idx.append(mask.bool())

        bool_masked_pos = torch.stack(mask_idx).to(center.device)  # B G

        return bool_masked_pos

    def _mask_center_rand(self, center, noaug = False):
        '''
            center : B G 3
            --------------
            mask : B G (bool)
        '''
       
        B, G, _ = center.shape
        # skip the mask
        if noaug or self.mask_ratio == 0:
            return torch.zeros(center.shape[:2]).bool()

        self.num_mask = int(self.mask_ratio * G)

        overall_mask = np.zeros([B, G])
        for i in range(B):
            mask = np.hstack([
                np.zeros(G-self.num_mask),
                np.ones(self.num_mask),
            ])
            np.random.shuffle(mask)
            overall_mask[i, :] = mask
        overall_mask = torch.from_numpy(overall_mask).to(torch.bool)

        return overall_mask.to(center.device) # B G

    def forward(self, y, center, noaug = False):
       
        bool_masked_pos = self._mask_center_rand(center, noaug = noaug) # B G
       
        # bool_masked_pos = self._mask_center_block(center, noaug = noaug)  #可替换

          #  B G C #[4, 32, 384]
        
        batch_size, seq_len, C = y.size()

        y_vis = y[~bool_masked_pos].reshape(batch_size, -1, C)
        masked_center = center[~bool_masked_pos].reshape(batch_size, -1, 3)
        pos = self.pos_embed(masked_center)

        

        # y_vis = self.blocks(y_vis, pos)
        # y_vis = self.norm(y_vis)



       
        #>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
        # transformer
        for blk in self.blocks:
            y_vis = blk(y_vis + pos)   
        y_vis = self.norm(y_vis)

        return y_vis, bool_masked_pos


class PointMAEencoder1(nn.Module):
    def __init__(self, cfg, embed_dim=512, depth=8, num_heads=4,
                 mlp_ratio=4., norm_layer=nn.LayerNorm, dim_feedforward=128, dropout=0.1,
                 trans_dim=512):
        super().__init__()
        # Define the transformer argparse
        self.mask_ratio = cfg.model.maskratio_point
        self.trans_dim = trans_dim  # 使用传入的 trans_dim
        self.depth = depth
        self.drop_path_rate = 0.1
        self.num_heads = num_heads
        self.encoder_dims = embed_dim

        # # Transformer encoder layer
        # encoder_layer = out_encoderlayer(
        #     d_model=self.trans_dim,
        #     nhead=self.num_heads,
        #     dim_feedforward=dim_feedforward,
        #     dropout=dropout,
        # )

        # # Transformer blocks
        # self.blocks = out_encoder(encoder_layer=encoder_layer, num_layers=self.depth)

        # Positional embedding
        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.trans_dim),
        )

        # Normalization
        self.norm = nn.LayerNorm(self.trans_dim)
        self.apply(self._init_weights)
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0) 

    

    def forward(self, y, center, pmask, noaug = False):
       
        # bool_masked_pos = self._mask_center_rand(center, noaug = noaug) # B G
       
        # # bool_masked_pos = self._mask_center_block(center, noaug = noaug)  #可替换

        #   #  B G C #[4, 32, 384]
        
        batch_size, seq_len, C = y.size()

        y_vis = y[~pmask].reshape(batch_size, -1, C)
        masked_center = center[~pmask].reshape(batch_size, -1, 3)
        pos = self.pos_embed(masked_center)

        

        # y_vis = self.blocks(y_vis, pos)
        # y_vis = self.norm(y_vis)



       
        #>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
        # transformer
        for blk in self.blocks:
            y_vis = blk(y_vis + pos)   
        y_vis = self.norm(y_vis)

        return y_vis, pmask










class MAEdecoder(nn.Module):
    """ Masked Autoencoder with VisionTransformer backbone
    """
    def __init__(self, img_size=(480, 640), patch_size=16, in_chans=3,
                 embed_dim=512, depth=24, num_heads=16,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
                 mlp_ratio=4., norm_layer=nn.LayerNorm, norm_pix_loss=False):
        super().__init__()
        
        # MAE decoder specifics
        # self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        # self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches, decoder_embed_dim), requires_grad=False)

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, qk_norm=None, norm_layer=norm_layer)
            for i in range(decoder_depth)])

        self.decoder_norm = norm_layer(decoder_embed_dim)
        # self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * in_chans, bias=True) # decoder to patch
        self.decoder_pred = nn.Linear(decoder_embed_dim, decoder_embed_dim, bias=True) # decoder to patch
        
        

    def random_masking(self, x, mask_ratio):
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))
        
        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]
        
        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        # # embed tokens
        # x = self.decoder_embed(x)

        # append mask tokens to sequence
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # no cls token
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # unshuffle
        x = torch.cat([x[:, :1, :], x_], dim=1)  # append cls token


        # apply Transformer blocks
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)

        # predictor projection
        x = self.decoder_pred(x)

        # remove cls token
        x = x[:, 1:, :]

        return x

    def forward(self, latent, ids_restore):
        pred = self.forward_decoder(latent, ids_restore)  # [N, L, p*p*3]
        return pred
    
def pad_to_patch_multiple(image, patch_size=14):
    # image: (B, C, H, W)
    B, C, H, W = image.shape
    pad_h = (patch_size - H % patch_size) % patch_size
    pad_w = (patch_size - W % patch_size) % patch_size
    padding = (0, pad_w, 0, pad_h)  # left, right, top, bottom
    image_padded = F.pad(image, padding, mode="constant", value=0)
    return image_padded, padding

    
    
class M23D(nn.Module):
    def __init__(self, cfg, img_size=(60, 80), patch_size=5, in_chans=3, 
        embed_dim=512, depth=24, num_heads=8,
        decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4., norm_layer=nn.LayerNorm, norm_pix_loss=False, inum_patch=768,
        iembed_dim=512, idepth=24, inum_heads=8, imlp_ratio=4., inorm_layer=nn.LayerNorm,
        pembed_dim=512, pdepth=24, pnum_heads=8, pmlp_ratio=4., pnorm_layer=nn.LayerNorm,
        drop_rate=0.1, depth1=3):
        super().__init__()

        self.matching_radius_2d = cfg.model.ground_truth_matching_radius_2d
        self.matching_radius_3d = cfg.model.ground_truth_matching_radius_3d
        self.pcd_num_points_in_patch = cfg.model.pcd_num_points_in_patch
        self.imask_ratio = cfg.model.maskratio_image

        # fixed for now
        self.img_h_c = 24
        self.img_w_c = 32
        self.img_num_levels_c = 3
        self.overlap_threshold = 0.3
        self.pcd_min_node_size = 5

        self.trans_dim = 512
        self.group_size =34

        self.img_backbone = ImageBackbone(
            cfg.model.image_backbone.input_dim,
            cfg.model.image_backbone.output_dim,
            cfg.model.image_backbone.init_dim,
            dilation=cfg.model.image_backbone.dilation,
        )

        self.pcd_backbone = PointBackbone(
            cfg.model.point_backbone.input_dim,
            cfg.model.point_backbone.output_dim,
            cfg.model.point_backbone.init_dim,
            cfg.model.point_backbone.kernel_size,
            cfg.model.point_backbone.base_voxel_size * cfg.model.point_backbone.kpconv_radius,
            cfg.model.point_backbone.base_voxel_size * cfg.model.point_backbone.kpconv_sigma,
        )

        self.transformer = CrossModalFusionModule(
            cfg.model.transformer.img_input_dim,
            cfg.model.transformer.pcd_input_dim,
            cfg.model.transformer.output_dim,
            cfg.model.transformer.hidden_dim,
            cfg.model.transformer.num_heads,
            cfg.model.transformer.blocks,
            use_embedding=cfg.model.transformer.use_embedding,
        )

        self.transformer1 = CrossModalFusionModule2(
            cfg.model.transformer.img_input_dim,
            cfg.model.transformer.pcd_input_dim,
            cfg.model.transformer.output_dim1,
            cfg.model.transformer.hidden_dim,
            cfg.model.transformer.num_heads,
            cfg.model.transformer.blocks1,
            use_embedding=cfg.model.transformer.use_embedding,
        )

        self.crosstransformer = CrossModalFusionModule1(
            cfg.model.transformer.img_input_dim,
            cfg.model.transformer.pcd_input_dim,
            cfg.model.transformer.output_dim,
            cfg.model.transformer.hidden_dim,
            cfg.model.transformer.num_heads,
            cfg.model.transformer.blocks,
            use_embedding=cfg.model.transformer.use_embedding,
        )


        self.crosstransformer1 = CrossModalFusionModule1(
            cfg.model.transformer.img_input_dim,
            cfg.model.transformer.pcd_input_dim,
            cfg.model.transformer.output_dim1,
            cfg.model.transformer.hidden_dim,
            cfg.model.transformer.num_heads,
            cfg.model.transformer.blocks1,
            use_embedding=cfg.model.transformer.use_embedding,
        )

        self.maedecoder = MAEdecoder()

        self.p_layer = nn.Conv1d(256,256,kernel_size=1)

        self.i0_conv = nn.Conv2d(
                            in_channels=256,
                            out_channels=256,
                            kernel_size=(24, 32),
                            bias=True
                            )
        nn.init.zeros_(self.i0_conv.bias)#conv2d

        self.i1_conv = nn.Conv2d(
                            in_channels=256,
                            out_channels=256,
                            kernel_size=(12, 16),
                            bias=True
                            )
        nn.init.zeros_(self.i1_conv.bias)#conv2d 

        self.i2_conv = nn.Conv2d(
                            in_channels=256,
                            out_channels=256,
                            kernel_size=(6, 8),
                            bias=True
                            )
        nn.init.zeros_(self.i2_conv.bias)#conv2d 

        self.middlelayer = Middlelayer(cfg)
        self.classifier = SimpleClassifier()


        self.img_pyramid = FeaturePyramid(cfg.model.transformer.output_dim)

        self.coarse_target = SuperPointProposalGenerator(
            cfg.model.coarse_matching.num_targets,
            cfg.model.coarse_matching.overlap_threshold,
        )

        self.coarse_matching = SuperPointMatchingMutualTopk(
            cfg.model.coarse_matching.num_correspondences,
            k=cfg.model.coarse_matching.topk,
            threshold=cfg.model.coarse_matching.similarity_threshold,
        )

        self.linear_layer1 = nn.Linear(4800, 2400).to("cuda:0")
        self.linear_layer2 = nn.Linear(2400, 4800).to("cuda:0")
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pred = nn.Linear(decoder_embed_dim, decoder_embed_dim, bias=True)
         
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)

        self.iblocks = nn.ModuleList([
            Block(iembed_dim, inum_heads, imlp_ratio, qkv_bias=True, norm_layer=inorm_layer)
            for i in range(idepth)])
        self.inorm = inorm_layer(iembed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.ipos_embed = nn.Parameter(torch.zeros(1, inum_patch+1, iembed_dim), requires_grad=False) 

        self.pmask_token = nn.Parameter(torch.zeros(1, 1, 512))
        self.pMAE_encoder = PointMAEencoder(cfg)
        self.pMAE_encoder1 = PointMAEencoder1(cfg)
        self.head = nn.Identity()
        self.pdecoder_pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, 512)
        )
        self.pblocks = nn.ModuleList([
            Block(pembed_dim, pnum_heads, pmlp_ratio, qkv_bias=True, norm_layer=pnorm_layer)
            for i in range(pdepth)])
        self.pnorm = pnorm_layer(pembed_dim)

        self.increase_dim = nn.Sequential(
            # nn.Conv1d(self.trans_dim, 1024, 1),
            # nn.BatchNorm1d(1024),
            # nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(self.trans_dim, 3*self.group_size, 1)
        )

        self.head = nn.Identity()
        self.reduction_layer = nn.Linear(1024, 512)
        pretrained_backbone = False
        self.encoder = CNNandDinov2(
            cnn_kwargs = dict(
                pretrained=pretrained_backbone,
                amp = True),
            amp = True,
            use_vgg = True,
        )

        self.dino_2_u = nn.Linear(1024, 512)

        self.dino_proj = nn.Sequential(
            nn.Linear(512, 512),   # 先变换 token 特征
            nn.ReLU(),
            nn.Linear(512, 768),   # 将 token 数量压缩到 768，作为 weight 矩阵
        )
        
        self.policy_net = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)  # 输出一个 logit
        )
        self.alpha = nn.Parameter(torch.tensor(1.0))  
        self.beta  = nn.Parameter(torch.tensor(1.0))  

    

    def forward(self, data_dict):
        assert data_dict["batch_size"] == 1, "Only batch size of 1 is supported."

        torch.cuda.synchronize()
        start_time = time.time()

        output_dict = {}

        # 1. Unpack data

        # 1.1 Unpack 2D data
        image = data_dict["image"].unsqueeze(1).detach()  # (B, 1, H, W), gray scaling_factor
        color_image = data_dict["colored_image"].detach()
        depth = data_dict["depth"].detach()  # (B, H, W)
        intrinsics = data_dict["intrinsics"].detach()  # (B, 3, 3)
        transform = data_dict["transform"].detach()

        img_h = image.shape[2]
        img_w = image.shape[3]
        img_h_f = img_h
        img_w_f = img_w

        img_points, img_masks = back_project(depth, intrinsics, depth_limit=6.0, transposed=True, return_mask=True)
        img_points = img_points.squeeze(0)  # (B, H, W, 3) -> (H, W, 3)
        img_masks = img_masks.squeeze(0)  # (B, H, W) -> (H, W)
        img_pixels = create_meshgrid(img_h, img_w).float()  # (H, W, 2)

        img_points_f = img_points  # (H, H, 3)
        img_masks_f = img_masks  # (H, H)
        img_pixels_f = img_pixels  # (H, W, 2)

        img_points = img_points.view(-1, 3)  # (H, W, 3) -> (HxW, 3)
        img_pixels = img_pixels.view(-1, 2)  # (H, W, 2) -> (HxW, 2)
        img_masks = img_masks.view(-1)  # (H, W) -> (HxW)
        img_points_f = img_points_f.view(-1, 3)  # (H, W, 3) -> (HxW, 3)
        img_pixels_f = img_pixels_f.view(-1, 2)  # (H/2xW/2, 2)
        img_masks_f = img_masks_f.view(-1)  # (H, W) -> (HxW)

        output_dict["img_points"] = img_points
        output_dict["img_pixels"] = img_pixels
        output_dict["img_masks"] = img_masks
        output_dict["img_points_f"] = img_points_f
        output_dict["img_pixels_f"] = img_pixels_f
        output_dict["img_masks_f"] = img_masks_f

        # 1.2 Unpack 3D data
        pcd_feats = data_dict["feats"].detach()
        pcd_points = data_dict["points"][0].detach()
        pcd_points_f = data_dict["points"][0].detach()
        pcd_points_c = data_dict["points"][-1].detach()
        pcd_pixels_f = render(pcd_points_f, intrinsics, extrinsics=transform, rounding=False)

        output_dict["pcd_points"] = pcd_points
        output_dict["pcd_points_c"] = pcd_points_c
        output_dict["pcd_points_f"] = pcd_points_f
        output_dict["pcd_pixels_f"] = pcd_pixels_f

        # 2. Backbone
       


        # 2.1 Point backbone
        pcd_feats_list = self.pcd_backbone(pcd_feats, data_dict)
        pcd_feats_c = pcd_feats_list[-1]  # (Nc, 1024) 最后一层特征
        pcd_feats_f = pcd_feats_list[0]  # (Nf, 128)  第一层特征
        # 2.2 Image backbone
        # 2.1.1 DINO v2
        image_ext = color_image.unsqueeze(0).permute(0,3,1,2).contiguous()
        image_padded, padding_info = pad_to_patch_multiple(image_ext)  # image_ext is (B, C, H, W)
        img_feats_dino_list = self.encoder(image_padded)
        img_feats_x_dino = img_feats_dino_list[16].float()  # (B, C8, H/14, W/14), aka, (1, 1024, 32, 44)
        img_feats_x_dino_ds = self.dino_2_u(img_feats_x_dino.permute(0,2,3,1).contiguous())
       
        B, C, H, W = img_feats_x_dino.shape 
        img_feats_flat = img_feats_x_dino.contiguous().view(B, -1, C) 
        # 假设 img_feats_flat 是 [B, N, C]，先转为 [B, C, N]
        img_feats_flat_transposed = img_feats_flat.permute(0, 2, 1)  # [B, C, N]

        # 使用 AdaptiveAvgPool1d 压缩到 768
        pool = nn.AdaptiveAvgPool1d(768)
        img_feats_flat_pooled = pool(img_feats_flat_transposed)  # [B, C, 768]

        # 再转回来 [B, 768, C]
        img_feats_flat_new = img_feats_flat_pooled.permute(0, 2, 1)  # [B, 768, C]


        img_feats_list = self.img_backbone(image, img_feats_x_dino_ds)
        img_feats_x = img_feats_list[-1]  # (B, C8, H/8, W/8), aka, (1, 512, 60, 80) 最后一层特征
        img_feats_f = img_feats_list[0]  # (B, C2, H, W), aka, (1, 128, 480, 640) 第一层特征

        # 3.1 Prepare image features
        img_shape_c = (self.img_h_c, self.img_w_c)
        img_feats_c = F.interpolate(img_feats_x, size=img_shape_c, mode="bilinear", align_corners=True)  # to (24, 32)
        img_feats_c = img_feats_c.squeeze(0).view(-1, self.img_h_c * self.img_w_c).transpose(0, 1)  # (768, 512)
        img_pixels_c = create_meshgrid(self.img_h_c, self.img_w_c, normalized=True, flatten=True)  # (768, 2)


#*******************************************************************************************************************************************************************************
        # use normalized pixel coordinates for transformer
        center = data_dict["points"][-1].unsqueeze(0)
        y = pcd_feats_list[-1].unsqueeze(0)
        y_gt = self.reduction_layer(y)
        N1 = img_feats_c.shape[0]
        M1 = y_gt.shape[1]
        D = 512


        # similarity_mat1 = pairwise_cosine_similarity(
        #             img_feats_c.unsqueeze(0), y_gt, normalized=True
        #         )
        # 假设 x 和 y 是 [*, C, N] 和 [*, C, M] 格式，且未归一化
        x = F.normalize(img_feats_c.unsqueeze(0), p=2, dim=-1)
        y = F.normalize(y_gt, p=2, dim=-1)
        similarity_mat1 = torch.matmul(x, y.transpose(-1, -2))  # 得到 [*, N, M]
        similarity_mat1 = 0.5 * (similarity_mat1 + 1.0)  # 缩放到 [0, 1]
        # === 1. 相似度先验 ===
        img_sim = similarity_mat1.max(dim=-1)[0].squeeze(0)  # [N1]
        pcd_sim = similarity_mat1.max(dim=1)[0].squeeze(0)   # [M1]

        # === 2. mutual top-k 候选集 ===
        row_masks1 = torch.ones(similarity_mat1.size(0), similarity_mat1.size(1), dtype=torch.bool, device=x.device)
        col_masks1 = torch.ones(similarity_mat1.size(0), similarity_mat1.size(2), dtype=torch.bool, device=x.device)

        _, ids, pds1, _ = batch_mutual_topk_select(
            similarity_mat1,
            k=35,
            row_masks=row_masks1,
            col_masks=col_masks1,
            threshold=0.5,
            largest=True,
            mutual=True,
        )

        unique_ids = torch.unique(ids, sorted=False)
        unique_pds = torch.unique(pds1, sorted=False)

        img_prior = torch.zeros(N1, device=x.device)
        pcd_prior = torch.zeros(M1, device=y.device)
        img_prior[unique_ids] = 1.0
        pcd_prior[unique_pds] = 1.0

        # === 3. Policy logits ===
        sim_feats_img = x.squeeze(0)   # [N1, D]
        sim_feats_pcd = y.squeeze(0)   # [M1, D]

        img_logits = self.policy_net(sim_feats_img).squeeze(-1)  # [N1]
        pcd_logits = self.policy_net(sim_feats_pcd).squeeze(-1)  # [M1]

        # === 4. 融合 (可学习权重) ===
        img_score = img_logits + self.alpha * img_sim + self.beta * img_prior
        pcd_score = pcd_logits + self.alpha * pcd_sim + self.beta * pcd_prior

        img_probs = torch.sigmoid(img_score)
        pcd_probs = torch.sigmoid(pcd_score)

        # === 5. 采样动作 ===
        img_dist = torch.distributions.Bernoulli(probs=img_probs)
        pcd_dist = torch.distributions.Bernoulli(probs=pcd_probs)

        imask = img_dist.sample().bool()   # [N1]
        pmask = pcd_dist.sample().bool()   # [M1]

        # === 6. 保存 log_prob 用于 RL 更新 ===
        output_dict["imask_logprob"] = img_dist.log_prob(imask.float())
        output_dict["pmask_logprob"] = pcd_dist.log_prob(pmask.float())
        i = img_feats_c.unsqueeze(0) + self.ipos_embed[:, 1:, :]
        i1 = i[:, ~imask, :]
        icls_token = self.cls_token + self.ipos_embed[:, :1, :]
        icls_tokens = icls_token.expand(i1.shape[0], -1, -1)
        i1 = torch.cat((icls_tokens, i1), dim=1)
        for blk in self.iblocks:
            i1 = blk(i1)
        i1 = self.norm(i1)
        inum_masked = imask.sum().item()
        imask_tokens = self.mask_token.expand(1, inum_masked, -1) 


        # 假设 i1: [1, N_visible+1, D]，imask: [N]
        N = 768
        D = i1.size(-1)
        device = i1.device
        # 先构造 i_restored
        i_restored = torch.empty(1, N, D, device=device)  # 不用全 0，可以直接分配内存
        # 1. 提取非 mask 部分的特征（跳过 class token）
        visible_feats = i1[:, 1:, :]  # [1, N_visible, D]
        i_restored[:, ~imask, :] = visible_feats
        # 2. 构造 mask token，只 expand 一次
        inum_masked = imask.sum().item()
        if inum_masked > 0:
            imask_tokens = self.mask_token.expand(1, inum_masked, D)
            i_restored[:, imask, :] = imask_tokens
        # 输出结果
        i1x = i_restored             
        i2x,px = self.transformer1(
                 i1x,
                 img_pixels_c.unsqueeze(0),
                 pcd_feats_c.unsqueeze(0),
                 pcd_points_c.unsqueeze(0)
         )
        i1x = self.inorm(i1x+i2x)
        i1x = torch.cat([i1[:, :1, :], i1x], dim=1)  # append cls token
        # apply Transformer blocks
        for blk in self.iblocks:
            ix = blk(i1x)
        x = self.inorm(ix+i1x)
        x = x[:, 1:, :]       
        output_dict["pred"] = x
        output_dict["image-mae"] = img_feats_c.unsqueeze(0)
        output_dict["mask"] = imask




        # if pmask.sum().item() == 0:   
        #     y_vis, maskp = self.pMAE_encoder(y_gt, center)
        #     B,_,C = y_vis.shape
        #     ppos_emd_vis = self.pdecoder_pos_embed(center[~maskp]).reshape(B, -1, C)
        #     ppos_emd_mask = self.pdecoder_pos_embed(center[maskp]).reshape(B, -1, C)
        #     _,N,_ = ppos_emd_mask.shape
        #     pmask_token = self.pmask_token.expand(B, N, -1)
        #     y_full = torch.cat([y_vis, pmask_token], dim=1)
        #     pos_full = torch.cat([ppos_emd_vis, ppos_emd_mask], dim=1)
            
        #     for _, pblock in enumerate(self.pblocks):
        #         y_rec = pblock(y_full + pos_full)
        #     y_rec = self.head(self.norm(y_rec[:, -N:]))
        #     B, M, C = y_rec.shape
        #     selected_y_gt = y_gt[maskp].unsqueeze(0)
        #     rebuild_points = self.increase_dim(y_rec.transpose(1, 2)).transpose(1, 2).reshape(B * M, -1, 3)
        #     gt_points = self.increase_dim(selected_y_gt.transpose(1, 2)).transpose(1, 2).reshape(B * M, -1, 3)
        # else:
        #     y_vis, maskp = self.pMAE_encoder1(y_gt, center,pmask.unsqueeze(0))
        #     B,_,C = y_vis.shape
        #     ppos_emd_vis = self.pdecoder_pos_embed(center[~maskp]).reshape(B, -1, C)
        #     ppos_emd_mask = self.pdecoder_pos_embed(center[maskp]).reshape(B, -1, C)
        #     _,N,_ = ppos_emd_mask.shape
        #     pmask_token = self.pmask_token.expand(B, N, -1)
        #     y_full = torch.cat([y_vis, pmask_token], dim=1)
        #     pos_full = torch.cat([ppos_emd_vis, ppos_emd_mask], dim=1)
            
        #     for _, pblock in enumerate(self.pblocks):
        #         y_rec = pblock(y_full + pos_full)
        #     y_rec = self.head(self.norm(y_rec[:, -N:]))
        #     B, M, C = y_rec.shape
        #     selected_y_gt = y_gt[maskp].unsqueeze(0)
        #     rebuild_points = self.increase_dim(y_rec.transpose(1, 2)).transpose(1, 2).reshape(B * M, -1, 3)
        #     gt_points = self.increase_dim(selected_y_gt.transpose(1, 2)).transpose(1, 2).reshape(B * M, -1, 3)
        if pmask.sum().item() == 0:
            y_vis, maskp = self.pMAE_encoder(y_gt, center)
        else:
            y_vis, maskp = self.pMAE_encoder1(y_gt, center, pmask.unsqueeze(0))

        B, _, C = y_vis.shape

        # 解码位置编码
        ppos_emd_vis = self.pdecoder_pos_embed(center[~maskp]).reshape(B, -1, C)
        ppos_emd_mask = self.pdecoder_pos_embed(center[maskp]).reshape(B, -1, C)

        # 拼接 mask token
        N = ppos_emd_mask.shape[1]
        pmask_token = self.pmask_token.expand(B, N, -1)

        # 拼接可见和 mask 区域的特征 + 位置编码
        y_full = torch.cat([y_vis, pmask_token], dim=1)
        pos_full = torch.cat([ppos_emd_vis, ppos_emd_mask], dim=1)

        # 解码器
        for pblock in self.pblocks:
            y_rec = pblock(y_full + pos_full)

        # 仅恢复 mask 区域的点云特征
        y_rec = self.head(self.norm(y_rec[:, -N:]))  # [B, N, C]
        selected_y_gt = y_gt[maskp].unsqueeze(0)     # [B, N, C]

        # 三维重建
        rebuild_points = self.increase_dim(y_rec.transpose(1, 2)).transpose(1, 2).reshape(B * N, -1, 3)
        gt_points = self.increase_dim(selected_y_gt.transpose(1, 2)).transpose(1, 2).reshape(B * N, -1, 3)





        output_dict["point"] =  gt_points
        output_dict["point_rebuild"] = rebuild_points



        




        # 3. Transformer

       
        # 3.2 Cross-modal fusion transformer
        img_feats_c, pcd_feats_c = self.transformer(
            img_feats_c.unsqueeze(0),
            img_feats_flat_new,
            img_pixels_c.unsqueeze(0),
            pcd_feats_c.unsqueeze(0),
            pcd_points_c.unsqueeze(0),
        )

        # 3.3 Post-transformer image feature pyramid
        img_feats_c = img_feats_c.transpose(1, 2).contiguous().view(1, -1, self.img_h_c, self.img_w_c)
        all_img_feats_c = self.img_pyramid(img_feats_c)
        all_img_feats_c = [x.squeeze(0).view(x.shape[1], -1).transpose(0, 1).contiguous() for x in all_img_feats_c]
        img_feats_c = torch.cat(all_img_feats_c, dim=0)

        # 3.4 Post-processing for point features
        pcd_feats_c = pcd_feats_c.squeeze(0)#（NC，1024）

        # all_feats = torch.cat((pcd_feats_c, img_feats_c), dim=0)
        # pcd_labels = torch.zeros(pcd_feats_c.shape[0], dtype=torch.long)
        # img_labels = torch.ones(img_feats_c.shape[0], dtype=torch.long)
        # all_labels = torch.cat((pcd_labels, img_labels), dim=0).cuda()

        # all_featsm = self.middlelayer(all_feats)

        # class_preds = self.classifier(all_featsm)
        # output_dict["class_preds"] = class_preds
        # output_dict["all_labels"] = all_labels

        img_feats_c = F.normalize(img_feats_c, p=2, dim=1)
        pcd_feats_c = F.normalize(pcd_feats_c, p=2, dim=1)

        output_dict["img_feats_c"] = img_feats_c
        output_dict["pcd_feats_c"] = pcd_feats_c

        # 4. Coarse-level matching

        # 4.1 Generate 3d patches
        _, pcd_node_sizes, pcd_node_masks, pcd_node_knn_indices, pcd_node_knn_masks = point_to_node_partition(
            pcd_points_f,
            pcd_points_c,
            self.pcd_num_points_in_patch,
            gather_points=True,
            return_count=True,
        )
        pcd_node_masks = torch.logical_and(pcd_node_masks, torch.gt(pcd_node_sizes, self.pcd_min_node_size))
        pcd_padded_points_f = torch.cat([pcd_points_f, torch.ones_like(pcd_points_f[:1]) * 1e10], dim=0)
        pcd_node_knn_points = index_select(pcd_padded_points_f, pcd_node_knn_indices, dim=0)
        pcd_padded_pixels_f = torch.cat([pcd_pixels_f, torch.ones_like(pcd_pixels_f[:1]) * 1e10], dim=0)
        pcd_node_knn_pixels = index_select(pcd_padded_pixels_f, pcd_node_knn_indices, dim=0)

        # 4.2 Generate 2d patches
        all_img_node_knn_points = []
        all_img_node_knn_pixels = []
        all_img_node_knn_indices = []
        all_img_node_knn_masks = []
        all_img_node_masks = []
        all_img_node_levels = []
        all_img_num_nodes = []
        all_img_total_nodes = []
        total_img_num_nodes = 0

        all_gt_img_node_corr_levels = []
        all_gt_img_node_corr_indices = []
        all_gt_pcd_node_corr_indices = []
        all_gt_img_node_corr_overlaps = []
        all_gt_pcd_node_corr_overlaps = []

        img_h_c = self.img_h_c
        img_w_c = self.img_w_c
        for i in range(self.img_num_levels_c):
            (
                img_node_knn_points,  # (N, Ki, 3)
                img_node_knn_pixels,  # (N, Ki, 2)
                img_node_knn_indices,  # (N, Ki)
                img_node_knn_masks,  # (N, Ki)
                img_node_masks,  # (N)
            ) = patchify(
                img_points_f,
                img_pixels_f,
                img_masks_f,
                img_h_f,
                img_w_f,
                img_h_c,
                img_w_c,
                stride=2,
            )

            img_num_nodes = img_h_c * img_w_c
            img_node_levels = torch.full(size=(img_num_nodes,), fill_value=i, dtype=torch.long).cuda()

            all_img_node_knn_points.append(img_node_knn_points)
            all_img_node_knn_pixels.append(img_node_knn_pixels)
            all_img_node_knn_indices.append(img_node_knn_indices)
            all_img_node_knn_masks.append(img_node_knn_masks)
            all_img_node_masks.append(img_node_masks)
            all_img_node_levels.append(img_node_levels)
            all_img_num_nodes.append(img_num_nodes)
            all_img_total_nodes.append(total_img_num_nodes)

            # 4.3 Generate coarse-level ground truth

            (
                gt_img_node_corr_indices,
                gt_pcd_node_corr_indices,
                gt_img_node_corr_overlaps,
                gt_pcd_node_corr_overlaps,
            ) = get_2d3d_node_correspondences(
                img_node_masks,
                img_node_knn_points,
                img_node_knn_pixels,
                img_node_knn_masks,
                pcd_node_masks,
                pcd_node_knn_points,
                pcd_node_knn_pixels,
                pcd_node_knn_masks,
                transform,
                self.matching_radius_2d,
                self.matching_radius_3d,
            )

            gt_img_node_corr_indices += total_img_num_nodes
            gt_img_node_corr_levels = torch.full_like(gt_img_node_corr_indices, fill_value=i)
            all_gt_img_node_corr_levels.append(gt_img_node_corr_levels)
            all_gt_img_node_corr_indices.append(gt_img_node_corr_indices)
            all_gt_pcd_node_corr_indices.append(gt_pcd_node_corr_indices)
            all_gt_img_node_corr_overlaps.append(gt_img_node_corr_overlaps)
            all_gt_pcd_node_corr_overlaps.append(gt_pcd_node_corr_overlaps)

            img_h_c //= 2
            img_w_c //= 2
            total_img_num_nodes += img_num_nodes

        img_node_masks = torch.cat(all_img_node_masks, dim=0)
        img_node_levels = torch.cat(all_img_node_levels, dim=0)

        output_dict["img_num_nodes"] = total_img_num_nodes
        output_dict["pcd_num_nodes"] = pcd_points_c.shape[0]

        gt_img_node_corr_levels = torch.cat(all_gt_img_node_corr_levels, dim=0)
        gt_img_node_corr_indices = torch.cat(all_gt_img_node_corr_indices, dim=0)
        gt_pcd_node_corr_indices = torch.cat(all_gt_pcd_node_corr_indices, dim=0)
        gt_img_node_corr_overlaps = torch.cat(all_gt_img_node_corr_overlaps, dim=0)
        gt_pcd_node_corr_overlaps = torch.cat(all_gt_pcd_node_corr_overlaps, dim=0)

        gt_node_corr_min_overlaps = torch.minimum(gt_img_node_corr_overlaps, gt_pcd_node_corr_overlaps)
        gt_node_corr_max_overlaps = torch.maximum(gt_img_node_corr_overlaps, gt_pcd_node_corr_overlaps)

        output_dict["gt_img_node_corr_indices"] = gt_img_node_corr_indices
        output_dict["gt_pcd_node_corr_indices"] = gt_pcd_node_corr_indices
        output_dict["gt_img_node_corr_overlaps"] = gt_img_node_corr_overlaps
        output_dict["gt_pcd_node_corr_overlaps"] = gt_pcd_node_corr_overlaps
        output_dict["gt_img_node_corr_levels"] = gt_img_node_corr_levels
        output_dict["gt_node_corr_min_overlaps"] = gt_node_corr_min_overlaps
        output_dict["gt_node_corr_max_overlaps"] = gt_node_corr_max_overlaps

        # 5. Fine-leval matching
        img_channels_f = img_feats_f.shape[1]
        img_feats_f = img_feats_f.squeeze(0).view(img_channels_f, -1).transpose(0, 1).contiguous()

        img_feats_f = F.normalize(img_feats_f, p=2, dim=1)
        pcd_feats_f = F.normalize(pcd_feats_f, p=2, dim=1)

        output_dict["img_feats_f"] = img_feats_f
        output_dict["pcd_feats_f"] = pcd_feats_f

        # 6. Select topk nearest node correspondences
        if not self.training:
            (
                img_node_corr_indices,
                pcd_node_corr_indices,
                node_corr_scores,
            ) = self.coarse_matching(img_feats_c, pcd_feats_c, img_node_masks, pcd_node_masks)
            img_node_corr_levels = img_node_levels[img_node_corr_indices]

            output_dict["img_node_corr_indices"] = img_node_corr_indices
            output_dict["pcd_node_corr_indices"] = pcd_node_corr_indices
            output_dict["img_node_corr_levels"] = img_node_corr_levels

            pcd_padded_feats_f = torch.cat([pcd_feats_f, torch.zeros_like(pcd_feats_f[:1])], dim=0)

            # 7. Extract patch correspondences
            all_img_corr_indices = []
            all_pcd_corr_indices = []

            for i in range(self.img_num_levels_c):
                node_corr_masks = torch.eq(img_node_corr_levels, i)

                if node_corr_masks.sum().item() == 0:
                    continue

                cur_img_node_corr_indices = img_node_corr_indices[node_corr_masks] - all_img_total_nodes[i]
                cur_pcd_node_corr_indices = pcd_node_corr_indices[node_corr_masks]

                img_node_knn_points = all_img_node_knn_points[i]
                img_node_knn_pixels = all_img_node_knn_pixels[i]
                img_node_knn_indices = all_img_node_knn_indices[i]

                img_node_corr_knn_indices = index_select(img_node_knn_indices, cur_img_node_corr_indices, dim=0)
                img_node_corr_knn_masks = torch.ones_like(img_node_corr_knn_indices, dtype=torch.bool)
                img_node_corr_knn_feats = index_select(img_feats_f, img_node_corr_knn_indices, dim=0)

                pcd_node_corr_knn_indices = pcd_node_knn_indices[cur_pcd_node_corr_indices]  # (P, Kc)
                pcd_node_corr_knn_masks = pcd_node_knn_masks[cur_pcd_node_corr_indices]  # (P, Kc)
                pcd_node_corr_knn_feats = index_select(pcd_padded_feats_f, pcd_node_corr_knn_indices, dim=0)

                similarity_mat = pairwise_cosine_similarity(
                    img_node_corr_knn_feats, pcd_node_corr_knn_feats, normalized=True
                )

                batch_indices, row_indices, col_indices, _ = batch_mutual_topk_select(
                    similarity_mat,
                    k=2,
                    row_masks=img_node_corr_knn_masks,
                    col_masks=pcd_node_corr_knn_masks,
                    threshold=0.75,
                    largest=True,
                    mutual=True,
                )

                img_corr_indices = img_node_corr_knn_indices[batch_indices, row_indices]
                pcd_corr_indices = pcd_node_corr_knn_indices[batch_indices, col_indices]

                all_img_corr_indices.append(img_corr_indices)
                all_pcd_corr_indices.append(pcd_corr_indices)

            img_corr_indices = torch.cat(all_img_corr_indices, dim=0)
            pcd_corr_indices = torch.cat(all_pcd_corr_indices, dim=0)

            # duplicate removal
            num_points_f = pcd_points_f.shape[0]
            corr_indices = img_corr_indices * num_points_f + pcd_corr_indices
            unique_corr_indices = torch.unique(corr_indices)
            img_corr_indices = torch.div(unique_corr_indices, num_points_f, rounding_mode="floor")
            pcd_corr_indices = unique_corr_indices % num_points_f

            img_points_f = img_points_f.view(-1, 3)
            img_pixels_f = img_pixels_f.view(-1, 2)
            img_corr_points = img_points_f[img_corr_indices]
            img_corr_pixels = img_pixels_f[img_corr_indices]
            pcd_corr_points = pcd_points_f[pcd_corr_indices]
            pcd_corr_pixels = pcd_pixels_f[pcd_corr_indices]
            img_corr_feats = img_feats_f[img_corr_indices]
            pcd_corr_feats = pcd_feats_f[pcd_corr_indices]
            corr_scores = (img_corr_feats * pcd_corr_feats).sum(1)

            output_dict["img_corr_points"] = img_corr_points
            output_dict["img_corr_pixels"] = img_corr_pixels
            output_dict["img_corr_indices"] = img_corr_indices
            output_dict["pcd_corr_points"] = pcd_corr_points
            output_dict["pcd_corr_pixels"] = pcd_corr_pixels
            output_dict["pcd_corr_indices"] = pcd_corr_indices
            output_dict["corr_scores"] = corr_scores

        # import os
        # from vision3d.ops.se3 import apply_transform
        # import matplotlib.pyplot as plt
        # from matplotlib.patches import ConnectionPatch
        # import numpy as np 
        # pcd_pixels_f = render(pcd_points_f, intrinsics, extrinsics=transform, rounding=False)
        # pcd_masks = ((pcd_pixels_f[ :, 0] >= 0) & (pcd_pixels_f[ :, 0] < img_h) & (pcd_pixels_f[ :, 1] >= 0) & (pcd_pixels_f[ :, 1] < img_w))
        # original_pcd_points = apply_transform(pcd_points_f, transform)
        # color_dists = torch.norm(original_pcd_points, dim = -1)
        
        # key_dis = torch.norm(pcd_corr_pixels - img_corr_pixels, dim = -1)
        # key_right = (key_dis < 200)

        # this_folder = os.getcwd()
        # image_store_dir = this_folder + "/visualization/"
        # if not os.path.exists(image_store_dir):
        #     os.makedirs(image_store_dir)
       
        # index = data_dict["index"]
        # if index%5 == 0 :
        #     image_save_path = image_store_dir + f'pair_{index}.png'

        #     colored_image = data_dict["colored_image"].cpu().numpy()
        #     colored_image[:,:,[0,2]] = colored_image[:,:,[2,0]]
        #     x = img_corr_pixels[ :, 1].cpu().numpy()
        #     y = img_corr_pixels[ :, 0].cpu().numpy()
        #     plt.figure()
        #     ax1 = plt.subplot(211)
        #     cm1 = plt.cm.get_cmap('rainbow')
        #     # plt.scatter(x, y, s=0.2, c='r',cmap=cm1, marker='+')
        #     plt.axis('off')
        #     plt.imshow(colored_image)

        #     ax2 = plt.subplot(212)
        #     x = pcd_pixels_f[pcd_masks,1].cpu().numpy()
        #     y = pcd_pixels_f[pcd_masks,0].cpu().numpy()
        #     c = color_dists[pcd_masks].cpu().numpy() / 70
        #     c = np.minimum(c, 1)
        #     cm1 = plt.cm.get_cmap('rainbow')
        #     plt.scatter(x, y, s=0.15, c=c,cmap=cm1)
        #     plt.axis('off')
        #     colored_image1 = np.ones_like(colored_image)*255
        #     plt.imshow(colored_image1)
            
        #     t = 2
        #     img_kx = img_corr_pixels[ ::t, 1].cpu().numpy()
        #     img_ky = img_corr_pixels[ ::t, 0].cpu().numpy()
        #     pcd_kx =  pcd_corr_pixels[::t,1].cpu().numpy()
        #     pcd_ky =  pcd_corr_pixels[::t,0].cpu().numpy()
        #     # plt.scatter(pcd_kx, pcd_ky, s=0.2, c='r',cmap=cm1, marker='+')
        #     for k in range(pcd_ky.shape[0]):
        #         if key_right[k] == True:
        #             con = ConnectionPatch(xyA=(pcd_kx[k],pcd_ky[k]), xyB=(img_kx[k], img_ky[k]), coordsA="data", coordsB="data",axesA=ax2, axesB=ax1, color="green", linewidth = 0.3)
        #             ax2.add_artist(con)
        #         else:
        #             con = ConnectionPatch(xyA=(pcd_kx[k],pcd_ky[k]), xyB=(img_kx[k], img_ky[k]), coordsA="data", coordsB="data",axesA=ax2, axesB=ax1, color="red", linewidth = 0.3)
        #             ax2.add_artist(con)
        #     plt.savefig(image_save_path, dpi=200, bbox_inches='tight', pad_inches=0.0)

        torch.cuda.synchronize()
        duration = time.time() - start_time
        output_dict["duration"] = duration

        return output_dict


def create_model(cfg):
    model = M23D(cfg)
    return model


def main():
    from config import make_cfg

    cfg = make_cfg()
    model = create_model(cfg)
    print(model.state_dict().keys())
    print(model)


if __name__ == "__main__":
    main()