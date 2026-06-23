import torch
import torch.nn as nn
import chamfer

from vision3d.loss import CircleLoss
from vision3d.ops import apply_transform, pairwise_distance, random_choice
from vision3d.ops.metrics import compute_isotropic_transform_error


class CoarseMatchingLoss(nn.Module):
    def __init__(self, cfg):
        super(CoarseMatchingLoss, self).__init__()
        self.weighted_circle_loss = CircleLoss(
            cfg.loss.coarse_loss.positive_margin,
            cfg.loss.coarse_loss.negative_margin,
            cfg.loss.coarse_loss.positive_optimal,
            cfg.loss.coarse_loss.negative_optimal,
            cfg.loss.coarse_loss.log_scale,
        )
        self.positive_overlap = cfg.loss.coarse_loss.positive_overlap
        self.negative_overlap = cfg.loss.coarse_loss.negative_overlap
        self.eps = 1e-8

    def forward(self, output_dict):
        img_feats = output_dict["img_feats_c"]
        pcd_feats = output_dict["pcd_feats_c"]
        gt_img_node_corr_indices = output_dict["gt_img_node_corr_indices"]
        gt_pcd_node_corr_indices = output_dict["gt_pcd_node_corr_indices"]
        gt_node_corr_min_overlaps = output_dict["gt_node_corr_min_overlaps"]
        gt_node_corr_max_overlaps = output_dict["gt_node_corr_min_overlaps"]

        feat_dists = torch.sqrt(pairwise_distance(img_feats, pcd_feats, normalized=True) + self.eps)

        min_overlaps = torch.zeros_like(feat_dists)
        min_overlaps[gt_img_node_corr_indices, gt_pcd_node_corr_indices] = gt_node_corr_min_overlaps
        pos_masks = torch.gt(min_overlaps, self.positive_overlap)
        pos_scales = torch.sqrt(min_overlaps * pos_masks.float())

        max_overlaps = torch.zeros_like(feat_dists)
        max_overlaps[gt_img_node_corr_indices, gt_pcd_node_corr_indices] = gt_node_corr_max_overlaps
        neg_masks = torch.lt(max_overlaps, self.negative_overlap)

        loss = self.weighted_circle_loss(pos_masks, neg_masks, feat_dists, pos_scales)

        return loss

class ChamferFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xyz1, xyz2):
        dist1, dist2, idx1, idx2 = chamfer.forward(xyz1, xyz2)
        ctx.save_for_backward(xyz1, xyz2, idx1, idx2)

        return dist1, dist2

    @staticmethod
    def backward(ctx, grad_dist1, grad_dist2):
        xyz1, xyz2, idx1, idx2 = ctx.saved_tensors
        grad_xyz1, grad_xyz2 = chamfer.backward(xyz1, xyz2, idx1, idx2, grad_dist1, grad_dist2)
        return grad_xyz1, grad_xyz2


class ChamferDistanceL2(torch.nn.Module):
    f''' Chamder Distance L2
    '''
    def __init__(self, ignore_zeros=False):
        super().__init__()
        self.ignore_zeros = ignore_zeros

    def forward(self, xyz1, xyz2):
        batch_size = xyz1.size(0)
        if batch_size == 1 and self.ignore_zeros:
            non_zeros1 = torch.sum(xyz1, dim=2).ne(0)
            non_zeros2 = torch.sum(xyz2, dim=2).ne(0)
            xyz1 = xyz1[non_zeros1].unsqueeze(dim=0)
            xyz2 = xyz2[non_zeros2].unsqueeze(dim=0)

        dist1, dist2 = ChamferFunction.apply(xyz1, xyz2)
        return torch.mean(dist1) + torch.mean(dist2)

class ChamferDistanceL2_split(torch.nn.Module):
    f''' Chamder Distance L2
    '''
    def __init__(self, ignore_zeros=False):
        super().__init__()
        self.ignore_zeros = ignore_zeros

    def forward(self, xyz1, xyz2):
        batch_size = xyz1.size(0)
        if batch_size == 1 and self.ignore_zeros:
            non_zeros1 = torch.sum(xyz1, dim=2).ne(0)
            non_zeros2 = torch.sum(xyz2, dim=2).ne(0)
            xyz1 = xyz1[non_zeros1].unsqueeze(dim=0)
            xyz2 = xyz2[non_zeros2].unsqueeze(dim=0)

        dist1, dist2 = ChamferFunction.apply(xyz1, xyz2)
        return torch.mean(dist1), torch.mean(dist2)

class ChamferDistanceL1(torch.nn.Module):
    f''' Chamder Distance L1
    '''
    def __init__(self, ignore_zeros=False):
        super().__init__()
        self.ignore_zeros = ignore_zeros

    def forward(self, xyz1, xyz2):
        batch_size = xyz1.size(0)
        if batch_size == 1 and self.ignore_zeros:
            non_zeros1 = torch.sum(xyz1, dim=2).ne(0)
            non_zeros2 = torch.sum(xyz2, dim=2).ne(0)
            xyz1 = xyz1[non_zeros1].unsqueeze(dim=0)
            xyz2 = xyz2[non_zeros2].unsqueeze(dim=0)

        dist1, dist2 = ChamferFunction.apply(xyz1, xyz2)
        # import pdb
        # pdb.set_trace()
        dist1 = torch.sqrt(dist1)
        dist2 = torch.sqrt(dist2)
        return (torch.mean(dist1) + torch.mean(dist2))/2

class PointmaeLoss(nn.Module):
    def __init__(self, cfg):
        super(PointmaeLoss, self).__init__()
        self.loss_func = ChamferDistanceL2().cuda()

    def forward(self, output_dict): 
        p = output_dict["point"]
        p1 = output_dict["point_rebuild"]
        pointmae_loss = self.loss_func(p1,p)
        return pointmae_loss



class MAELoss(nn.Module):
    def __init__(self, cfg):
        super(MAELoss, self).__init__()

    def forward(self, output_dict):
        target =  output_dict["image-mae"]
        pred = output_dict["pred"]
        mask = output_dict["mask"] 

        
        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # [N, L], mean loss per patch

        mae_loss = (loss * mask).sum() / mask.sum()  # mean loss on removed patches
        return mae_loss

class FineMatchingLoss(nn.Module):
    def __init__(self, cfg):
        super(FineMatchingLoss, self).__init__()

        self.max_correspondences = cfg.loss.fine_loss.max_correspondences
        self.pos_radius_3d = cfg.loss.fine_loss.positive_radius_3d
        self.neg_radius_3d = cfg.loss.fine_loss.negative_radius_3d
        self.pos_radius_2d = cfg.loss.fine_loss.positive_radius_2d
        self.neg_radius_2d = cfg.loss.fine_loss.negative_radius_2d

        self.circle_loss = CircleLoss(
            cfg.loss.fine_loss.positive_margin,
            cfg.loss.fine_loss.negative_margin,
            cfg.loss.fine_loss.positive_optimal,
            cfg.loss.fine_loss.negative_optimal,
            cfg.loss.fine_loss.log_scale,
        )

    @torch.no_grad()
    def get_recall(self, gt_corr_mat, fdist_mat):
        # Get feature match recall, divided by number of points which has inlier matches
        num_gt_corr = torch.gt(gt_corr_mat.sum(-1), 0).float().sum() + 1e-12
        src_indices = torch.arange(fdist_mat.shape[0]).cuda()
        src_nn_indices = fdist_mat.min(-1)[1]
        pred_corr_mat = torch.zeros_like(fdist_mat)
        pred_corr_mat[src_indices, src_nn_indices] = 1.0
        recall = (pred_corr_mat * gt_corr_mat).sum() / num_gt_corr
        return recall

    def forward(self, data_dict, output_dict):
        assert data_dict["batch_size"] == 1, "Only support the batch_size of 1."

        # 1. unpack data
        img_points = output_dict["img_points_f"]  # (HxW, 3)
        img_feats = output_dict["img_feats_f"]  # (HxW, C)

        pcd_points = output_dict["pcd_points_f"]  # (N, 3)
        pcd_pixels = output_dict["pcd_pixels_f"]  # (N, 3)
        pcd_feats = output_dict["pcd_feats_f"]  # (N, C)

        transform = data_dict["transform"]  # (4, 4)
        img_corr_pixels = data_dict["img_corr_pixels"]
        pcd_corr_indices = data_dict["pcd_corr_indices"]

        image_w = data_dict["image_w"]

        pcd_points = apply_transform(pcd_points, transform)  # (N, 3)

        # 2. sample correspondences
        if pcd_corr_indices.shape[0] > self.max_correspondences:
            sel_indices = random_choice(pcd_corr_indices.shape[0], size=self.max_correspondences, replace=False)
            img_sel_pixels = img_corr_pixels[sel_indices]
            pcd_sel_indices = pcd_corr_indices[sel_indices]
        else:
            img_sel_pixels = img_corr_pixels
            pcd_sel_indices = pcd_corr_indices

        img_sel_v_coords = img_sel_pixels[:, 0]
        img_sel_u_coords = img_sel_pixels[:, 1]
        img_sel_indices = img_sel_v_coords * image_w + img_sel_u_coords
        img_sel_points = img_points[img_sel_indices]  # (M, 3)
        img_sel_pixels = img_sel_pixels.float()
        img_sel_feats = img_feats[img_sel_indices]  # (M, 3)

        pcd_sel_points = pcd_points[pcd_sel_indices]  # (M, C)
        pcd_sel_pixels = pcd_pixels[pcd_sel_indices]  # (M, C)
        pcd_sel_feats = pcd_feats[pcd_sel_indices]  # (M, C)

        dist3d_mat = pairwise_distance(img_sel_points, pcd_sel_points, squared=False, strict=True)
        dist2d_mat = pairwise_distance(img_sel_pixels, pcd_sel_pixels, squared=False, strict=True)
        pos_masks = torch.logical_and(
            torch.lt(dist3d_mat, self.pos_radius_3d),
            torch.lt(dist2d_mat, self.pos_radius_2d),
        )
        neg_masks = torch.logical_or(
            torch.gt(dist3d_mat, self.neg_radius_3d),
            torch.gt(dist2d_mat, self.neg_radius_2d),
        )
        fdist_mat = pairwise_distance(img_sel_feats, pcd_sel_feats, normalized=False)

        # 3. circle loss
        loss = self.circle_loss(pos_masks, neg_masks, fdist_mat)

        # 5. matching recall
        recall = self.get_recall(pos_masks.float(), fdist_mat)

        return loss, recall


class OverallLoss(nn.Module):
    def __init__(self, cfg):
        super(OverallLoss, self).__init__()
        self.c_loss = CoarseMatchingLoss(cfg)
        self.f_loss = FineMatchingLoss(cfg)
        self.weight_c_loss = cfg.loss.coarse_loss.weight
        self.weight_f_loss = cfg.loss.fine_loss.weight

    def forward(self, data_dict, output_dict):
        c_loss = self.c_loss(output_dict)
        f_loss, f_recall = self.f_loss(data_dict, output_dict)

       
    
        c_loss = c_loss * self.weight_c_loss
        f_loss = f_loss * self.weight_f_loss
       

        loss = c_loss + f_loss 

        return {"loss": loss, "c_loss": c_loss, "f_loss": f_loss, "f_recall": f_recall}


class EvalFunction(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.acceptance_overlap = cfg.eval.acceptance_overlap
        self.acceptance_radius = cfg.eval.acceptance_radius
        self.acceptance_rmse = cfg.eval.rmse_threshold

    @torch.no_grad()
    def evaluate_coarse_matching(self, output_dict):
        img_length_c = output_dict["img_num_nodes"]
        pcd_length_c = output_dict["pcd_num_nodes"]
        gt_node_corr_min_overlaps = output_dict["gt_node_corr_min_overlaps"]
        gt_img_node_corr_indices = output_dict["gt_img_node_corr_indices"]
        gt_pcd_node_corr_indices = output_dict["gt_pcd_node_corr_indices"]
        img_node_corr_indices = output_dict["img_node_corr_indices"]
        pcd_node_corr_indices = output_dict["pcd_node_corr_indices"]

        masks = torch.gt(gt_node_corr_min_overlaps, self.acceptance_overlap)
        gt_img_node_corr_indices = gt_img_node_corr_indices[masks]
        gt_pcd_node_corr_indices = gt_pcd_node_corr_indices[masks]
        gt_node_corr_mat = torch.zeros(img_length_c, pcd_length_c).cuda()
        gt_node_corr_mat[gt_img_node_corr_indices, gt_pcd_node_corr_indices] = 1.0

        precision = gt_node_corr_mat[img_node_corr_indices, pcd_node_corr_indices].mean()

        return precision

    @torch.no_grad()
    def evaluate_fine_matching(self, data_dict, output_dict):
        transform = data_dict["transform"]
        img_corr_points = output_dict["img_corr_points"]
        pcd_corr_points = output_dict["pcd_corr_points"]
        # only evaluate the correspondences with depth
        corr_masks = torch.gt(img_corr_points[..., -1], 0.0)
        img_corr_points = img_corr_points[corr_masks]
        pcd_corr_points = pcd_corr_points[corr_masks]
        pcd_corr_points = apply_transform(pcd_corr_points, transform)
        corr_distances = torch.linalg.norm(pcd_corr_points - img_corr_points, dim=1)
        precision = torch.lt(corr_distances, self.acceptance_radius).float().mean().nan_to_num_()
        return precision

    @torch.no_grad()
    def evaluate_registration(self, data_dict, output_dict):
        transform = data_dict["transform"]
        est_transform = output_dict["estimated_transform"]
        pcd_points = output_dict["pcd_points"]

        rre, rte = compute_isotropic_transform_error(transform, est_transform)

        realignment_transform = torch.matmul(torch.linalg.inv(transform), est_transform)
        realigned_pcd_points_f = apply_transform(pcd_points, realignment_transform)
        rmse = torch.linalg.norm(realigned_pcd_points_f - pcd_points, dim=1).mean()
        recall = torch.lt(rmse, self.acceptance_rmse).float()

        return rre, rte, rmse, recall

    def forward(self, data_dict, output_dict):
        c_precision = self.evaluate_coarse_matching(output_dict)
        f_precision = self.evaluate_fine_matching(data_dict, output_dict)

        return {"PIR": c_precision, "IR": f_precision}