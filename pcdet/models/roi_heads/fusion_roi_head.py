import torch
import torch.nn as nn

from ...ops.pointnet2.pointnet2_stack import pointnet2_modules as pointnet2_stack_modules
from ...utils import common_utils
from .roi_head_template import RoIHeadTemplate


class FusionRoIHead(RoIHeadTemplate):
    def __init__(self, input_channels, model_cfg, num_class=1, **kwargs):
        super().__init__(num_class=num_class, model_cfg=model_cfg)
        self.model_cfg = model_cfg
        
        self.fusion_type = model_cfg.get('FUSION_TYPE', 'concat')
        self.image_feature_channels = model_cfg.get('IMAGE_FEATURE_CHANNELS', 256)
        
        self.roi_grid_pool_layer, num_c_out = pointnet2_stack_modules.build_local_aggregation_module(
            input_channels=input_channels, config=self.model_cfg.ROI_GRID_POOL
        )

        GRID_SIZE = self.model_cfg.ROI_GRID_POOL.GRID_SIZE
        pre_channel = GRID_SIZE * GRID_SIZE * GRID_SIZE * num_c_out
        
        if self.fusion_type == 'concat':
            self.image_roi_pool = ImageRoIPool(
                image_feature_channels=self.image_feature_channels,
                grid_size=GRID_SIZE,
                output_channels=num_c_out
            )
            pre_channel = pre_channel + GRID_SIZE * GRID_SIZE * GRID_SIZE * num_c_out
        elif self.fusion_type == 'attention':
            self.image_roi_pool = ImageRoIPool(
                image_feature_channels=self.image_feature_channels,
                grid_size=GRID_SIZE,
                output_channels=num_c_out
            )
            self.attention_fusion = AttentionFusion(
                channels=num_c_out,
                grid_size=GRID_SIZE
            )
        
        shared_fc_list = []
        for k in range(0, self.model_cfg.SHARED_FC.__len__()):
            shared_fc_list.extend([
                nn.Conv1d(pre_channel, self.model_cfg.SHARED_FC[k], kernel_size=1, bias=False),
                nn.BatchNorm1d(self.model_cfg.SHARED_FC[k]),
                nn.ReLU()
            ])
            pre_channel = self.model_cfg.SHARED_FC[k]

            if k != self.model_cfg.SHARED_FC.__len__() - 1 and self.model_cfg.DP_RATIO > 0:
                shared_fc_list.append(nn.Dropout(self.model_cfg.DP_RATIO))

        self.shared_fc_layer = nn.Sequential(*shared_fc_list)

        self.cls_layers = self.make_fc_layers(
            input_channels=pre_channel, output_channels=self.num_class, fc_list=self.model_cfg.CLS_FC
        )
        self.reg_layers = self.make_fc_layers(
            input_channels=pre_channel,
            output_channels=self.box_coder.code_size * self.num_class,
            fc_list=self.model_cfg.REG_FC
        )
        self.init_weights(weight_init='xavier')

    def init_weights(self, weight_init='xavier'):
        if weight_init == 'kaiming':
            init_func = nn.init.kaiming_normal_
        elif weight_init == 'xavier':
            init_func = nn.init.xavier_normal_
        elif weight_init == 'normal':
            init_func = nn.init.normal_
        else:
            raise NotImplementedError

        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
                if weight_init == 'normal':
                    init_func(m.weight, mean=0, std=0.001)
                else:
                    init_func(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        nn.init.normal_(self.reg_layers[-1].weight, mean=0, std=0.001)

    def roi_grid_pool(self, batch_dict):
        batch_size = batch_dict['batch_size']
        rois = batch_dict['rois']
        point_coords = batch_dict['point_coords']
        point_features = batch_dict['point_features']

        point_features = point_features * batch_dict['point_cls_scores'].view(-1, 1)

        global_roi_grid_points, local_roi_grid_points = self.get_global_grid_points_of_roi(
            rois, grid_size=self.model_cfg.ROI_GRID_POOL.GRID_SIZE
        )
        global_roi_grid_points = global_roi_grid_points.view(batch_size, -1, 3)

        xyz = point_coords[:, 1:4]
        xyz_batch_cnt = xyz.new_zeros(batch_size).int()
        batch_idx = point_coords[:, 0]
        for k in range(batch_size):
            xyz_batch_cnt[k] = (batch_idx == k).sum()

        new_xyz = global_roi_grid_points.view(-1, 3)
        new_xyz_batch_cnt = xyz.new_zeros(batch_size).int().fill_(global_roi_grid_points.shape[1])
        pooled_points, pooled_features = self.roi_grid_pool_layer(
            xyz=xyz.contiguous(),
            xyz_batch_cnt=xyz_batch_cnt,
            new_xyz=new_xyz,
            new_xyz_batch_cnt=new_xyz_batch_cnt,
            features=point_features.contiguous(),
        )

        pooled_features = pooled_features.view(
            -1, self.model_cfg.ROI_GRID_POOL.GRID_SIZE ** 3,
            pooled_features.shape[-1]
        )
        return pooled_features, global_roi_grid_points

    def get_global_grid_points_of_roi(self, rois, grid_size):
        rois = rois.view(-1, rois.shape[-1])
        batch_size_rcnn = rois.shape[0]

        local_roi_grid_points = self.get_dense_grid_points(rois, batch_size_rcnn, grid_size)
        global_roi_grid_points = common_utils.rotate_points_along_z(
            local_roi_grid_points.clone(), rois[:, 6]
        ).squeeze(dim=1)
        global_center = rois[:, 0:3].clone()
        global_roi_grid_points += global_center.unsqueeze(dim=1)
        return global_roi_grid_points, local_roi_grid_points

    @staticmethod
    def get_dense_grid_points(rois, batch_size_rcnn, grid_size):
        faked_features = rois.new_ones((grid_size, grid_size, grid_size))
        dense_idx = faked_features.nonzero()
        dense_idx = dense_idx.repeat(batch_size_rcnn, 1, 1).float()

        local_roi_size = rois.view(batch_size_rcnn, -1)[:, 3:6]
        roi_grid_points = (dense_idx + 0.5) / grid_size * local_roi_size.unsqueeze(dim=1) \
                          - (local_roi_size.unsqueeze(dim=1) / 2)
        return roi_grid_points

    def forward(self, batch_dict):
        targets_dict = self.proposal_layer(
            batch_dict, nms_config=self.model_cfg.NMS_CONFIG['TRAIN' if self.training else 'TEST']
        )
        if self.training:
            targets_dict = batch_dict.get('roi_targets_dict', None)
            if targets_dict is None:
                targets_dict = self.assign_targets(batch_dict)
                batch_dict['rois'] = targets_dict['rois']
                batch_dict['roi_labels'] = targets_dict['roi_labels']

        pooled_features, global_roi_grid_points = self.roi_grid_pool(batch_dict)

        image_features = batch_dict.get('image_features', None)
        calib = batch_dict.get('calib', None)
        image_shape = batch_dict.get('image_shape', None)
        
        if image_features is not None and calib is not None and self.fusion_type in ['concat', 'attention']:
            image_pooled_features = self.image_roi_pool(
                global_roi_grid_points,
                image_features,
                calib,
                image_shape,
                batch_dict['batch_size']
            )
            
            if self.fusion_type == 'concat':
                pooled_features = torch.cat([pooled_features, image_pooled_features], dim=-1)
            elif self.fusion_type == 'attention':
                pooled_features = self.attention_fusion(pooled_features, image_pooled_features)

        grid_size = self.model_cfg.ROI_GRID_POOL.GRID_SIZE
        batch_size_rcnn = pooled_features.shape[0]
        pooled_features = pooled_features.permute(0, 2, 1).\
            contiguous().view(batch_size_rcnn, -1, grid_size, grid_size, grid_size)

        shared_features = self.shared_fc_layer(pooled_features.view(batch_size_rcnn, -1, 1))
        rcnn_cls = self.cls_layers(shared_features).transpose(1, 2).contiguous().squeeze(dim=1)
        rcnn_reg = self.reg_layers(shared_features).transpose(1, 2).contiguous().squeeze(dim=1)

        if not self.training:
            batch_cls_preds, batch_box_preds = self.generate_predicted_boxes(
                batch_size=batch_dict['batch_size'], rois=batch_dict['rois'], cls_preds=rcnn_cls, box_preds=rcnn_reg
            )
            batch_dict['batch_cls_preds'] = batch_cls_preds
            batch_dict['batch_box_preds'] = batch_box_preds
            batch_dict['cls_preds_normalized'] = False
        else:
            targets_dict['rcnn_cls'] = rcnn_cls
            targets_dict['rcnn_reg'] = rcnn_reg

            self.forward_ret_dict = targets_dict

        return batch_dict


class ImageRoIPool(nn.Module):
    def __init__(self, image_feature_channels, grid_size, output_channels):
        super().__init__()
        self.image_feature_channels = image_feature_channels
        self.grid_size = grid_size
        self.output_channels = output_channels
        
        self.conv = nn.Sequential(
            nn.Conv2d(image_feature_channels, output_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU()
        )
        
        self.grid_conv = nn.Sequential(
            nn.Linear(output_channels, output_channels),
            nn.LayerNorm(output_channels),
            nn.ReLU()
        )
    
    def forward(self, roi_grid_points, image_features, calib_list, image_shape, batch_size):
        num_rois_per_batch = roi_grid_points.shape[1] // (self.grid_size ** 3)
        total_rois = batch_size * num_rois_per_batch
        num_points_per_roi = self.grid_size ** 3
        
        all_sampled_features = []
        
        for batch_idx in range(batch_size):
            calib = calib_list[batch_idx]
            img_shape = image_shape[batch_idx] if isinstance(image_shape, list) else image_shape
            
            batch_grid_points = roi_grid_points[batch_idx]
            
            pts_img, pts_depth = calib.lidar_to_img(batch_grid_points.cpu().numpy())
            
            feat_h, feat_w = image_features.shape[2], image_features.shape[3]
            scale_h = feat_h / img_shape[0]
            scale_w = feat_w / img_shape[1]
            
            pts_feat_u = pts_img[:, 0] * scale_w
            pts_feat_v = pts_img[:, 1] * scale_h
            
            valid_mask = (pts_feat_u >= 0) & (pts_feat_u < feat_w - 1) & \
                         (pts_feat_v >= 0) & (pts_feat_v < feat_h - 1) & \
                         (pts_depth > 0)
            
            u0 = np.floor(pts_feat_u).astype(np.int32)
            v0 = np.floor(pts_feat_v).astype(np.int32)
            u1 = u0 + 1
            v1 = v0 + 1
            
            u = pts_feat_u - u0
            v = pts_feat_v - v0
            
            u0 = np.clip(u0, 0, feat_w - 2)
            u1 = np.clip(u1, 1, feat_w - 1)
            v0 = np.clip(v0, 0, feat_h - 2)
            v1 = np.clip(v1, 1, feat_h - 1)
            
            img_feat = image_features[batch_idx:batch_idx+1]
            img_feat = self.conv(img_feat)
            
            sampled_features = torch.zeros(
                batch_grid_points.shape[0], self.output_channels,
                device=image_features.device
            )
            
            for i in range(batch_grid_points.shape[0]):
                if valid_mask[i]:
                    feat_00 = img_feat[0, :, v0[i], u0[i]]
                    feat_01 = img_feat[0, :, v0[i], u1[i]]
                    feat_10 = img_feat[0, :, v1[i], u0[i]]
                    feat_11 = img_feat[0, :, v1[i], u1[i]]
                    
                    feat = feat_00 * (1 - u[i]) * (1 - v[i]) + \
                           feat_01 * u[i] * (1 - v[i]) + \
                           feat_10 * (1 - u[i]) * v[i] + \
                           feat_11 * u[i] * v[i]
                    sampled_features[i] = feat
            
            all_sampled_features.append(sampled_features)
        
        all_sampled_features = torch.cat(all_sampled_features, dim=0)
        
        all_sampled_features = self.grid_conv(all_sampled_features)
        
        all_sampled_features = all_sampled_features.view(total_rois, num_points_per_roi, -1)
        
        return all_sampled_features


import numpy as np


class AttentionFusion(nn.Module):
    def __init__(self, channels, grid_size):
        super().__init__()
        self.channels = channels
        self.grid_size = grid_size
        
        self.query_conv = nn.Linear(channels, channels // 4)
        self.key_conv = nn.Linear(channels, channels // 4)
        self.value_conv = nn.Linear(channels, channels)
        
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, point_features, image_features):
        batch_size, num_points, channels = point_features.shape
        
        proj_query = self.query_conv(point_features)
        proj_key = self.key_conv(image_features)
        
        energy = torch.bmm(proj_query, proj_key.transpose(1, 2))
        attention = self.softmax(energy)
        
        proj_value = self.value_conv(image_features)
        
        out = torch.bmm(attention, proj_value)
        out = self.gamma * out + point_features
        
        return out
