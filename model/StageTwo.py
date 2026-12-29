import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import math
from model.Transformer_FGI import TransformerEncoder_FGI
def DensewithBN(in_fea, out_fea, normalize=True, dropout=False):
    layers = [nn.Linear(in_fea, out_fea)]
    if normalize == True:
        layers.append(nn.BatchNorm1d(num_features=out_fea))
    layers.append(nn.ReLU())
    #
    if dropout:
        layers.append(nn.Dropout(p=0.5))
    return layers
def ZFFN(in_fea, out_fea, normalize=True, dropout=False):
    layers = [nn.Linear(in_fea, out_fea)]
    if normalize == True:
        layers.append(nn.BatchNorm1d(num_features=out_fea))
    layers.append(nn.ReLU())
    if dropout:
        layers.append(nn.Dropout(p=0.5))
    return layers

class JEM(nn.Module):
    def __init__(self, hidden_dim, num_layers, num_heads, meta_num, ori_len, a_len, cau_len, type_num, num_category):
        super(JEM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.meta_num = meta_num
        self.ori_len = ori_len
        self.a_len = a_len
        self.cau_len = cau_len
        self.type_num = type_num
        self.num_category = num_category

        #self.z_len = self.ori_len + self.cau_len
        self.z_len = self.cau_len
        #
        self.transformer_encoder = TransformerEncoder_FGI(num_layers=self.num_layers, d_model=self.hidden_dim,
                                                          n_heads=self.num_heads, dim_feedforward=768, dropout=0.1)

        #type embedding
        self.type_embedding = torch.nn.Embedding(self.type_num, self.hidden_dim)



        #self.z_dense = nn.Sequential(*DensewithBN(self.z_len, self.z_len, dropout=True)) #
        self.z_dense = nn.Sequential(*DensewithBN(self.z_len * 2, self.z_len * 2, dropout=True))  #
        self.z_ffn = nn.Sequential(*ZFFN(self.z_len * 2, self.z_len * 2, dropout=True))  #
        self.out_linear = nn.Linear(self.z_len * 2, self.num_category)
        self.a_linear = nn.Linear(self.a_len, self.ori_len)


        self.linear1 = nn.Linear(self.z_len * 2, self.z_len * 2)
        self.linear2 = nn.Linear(self.z_len * 2, self.z_len * 2)

        self.dropout = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)
        self.activation = nn.ReLU()  


        self.norm1 = nn.LayerNorm(self.z_len * 2)
        self.norm2 = nn.LayerNorm(self.z_len * 2)
        # self.ori_cat_cau_dense = nn.Sequential(*DensewithBN(768+160, 768+160, dropout=True))
        # self.ori_cat_cau_linear = nn.Linear(768+160, 26)

        # self.meta_linear_cau = nn.Linear(13461, 768)
        # self.meta_linear_all = nn.Linear(5212, 1088)

        self.meta_embedding = nn.Linear(self.meta_num, self.ori_len)#768
        self.visual_map = nn.Linear(self.cau_len, self.cau_len, bias=False)
        nn.init.eye_(self.visual_map.weight)
        self.topic_fusion_weight = 0.05

    def compute_topic_update(self, mean_cau_visual_features, text_feature, topic_basis):
        # Both original and intervened views use this same map, scale and basis.
        visual_feature = F.normalize(self.visual_map(mean_cau_visual_features), dim=1)
        visual_feature = visual_feature * math.sqrt(self.cau_len)
        topic_reference = F.normalize(text_feature, dim=1) * math.sqrt(self.cau_len)
        coefficients = torch.bmm(topic_basis.transpose(1, 2),
                                 (topic_reference - visual_feature).unsqueeze(-1))
        return torch.bmm(topic_basis, coefficients).squeeze(-1)

    def forward(self, f_one,type_index, pe, lambda_f, lambda_m, return_upd=False):
        mean_visual_features = torch.mean(f_one['visual_feature'], dim=1)  # b * 768
        mean_VTM_visual_features = torch.mean(f_one['VTM_visual_feature'], dim=1)  # b *
        mean_cau_visual_features = torch.mean(f_one['cau_visual_feature'], dim=1)  # b *

        text_feature = f_one['topic_feature'].squeeze(1)
        VTM_text_feature = f_one['VTM_topic_feature'].squeeze(1)
        topic_basis = f_one['topic_basis']

        topic_update = self.compute_topic_update(
            mean_cau_visual_features, text_feature, topic_basis)
        if return_upd:
            mean_cau_aug_visual_features = torch.mean(f_one['cau_aug_visual_feature'], dim=1)
            aug_topic_update = self.compute_topic_update(
                mean_cau_aug_visual_features, text_feature, topic_basis)
            # Mean over videos of the squared L2 distance of actual fusion updates.
            update_difference = self.topic_fusion_weight * (topic_update - aug_topic_update)
            loss_upd = update_difference.square().sum(dim=1).mean()

        #z_features = 0.5*(0.2*cau_mean_visual_features+0.8*mean_visual_features) + 0.5*text_feature
        #z_features = mean_visual_features + 0.3 * text_feature

        a_features = 1.0 * mean_cau_visual_features + self.topic_fusion_weight * topic_update

        #a_features = 1.0 * mean_cau_visual_features + 1 * text_feature * 1
        #a_features =  1 * text_feature * 1


        b_features = mean_visual_features
        #
        z_features = torch.cat((a_features, b_features), dim=1)
        # z_features = a_features+b_features

        #
        #
        # z_features = torch.cat((ori_features, cau_features), dim=1)

        #z_features = self.z_dense(z_features)
        z_features = self.z_dense(z_features)
        # src2 = self.norm2(z_features)
        # src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        # z_features = z_features + self.dropout2(src2)



        z_features = z_features.unsqueeze(-1)
        # z_features_d = z_features_d.unsqueeze(-1)

        # m_output = self.embedding(m_output)

        type_encoding = self.type_embedding(type_index)
        type_encoding = type_encoding.unsqueeze(0).expand(z_features.shape[0], self.z_len * 2, -1)
        z_features = z_features + type_encoding + pe

        # z_features = z_features + pe

        z_features = self.transformer_encoder(z_features)

        z_features = z_features.mean(-1)



        output = self.out_linear(z_features)
        if return_upd:
            return output, loss_upd
        return output


