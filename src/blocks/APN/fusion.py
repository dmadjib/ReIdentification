import torch
import torch.nn as nn
import torch.nn.functional as F

class IQAFusionModule(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, 1),
            nn.Sigmoid()
        )


    def forward(self, apn_features, apan_features, iqa_score):
        iqa_score = iqa_score.reshape(-1, 1)
            
        alpha = self.mlp(iqa_score)

        fused_features = torch.cat((alpha * apan_features, (1.0 - alpha) * apn_features), dim=1)
        
        return fused_features
