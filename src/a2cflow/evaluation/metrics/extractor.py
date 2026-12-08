import torch
from torch import nn

from .models import minkowskinet, pointnet, rangenet, spvcnn


class FeatureExtractor(nn.Module):
    """Frozen range, point, and voxel features used by the R2Flow protocol."""

    def __init__(self):
        super().__init__()
        weights = "https://github.com/kazuto1011/r2flow/releases/download/weights/"
        rangenet53_url = (
            "https://www.ipb.uni-bonn.de/html/projects/bonnetal/"
            "lidar/semantic/models/darknet53-1024.tar.gz"
        )
        self.frd, self.frd_preprocess = rangenet.pretrained_model(rangenet53_url)
        self.frid, self.frid_preprocess = rangenet.pretrained_model(
            weights + "rangenet21_lidm.tar.gz"
        )
        self.range_postprocess = rangenet.PostProcess()
        self.fpd = pointnet.pretrained_model()
        (
            self.fsvd,
            self.fsvd_preprocess,
            self.fsvd_postprocess,
        ) = minkowskinet.pretrained_model(weights + "minkowskinet_lidm.tar.gz")
        (
            self.fpvd,
            self.fpvd_preprocess,
            self.fpvd_postprocess,
        ) = spvcnn.pretrained_model(weights + "spvcnn_lidm.tar.gz")
        self.eval().requires_grad_(False)

    def forward(self, image: torch.Tensor, point_cloud: torch.Tensor):
        return {
            "FRD": self.range_postprocess(
                self.frd(self.frd_preprocess(image)), "subsample"
            ),
            "FRID": self.range_postprocess(
                self.frid(self.frid_preprocess(image[:, :4])), "depth"
            ),
            "FPD": self.fpd(point_cloud.transpose(1, 2) / 80.0),
            "FSVD": self.fsvd_postprocess(self.fsvd(self.fsvd_preprocess(point_cloud))),
            "FPVD": self.fpvd_postprocess(self.fpvd(self.fpvd_preprocess(point_cloud))),
        }
