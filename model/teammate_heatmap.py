"""小地图队友残差热图等变网络定义与部署导出模块"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from replay.teammate_heatmap import (
    DEFAULT_HEATMAP_THRESHOLDS,
    DEFAULT_HUE_SIGMA_DEG,
    DEFAULT_SAT_NORM,
    DEFAULT_VAL_NORM,
    HEATMAP_INPUT_SIZE,
    HEATMAP_OUTPUT_SIZE,
)


class S2BatchNorm2d(nn.Module):
    """双槽严格共享统计量与仿射参数的批归一化层"""

    def __init__(self, c_half: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        super().__init__()
        self.c_half = int(c_half)
        self.bn = nn.BatchNorm2d(self.c_half, eps=eps, momentum=momentum)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        y = x.reshape(b, 2, self.c_half, h, w).reshape(b * 2, self.c_half, h, w)
        y = self.bn(y)
        return y.reshape(b, 2, self.c_half, h, w).reshape(b, c, h, w)


def _fold_conv_bn(
    weight: torch.Tensor,
    bn: nn.BatchNorm2d,
    *,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
) -> nn.Conv2d:
    """用双精度算术将等变卷积与共享批归一化精确折叠为普通卷积"""
    w64 = weight.detach().double()
    gamma = bn.weight.detach().double().repeat(2)
    beta = bn.bias.detach().double().repeat(2)
    mean = bn.running_mean.detach().double().repeat(2)
    var = bn.running_var.detach().double().repeat(2)
    scale = gamma / torch.sqrt(var + float(bn.eps))
    wf = (w64 * scale.view(-1, 1, 1, 1)).float()
    bf = (beta - mean * scale).float()

    out_ch = int(wf.shape[0])
    in_ch = int(wf.shape[1]) * int(groups)
    kh, kw = int(wf.shape[2]), int(wf.shape[3])
    conv = nn.Conv2d(
        in_ch,
        out_ch,
        kernel_size=(kh, kw),
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        bias=True,
    )
    with torch.no_grad():
        conv.weight.copy_(wf)
        conv.bias.copy_(bf)
    return conv


class S2Stem(nn.Module):
    """步长为二的四乘四双槽等变下采样输入层 支持五通道或六通道"""

    def __init__(self, in_ch: int, c1_half: int) -> None:
        super().__init__()
        if in_ch not in (5, 6):
            raise ValueError(f"S2Stem expects in_ch in (5, 6), got {in_ch}")
        self.in_ch = int(in_ch)
        self.c1_half = int(c1_half)
        std = math.sqrt(2.0 / (self.in_ch * 16.0))
        self.w_bgr = nn.Parameter(torch.randn(self.c1_half, 3, 4, 4) * std)
        self.w_self = nn.Parameter(torch.randn(self.c1_half, 1, 4, 4) * std)
        self.w_other = nn.Parameter(torch.randn(self.c1_half, 1, 4, 4) * std)
        if self.in_ch == 6:
            self.w_ctr = nn.Parameter(torch.randn(self.c1_half, 1, 4, 4) * std)
        else:
            self.register_parameter("w_ctr", None)
        self.bn = S2BatchNorm2d(self.c1_half)

    def build_weight(self) -> torch.Tensor:
        """按双槽对称交换关系拼接完整卷积核"""
        if self.w_ctr is not None:
            top = torch.cat([self.w_bgr, self.w_self, self.w_other, self.w_ctr], dim=1)
            bot = torch.cat([self.w_bgr, self.w_other, self.w_self, self.w_ctr], dim=1)
        else:
            top = torch.cat([self.w_bgr, self.w_self, self.w_other], dim=1)
            bot = torch.cat([self.w_bgr, self.w_other, self.w_self], dim=1)
        return torch.cat([top, bot], dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(F.conv2d(x, self.build_weight(), stride=2, padding=1))

    def to_deploy(self) -> nn.Conv2d:
        """导出折叠批归一化后的普通卷积部署层"""
        return _fold_conv_bn(self.build_weight(), self.bn.bn, stride=2, padding=1, dilation=1, groups=1)


class S2DW(nn.Module):
    """三乘三双槽等变深度卷积层"""

    def __init__(self, c_half: int, dil: int = 1) -> None:
        super().__init__()
        self.c_half = int(c_half)
        self.dil = int(dil)
        self.w_dw = nn.Parameter(torch.randn(self.c_half, 1, 3, 3) * math.sqrt(2.0 / 9.0))
        self.bn = S2BatchNorm2d(self.c_half)

    def build_weight(self) -> torch.Tensor:
        """沿输出通道复制卷积核保证双槽严格等变"""
        return torch.cat([self.w_dw, self.w_dw], dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(
            F.conv2d(x, self.build_weight(), padding=self.dil, dilation=self.dil, groups=self.c_half * 2)
        )

    def to_deploy(self) -> nn.Conv2d:
        """导出折叠批归一化后的深度卷积部署层"""
        return _fold_conv_bn(
            self.build_weight(),
            self.bn.bn,
            stride=1,
            padding=self.dil,
            dilation=self.dil,
            groups=self.c_half * 2,
        )


class S2PW(nn.Module):
    """一乘一块循环双槽等变逐点卷积层"""

    def __init__(self, ci_half: int, co_half: int) -> None:
        super().__init__()
        self.ci_half = int(ci_half)
        self.co_half = int(co_half)
        std = math.sqrt(2.0 / (2.0 * self.ci_half))
        self.A = nn.Parameter(torch.randn(self.co_half, self.ci_half, 1, 1) * std)
        self.B = nn.Parameter(torch.randn(self.co_half, self.ci_half, 1, 1) * std)
        self.bn = S2BatchNorm2d(self.co_half)

    def build_weight(self) -> torch.Tensor:
        """构造二乘二块循环权重矩阵"""
        top = torch.cat([self.A, self.B], dim=1)
        bot = torch.cat([self.B, self.A], dim=1)
        return torch.cat([top, bot], dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(F.conv2d(x, self.build_weight()))

    def to_deploy(self) -> nn.Conv2d:
        """导出折叠批归一化后的逐点卷积部署层"""
        return _fold_conv_bn(self.build_weight(), self.bn.bn, stride=1, padding=0, dilation=1, groups=1)


class DeployDWSep(nn.Module):
    """部署态深度可分离残差块"""

    def __init__(self, dw: nn.Conv2d, pw: nn.Conv2d, res: bool) -> None:
        super().__init__()
        self.dw = dw
        self.pw = pw
        self.res = bool(res)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.dw(x), inplace=False)
        y = self.pw(y)
        if self.res:
            y = y + x
        return F.relu(y, inplace=False)


class S2DWSep(nn.Module):
    """双槽等变深度可分离残差块"""

    def __init__(self, ci_half: int, co_half: int, dil: int = 1, res: bool = True) -> None:
        super().__init__()
        self.res = bool(res and (ci_half == co_half))
        self.dw = S2DW(ci_half, dil=dil)
        self.pw = S2PW(ci_half, co_half)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.dw(x), inplace=False)
        y = self.pw(y)
        if self.res:
            y = y + x
        return F.relu(y, inplace=False)

    def to_deploy(self) -> DeployDWSep:
        """导出部署态残差块"""
        return DeployDWSep(self.dw.to_deploy(), self.pw.to_deploy(), res=self.res)


class S2Head(nn.Module):
    """双槽等变一乘一输出头 小方差初始化稳定首步损失"""

    def __init__(self, c1_half: int, init_bias: float = -2.5) -> None:
        super().__init__()
        self.c1_half = int(c1_half)
        self.w_self = nn.Parameter(torch.randn(1, self.c1_half, 1, 1) * 0.04)
        self.w_other = nn.Parameter(torch.randn(1, self.c1_half, 1, 1) * 0.04)
        self.bias = nn.Parameter(torch.tensor(float(init_bias)))

    def build_weight(self) -> torch.Tensor:
        """构造对称输出头权重矩阵"""
        top = torch.cat([self.w_self, self.w_other], dim=1)
        bot = torch.cat([self.w_other, self.w_self], dim=1)
        return torch.cat([top, bot], dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.build_weight(), self.bias.expand(2))

    def to_deploy(self) -> nn.Conv2d:
        """导出部署态输出头卷积层"""
        conv = nn.Conv2d(self.c1_half * 2, 2, kernel_size=1, bias=True)
        with torch.no_grad():
            conv.weight.copy_(self.build_weight().detach())
            conv.bias.copy_(self.bias.detach().expand(2))
        return conv


class DeployUNet33(nn.Module):
    """无批归一化 无切片 无拼接的纯直筒三尺度部署网络"""

    def __init__(
        self,
        stem: nn.Conv2d,
        e1: DeployDWSep,
        e2a: DeployDWSep,
        e2b: DeployDWSep,
        e2c: DeployDWSep,
        e3a: DeployDWSep,
        e3b: DeployDWSep,
        e3c: DeployDWSep,
        up32: nn.Conv2d,
        d2: DeployDWSep,
        up21: nn.Conv2d,
        d1: DeployDWSep,
        head: nn.Conv2d,
    ) -> None:
        super().__init__()
        self.stem = stem
        self.e1 = e1
        self.down12 = nn.AvgPool2d(2, 2)
        self.e2a = e2a
        self.e2b = e2b
        self.e2c = e2c
        self.down23 = nn.AvgPool2d(2, 2)
        self.e3a = e3a
        self.e3b = e3b
        self.e3c = e3c
        self.up32 = up32
        self.d2 = d2
        self.up21 = up21
        self.d1 = d1
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.e1(F.relu(self.stem(x), inplace=False))
        f2 = self.e2c(self.e2b(self.e2a(self.down12(f1))))
        f3 = self.e3c(self.e3b(self.e3a(self.down23(f2))))
        u2 = F.relu(self.up32(F.interpolate(f3, scale_factor=2.0, mode="nearest")) + f2, inplace=False)
        d2 = self.d2(u2)
        u1 = F.relu(self.up21(F.interpolate(d2, scale_factor=2.0, mode="nearest")) + f1, inplace=False)
        return self.head(self.d1(u1))


class S2BlockCircUNet33(nn.Module):
    """三尺度双槽块循环严格等变小地图残差热图网络"""

    def __init__(
        self,
        c1_half: int = 8,
        c2_half: int = 16,
        c3_half: int = 24,
        in_ch: int = 5,
    ) -> None:
        super().__init__()
        self.c1_half = int(c1_half)
        self.c2_half = int(c2_half)
        self.c3_half = int(c3_half)
        self.in_ch = int(in_ch)

        self.stem = S2Stem(self.in_ch, self.c1_half)
        self.e1 = S2DWSep(self.c1_half, self.c1_half, dil=1, res=True)
        self.down12 = nn.AvgPool2d(2, 2)
        self.e2a = S2DWSep(self.c1_half, self.c2_half, dil=1, res=False)
        self.e2b = S2DWSep(self.c2_half, self.c2_half, dil=1, res=True)
        self.e2c = S2DWSep(self.c2_half, self.c2_half, dil=2, res=True)
        self.down23 = nn.AvgPool2d(2, 2)
        self.e3a = S2DWSep(self.c2_half, self.c3_half, dil=1, res=False)
        self.e3b = S2DWSep(self.c3_half, self.c3_half, dil=1, res=True)
        self.e3c = S2DWSep(self.c3_half, self.c3_half, dil=2, res=True)
        self.up32 = S2PW(self.c3_half, self.c2_half)
        self.d2 = S2DWSep(self.c2_half, self.c2_half, dil=1, res=True)
        self.up21 = S2PW(self.c2_half, self.c1_half)
        self.d1 = S2DWSep(self.c1_half, self.c1_half, dil=1, res=True)
        self.head = S2Head(self.c1_half, init_bias=-2.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.e1(F.relu(self.stem(x), inplace=False))
        f2 = self.e2c(self.e2b(self.e2a(self.down12(f1))))
        f3 = self.e3c(self.e3b(self.e3a(self.down23(f2))))
        u2 = F.relu(self.up32(F.interpolate(f3, scale_factor=2.0, mode="nearest")) + f2, inplace=False)
        d2 = self.d2(u2)
        u1 = F.relu(self.up21(F.interpolate(d2, scale_factor=2.0, mode="nearest")) + f1, inplace=False)
        return self.head(self.d1(u1))

    def to_deploy_module(self) -> DeployUNet33:
        """将当前等变网络精确折叠为纯直筒部署模块"""
        return DeployUNet33(
            self.stem.to_deploy(),
            self.e1.to_deploy(),
            self.e2a.to_deploy(),
            self.e2b.to_deploy(),
            self.e2c.to_deploy(),
            self.e3a.to_deploy(),
            self.e3b.to_deploy(),
            self.e3c.to_deploy(),
            self.up32.to_deploy(),
            self.d2.to_deploy(),
            self.up21.to_deploy(),
            self.d1.to_deploy(),
            self.head.to_deploy(),
        ).eval()


def export_teammate_heatmap_onnx(
    model: S2BlockCircUNet33,
    out_fp32_path: Path | str,
    *,
    out_fp16_path: Path | str | None = None,
    meta_path: Path | str | None = None,
    meta_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """将等变热图模型折叠并导出动态批量 FP32 与可选 FP16 ONNX 及元数据"""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    p32 = Path(out_fp32_path)
    p32.parent.mkdir(parents=True, exist_ok=True)

    was_train = model.training
    deploy = model.eval().to_deploy_module().cpu().eval()
    if was_train:
        model.train()

    # 先导出到内存字节流再落盘 彻底规避 Windows 中文路径底层写入失败
    dummy = torch.zeros((1, model.in_ch, HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE), dtype=torch.float32)
    buf32 = io.BytesIO()
    torch.onnx.export(
        deploy,
        dummy,
        buf32,
        dynamo=False,
        opset_version=13,
        input_names=["x"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}},
        do_constant_folding=True,
    )
    bytes32 = buf32.getvalue()
    m32 = onnx.load_from_string(bytes32)
    onnx.checker.check_model(m32)
    p32.write_bytes(bytes32)
    op_types = sorted({n.op_type for n in m32.graph.node})

    info: dict[str, Any] = {
        "arch": "S2BlockCircUNet33",
        "c_halves": [model.c1_half, model.c2_half, model.c3_half],
        "in_ch": model.in_ch,
        "params": int(sum(p.numel() for p in model.parameters())),
        "input_shape": ["batch", model.in_ch, HEATMAP_INPUT_SIZE, HEATMAP_INPUT_SIZE],
        "output_shape": ["batch", 2, HEATMAP_OUTPUT_SIZE, HEATMAP_OUTPUT_SIZE],
        "op_types": op_types,
        "fp32_bytes": len(bytes32),
        "fp32_sha256": hashlib.sha256(bytes32).hexdigest(),
        "input_formula": {
            "ch0_2": "(mm_bgr_96 - atlas_bgr_96) / 255.0 with invalid black corners zeroed",
            "ch3_4": "exp(-0.5 * (dh / hue_sigma_deg)^2) * clip(S / sat_norm, 0, 1) * clip(V / val_norm, 0, 1)",
            "hue_sigma_deg": DEFAULT_HUE_SIGMA_DEG,
            "sat_norm": DEFAULT_SAT_NORM,
            "val_norm": DEFAULT_VAL_NORM,
        },
        "recommended_thresholds": dict(DEFAULT_HEATMAP_THRESHOLDS),
    }

    if out_fp16_path is not None:
        p16 = Path(out_fp16_path)
        p16.parent.mkdir(parents=True, exist_ok=True)
        m16 = copy.deepcopy(m32)
        consumers: dict[str, set[str]] = {}
        for node in m16.graph.node:
            for inp in node.input:
                if inp:
                    consumers.setdefault(inp, set()).add(node.op_type)

        # 仅将算子权重与偏置转为半精度 并前置 Cast 节点保持算子浮点计算精度
        cast_nodes = []
        rename_map: dict[str, str] = {}
        new_inits = []
        for init in m16.graph.initializer:
            ops_using = consumers.get(init.name, set())
            if (
                init.data_type == TensorProto.FLOAT
                and len(ops_using) > 0
                and ops_using.issubset({"Conv", "Gemm", "MatMul", "Mul", "Add"})
            ):
                arr16 = numpy_helper.to_array(init).astype(np.float16)
                new_inits.append(numpy_helper.from_array(arr16, name=init.name))
                out_name = f"{init.name}__f32"
                rename_map[init.name] = out_name
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[init.name],
                        outputs=[out_name],
                        to=TensorProto.FLOAT,
                        name=f"Cast_{init.name}",
                    )
                )
            else:
                new_inits.append(init)

        del m16.graph.initializer[:]
        m16.graph.initializer.extend(new_inits)
        for node in m16.graph.node:
            for i, inp in enumerate(node.input):
                if inp in rename_map:
                    node.input[i] = rename_map[inp]
        existing_nodes = list(m16.graph.node)
        del m16.graph.node[:]
        m16.graph.node.extend(cast_nodes + existing_nodes)

        onnx.checker.check_model(m16)
        bytes16 = m16.SerializeToString()
        p16.write_bytes(bytes16)
        info["fp16_bytes"] = len(bytes16)
        info["fp16_sha256"] = hashlib.sha256(bytes16).hexdigest()

    if meta_extra:
        info.update(dict(meta_extra))

    if meta_path is not None:
        mp = Path(meta_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    return info
