"""无底图双槽置换等变小地图燕尾标检测网络与 FP32 FP16 ONNX 导出工具"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from replay.teammate_dart160 import (
    DART160_DEFAULT_ALPHA_SHAPE,
    DART160_DEFAULT_DM,
    DART160_DEFAULT_INTERIOR_HALF_PX,
    DART160_DEFAULT_OFF_SCALE,
    DART160_DEFAULT_ORTH_PEN,
    DART160_GRID_SIZE,
    DART160_INPUT_SIZE,
    DEFAULT_DART160_THRESHOLDS,
)


class S2SplitPermConv2d(nn.Module):
    """共享对称与双槽查询分块参数的严格置换等变卷积层"""

    def __init__(
        self,
        in_sym: int,
        in_q: int,
        out_sym: int,
        out_q: int,
        k: int = 3,
        s: int = 1,
        p: int = 1,
        bias: bool = False,
        anti_saddle_init: bool = True,
        is_first_layer: bool = False,
        is_head: bool = False,
        branch_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_sym = in_sym
        self.in_q = in_q
        self.out_sym = out_sym
        self.out_q = out_q
        self.k = k
        self.s = s
        self.p = p
        self.use_bias = bias

        in_tot = in_sym + 2 * in_q
        bound = 1.0 / math.sqrt(max(1, in_tot * k * k))

        self.w_ss = nn.Parameter(torch.empty(out_sym, in_sym, k, k))
        self.w_sq = nn.Parameter(torch.empty(out_sym, in_q, k, k))
        self.w_qs = nn.Parameter(torch.empty(out_q, in_sym, k, k))
        self.w_self = nn.Parameter(torch.empty(out_q, in_q, k, k))
        self.w_cross = nn.Parameter(torch.empty(out_q, in_q, k, k))

        if anti_saddle_init:
            # 破除自项与交叉项同幅初始化鞍点 防止双槽响应坍缩为对称均值
            nn.init.uniform_(self.w_ss, -bound, bound)
            nn.init.uniform_(self.w_qs, -bound, bound)
            nn.init.uniform_(self.w_sq, -0.5 * bound, 0.5 * bound)
            nn.init.zeros_(self.w_cross)
            if is_head:
                nn.init.normal_(self.w_self, 0.0, 0.06)
            else:
                std_q = float(branch_scale) * math.sqrt(2.0 / max(1, in_q * k * k))
                nn.init.normal_(self.w_self, 0.0, std_q)
            if is_first_layer and out_q >= 2 and in_q >= 1 and k == 3:
                with torch.no_grad():
                    self.w_self[0, 0, 1, 1] = 0.85
                    self.w_self[1, 0, 1, 1] = -0.85
        else:
            for w in (self.w_ss, self.w_sq, self.w_qs, self.w_self, self.w_cross):
                nn.init.uniform_(w, -bound, bound)

        if bias:
            self.b_sym = nn.Parameter(torch.zeros(out_sym))
            self.b_q = nn.Parameter(torch.zeros(out_q))
        else:
            self.register_parameter("b_sym", None)
            self.register_parameter("b_q", None)

    def build_weight_bias(self, dtype: torch.dtype | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """拼接完整分块置换对称卷积核与偏置向量"""
        w_ss, w_sq, w_qs, w_self, w_cross = self.w_ss, self.w_sq, self.w_qs, self.w_self, self.w_cross
        if dtype is not None:
            w_ss = w_ss.to(dtype)
            w_sq = w_sq.to(dtype)
            w_qs = w_qs.to(dtype)
            w_self = w_self.to(dtype)
            w_cross = w_cross.to(dtype)
        row_sym = torch.cat([w_ss, w_sq, w_sq], dim=1)
        row_s0 = torch.cat([w_qs, w_self, w_cross], dim=1)
        row_s1 = torch.cat([w_qs, w_cross, w_self], dim=1)
        w = torch.cat([row_sym, row_s0, row_s1], dim=0)
        if self.use_bias:
            b_sym, b_q = self.b_sym, self.b_q
            if dtype is not None:
                b_sym = b_sym.to(dtype)
                b_q = b_q.to(dtype)
            b = torch.cat([b_sym, b_q, b_q], dim=0)
        else:
            b = None
        return w, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b = self.build_weight_bias()
        return F.conv2d(x, w, b, stride=self.s, padding=self.p)


class S2SplitPermBN(nn.Module):
    """在双槽查询分支之间共享统计参数的严格置换等变批归一化"""

    def __init__(self, out_sym: int, out_q: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        super().__init__()
        self.out_sym = out_sym
        self.out_q = out_q
        self.bn_sym = nn.BatchNorm2d(out_sym, eps=eps, momentum=momentum)
        self.bn_q = nn.BatchNorm2d(out_q, eps=eps, momentum=momentum)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_sym = self.bn_sym(x[:, : self.out_sym])
        q0 = x[:, self.out_sym : self.out_sym + self.out_q]
        q1 = x[:, self.out_sym + self.out_q :]
        q_bn = self.bn_q(torch.cat([q0, q1], dim=0))
        y0, y1 = torch.chunk(q_bn, 2, dim=0)
        return torch.cat([y_sym, y0, y1], dim=1)

    def get_folded_params_f64(self) -> tuple[torch.Tensor, torch.Tensor]:
        """以双精度导出部署折叠所需的逐通道缩放与偏置"""
        mean = torch.cat([self.bn_sym.running_mean, self.bn_q.running_mean, self.bn_q.running_mean]).detach().to(torch.float64)
        var = torch.cat([self.bn_sym.running_var, self.bn_q.running_var, self.bn_q.running_var]).detach().to(torch.float64)
        gamma = torch.cat([self.bn_sym.weight, self.bn_q.weight, self.bn_q.weight]).detach().to(torch.float64)
        beta = torch.cat([self.bn_sym.bias, self.bn_q.bias, self.bn_q.bias]).detach().to(torch.float64)
        scale = gamma / torch.sqrt(var + float(self.bn_sym.eps))
        bias = beta - mean * scale
        return scale, bias


def _fold_s2_conv_bn_f64(conv: S2SplitPermConv2d, bn: S2SplitPermBN) -> tuple[torch.Tensor, torch.Tensor]:
    """在双精度下将等变卷积与等变批归一化解析折叠"""
    w, _ = conv.build_weight_bias(dtype=torch.float64)
    scale, bias = bn.get_folded_params_f64()
    return w.detach() * scale.view(-1, 1, 1, 1), bias


def _fold_s2_conv_bn_to_module(conv: S2SplitPermConv2d, bn: S2SplitPermBN) -> nn.Conv2d:
    """将等变卷积与等变批归一化折叠为标准单分支部署卷积"""
    w, b = _fold_s2_conv_bn_f64(conv, bn)
    c_out = nn.Conv2d(w.shape[1], w.shape[0], kernel_size=conv.k, stride=conv.s, padding=conv.p, bias=True)
    c_out.weight.data.copy_(w.to(torch.float32))
    c_out.bias.data.copy_(b.to(torch.float32))
    return c_out


class S2SplitPermRepBlock(nn.Module):
    """可重参数化双槽置换等变残差块 部署态精确折叠为单个三乘三卷积"""

    def __init__(self, in_sym: int, in_q: int, out_sym: int, out_q: int, s: int = 1, relu: bool = True) -> None:
        super().__init__()
        self.in_sym = in_sym
        self.in_q = in_q
        self.out_sym = out_sym
        self.out_q = out_q
        self.s = s
        self.relu = relu
        self.c3 = S2SplitPermConv2d(in_sym, in_q, out_sym, out_q, k=3, s=s, p=1, bias=False, branch_scale=0.707)
        self.bn3 = S2SplitPermBN(out_sym, out_q)
        self.c1 = S2SplitPermConv2d(in_sym, in_q, out_sym, out_q, k=1, s=s, p=0, bias=False, branch_scale=0.707)
        self.bn1 = S2SplitPermBN(out_sym, out_q)
        self.bn_id = S2SplitPermBN(out_sym, out_q) if (in_sym == out_sym and in_q == out_q and s == 1) else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn3(self.c3(x)) + self.bn1(self.c1(x))
        if self.bn_id is not None:
            out = out + self.bn_id(x)
        return F.relu(out, inplace=True) if self.relu else out

    def fold_to_conv3x3(self) -> nn.Conv2d:
        """解析合并三乘三 一乘一及恒等批归一化分支为单一部署卷积"""
        w3, b3 = _fold_s2_conv_bn_f64(self.c3, self.bn3)
        w1, b1 = _fold_s2_conv_bn_f64(self.c1, self.bn1)
        w = w3 + F.pad(w1, (1, 1, 1, 1))
        b = b3 + b1
        if self.bn_id is not None:
            scale_id, bias_id = self.bn_id.get_folded_params_f64()
            w_id = torch.zeros_like(w)
            idx = torch.arange(w.shape[0], device=w.device)
            w_id[idx, idx, 1, 1] = scale_id
            w = w + w_id
            b = b + bias_id
        c_out = nn.Conv2d(w.shape[1], w.shape[0], kernel_size=3, stride=self.s, padding=1, bias=True)
        c_out.weight.data.copy_(w.to(torch.float32))
        c_out.bias.data.copy_(b.to(torch.float32))
        return c_out


class S2SplitPermNet160Deploy(nn.Module):
    """无切片 无拼接 无批归一化的纯直筒部署态检测网络"""

    def __init__(self, net: S2SplitPermNet160) -> None:
        super().__init__()
        self.s1 = _fold_s2_conv_bn_to_module(net.s1_c, net.s1_b)
        self.s80 = net.s80.fold_to_conv3x3()
        self.s2 = _fold_s2_conv_bn_to_module(net.s2_c, net.s2_b)
        self.b1 = net.b1.fold_to_conv3x3()
        self.p1 = nn.AvgPool2d(2, 2)
        self.d1 = _fold_s2_conv_bn_to_module(net.d1_c, net.d1_b)
        self.d2 = _fold_s2_conv_bn_to_module(net.d2_c, net.d2_b)
        self.up_proj = _fold_s2_conv_bn_to_module(net.up_c, net.up_b)
        self.f1 = net.f1.fold_to_conv3x3()
        wh, bh = net.head.build_weight_bias(dtype=torch.float64)
        self.head = nn.Conv2d(wh.shape[1], wh.shape[0], kernel_size=1, stride=1, padding=0, bias=True)
        self.head.weight.data.copy_(wh.detach().to(torch.float32))
        self.head.bias.data.copy_(bh.detach().to(torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.s1(x), inplace=True)
        x = F.relu(self.s80(x), inplace=True)
        x = F.relu(self.s2(x), inplace=True)
        skip40 = F.relu(self.b1(x), inplace=True)
        d = F.relu(self.d1(self.p1(skip40)), inplace=True)
        d = F.relu(self.d2(d), inplace=True)
        up = F.interpolate(d, scale_factor=2, mode="nearest")
        x = F.relu(self.up_proj(up) + skip40, inplace=True)
        x = F.relu(self.f1(x), inplace=True)
        return self.head(x)


class S2SplitPermNet160(nn.Module):
    """六通道输入七通道输出的置换等变无底图燕尾标检测网络"""

    def __init__(self) -> None:
        super().__init__()
        self.s1_c = S2SplitPermConv2d(4, 1, 4, 2, k=3, s=2, p=1, bias=False, is_first_layer=True)
        self.s1_b = S2SplitPermBN(4, 2)
        self.s80 = S2SplitPermRepBlock(4, 2, 8, 4, s=1, relu=True)
        self.s2_c = S2SplitPermConv2d(8, 4, 8, 4, k=3, s=2, p=1, bias=False)
        self.s2_b = S2SplitPermBN(8, 4)
        self.b1 = S2SplitPermRepBlock(8, 4, 8, 4, s=1, relu=True)
        self.p1 = nn.AvgPool2d(2, 2)
        self.d1_c = S2SplitPermConv2d(8, 4, 12, 6, k=3, s=1, p=1, bias=False)
        self.d1_b = S2SplitPermBN(12, 6)
        self.d2_c = S2SplitPermConv2d(12, 6, 12, 6, k=3, s=1, p=1, bias=False)
        self.d2_b = S2SplitPermBN(12, 6)
        self.up_c = S2SplitPermConv2d(12, 6, 8, 4, k=1, s=1, p=0, bias=False)
        self.up_b = S2SplitPermBN(8, 4)
        self.f1 = S2SplitPermRepBlock(8, 4, 8, 4, s=1, relu=True)
        self.head = S2SplitPermConv2d(8, 4, 1, 3, k=1, s=1, p=0, bias=True, is_head=True)

        with torch.no_grad():
            self.head.b_sym.fill_(-3.5)
            self.head.b_q.copy_(torch.tensor([-3.5, 0.0, 0.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.s1_b(self.s1_c(x)), inplace=True)
        x = self.s80(x)
        x = F.relu(self.s2_b(self.s2_c(x)), inplace=True)
        skip40 = self.b1(x)
        d = F.relu(self.d1_b(self.d1_c(self.p1(skip40))), inplace=True)
        d = F.relu(self.d2_b(self.d2_c(d)), inplace=True)
        up = F.interpolate(d, scale_factor=2, mode="nearest")
        x = F.relu(self.up_b(self.up_c(up)) + skip40, inplace=True)
        x = self.f1(x)
        return self.head(x)

    def to_deploy_module(self) -> S2SplitPermNet160Deploy:
        """将当前训练态检测网络精确折叠为部署态模块"""
        return S2SplitPermNet160Deploy(self).eval()


def s2_antisym_ratio(conv: S2SplitPermConv2d) -> float:
    """计算双槽自项与交叉项反对称比值 用于监控槽位坍缩风险"""
    with torch.no_grad():
        num = float(torch.linalg.norm(conv.w_self - conv.w_cross).item())
        den = max(float(torch.linalg.norm(conv.w_self + conv.w_cross).item()), 1e-8)
    return num / den


def export_teammate_dart160_onnx(
    model: S2SplitPermNet160,
    out_fp32_path: Path | str,
    *,
    out_fp16_path: Path | str | None = None,
    meta_path: Path | str | None = None,
    dm: float = DART160_DEFAULT_DM,
    orth_pen: float = DART160_DEFAULT_ORTH_PEN,
    off_scale: float = DART160_DEFAULT_OFF_SCALE,
    alpha_shape: float = DART160_DEFAULT_ALPHA_SHAPE,
    interior_half_px: float = DART160_DEFAULT_INTERIOR_HALF_PX,
    recommended_thresholds: Mapping[str, Any] | None = None,
    meta_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """将无底图等变网络折叠并导出动态批量 FP32 与半精度权重 FP16 ONNX 及元数据"""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    p32 = Path(out_fp32_path)
    p32.parent.mkdir(parents=True, exist_ok=True)

    was_train = model.training
    deploy = model.eval().to_deploy_module().cpu().eval()
    if was_train:
        model.train()

    # 先导出到内存字节流再落盘 避免 Windows 中文路径底层写入失败
    dummy = torch.zeros((1, 6, DART160_INPUT_SIZE, DART160_INPUT_SIZE), dtype=torch.float32)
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
    m32.doc_string = ""
    m32.graph.doc_string = ""
    onnx.checker.check_model(m32)
    bytes32 = m32.SerializeToString()
    p32.write_bytes(bytes32)
    op_types = sorted({n.op_type for n in m32.graph.node})

    thr_out = dict(DEFAULT_DART160_THRESHOLDS) if recommended_thresholds is None else dict(recommended_thresholds)
    info: dict[str, Any] = {
        "schema": "teammate_dart160_v2",
        "arch": "S2SplitPermNet160",
        "train_params": int(sum(p.numel() for p in model.parameters())),
        "deploy_params": int(sum(p.numel() for p in deploy.parameters())),
        "input_shape": ["batch", 6, DART160_INPUT_SIZE, DART160_INPUT_SIZE],
        "output_shape": ["batch", 7, DART160_GRID_SIZE, DART160_GRID_SIZE],
        "op_types": op_types,
        "fp32_bytes": len(bytes32),
        "fp32_sha256": hashlib.sha256(bytes32).hexdigest(),
        "input_formula": {
            "ch0": "(Y - 128) / 128",
            "ch1": "(Y - box9(Y)) / 64",
            "ch2": "hypot(Cr_dm, Cb_dm) / 128",
            "ch3": "exp(-r^2 / (2 * 4.5^2)) centered at 79.5",
            "ch4_5": "dot(cc_dm / 128, u_s) - orth_pen * abs(cross(cc_dm / 128, u_s))",
            "dm": float(dm),
            "orth_pen": float(orth_pen),
            "off_scale": float(off_scale),
            "alpha_shape": float(alpha_shape),
            "interior_half_px": float(interior_half_px),
        },
        "recommended_thresholds": thr_out,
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
        del m16.graph.value_info[:]
        m16.doc_string = ""
        m16.graph.doc_string = ""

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
        mp.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return info
