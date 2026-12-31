"""开箱视觉、单行 OCR 和传家宝识别"""

import os
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from _bootstrap import evo_log_list
import fake_game  # 先设临时数据目录
from fake_game import BLACK, load, report

import layout
import ocr
import paths
import storage
from pack_heirloom import has_heirloom
from pack_ocr import LineReader, Screen, compact_text, load_packs_config, normalize_hdr_frame
from pack_rewards import GRID_SEARCH, read_reward_currency, reward_grid, reward_lines
from pack_vision import PackScreenDetector, find_button
from pack_watcher import PackWatcher
from ui_calibration.geometry import image_to_normalized, normalized_to_image
from ui_calibration.models import CalibrationProfile, FieldCalibration, packs_rule_fingerprint
from ui_calibration.pack_calibrate import calibrate_pack_frame
from ui_calibration.profile_store import ProfileStore
from ui_calibration.resolver import RoiResolver
from ui_calibration.state import PACK_REWARD_REQUIRED_FIELDS


SAMPLE = fake_game.SHOTS / "packs" / "chooser-4x3.webp"
# 素材池 12-10 的选择页原图（简体、16:9、1920×1080）：设了心愿单，按钮下面有一栏浅色底和黄字提示，102 个稀有包
WISHLIST_SAMPLE = fake_game.SHOTS / "packs" / "chooser-wishlist-16x9.png"
# 素材池 12-10 的选择页（简体、16:11 拉伸、1920×1080、手柄）：按钮上的 Ⓐ 图标和字一起读成了"A开启2个"
GAMEPAD_SAMPLE = fake_game.SHOTS / "packs" / "chooser-gamepad-16x11.jpg"
REWARD_SAMPLES = Path(os.environ.get("EVO_PACK_REWARD_SAMPLES", SAMPLE.parent))


def vision_checks(out):
    boxes = [[[x, 0], [x + 5, 0], [x + 5, 5], [x, 5]] for x in (20, 5, 30)]
    result = SimpleNamespace(txts=("5 PACKS", " OPEN ", " "), scores=(0.94, 0.99, 0.1), boxes=boxes)
    engine = Mock(return_value=result)
    reader = LineReader(engine)
    line = BLACK[:22, :110]
    spaced = reader.read("button", line, keep_spaces=True)
    compact = reader.read("button", line)
    strict = reader.read("button", line, minimum=0.95)
    out["单行多个检测框按横坐标排序，保留空格或紧凑输出，置信度取最低有效值"] = (
        (spaced, compact, strict) == ("OPEN 5 PACKS", "OPEN5PACKS", "")
        and engine.call_count == 1 and not engine.call_args.kwargs
        and engine.call_args.args[0].shape[0] == reader.rules["height"] + 2 * reader.rules["vertical_padding"])
    result = SimpleNamespace(txts=("《Apex Legends》", "| 哥斯拉"), scores=(None, 0.95))
    engine.return_value = result
    out["缺少检测框位置或个别置信度时仍能保留活动箱完整名称"] = (
        reader.read("activity", line, keep_spaces=True) == "《Apex Legends》 | 哥斯拉")
    engine.return_value = SimpleNamespace(txts=("SS", "PACK REWARDS"), scores=(0.51, 0.96))
    out["标题左侧黏入低置信 cl_showpos 杂字时仍能提取高置信标题后缀"] = (
        reader.read_suffixes("cl-title", line, minimum=0.82) == ["PACKREWARDS"])
    detector = PackScreenDetector(engine)
    for text, expected in (("VEL: 0.00組合包獎勵", "batch"), ("POS 1.0 -2组合包奖励", "batch"),
                           ("VEL:0.00开启组合包", "chooser"), ("SHOP PACK REWARDS", "other")):
        with patch.object(detector.reader, "read_suffixes", return_value=[text]):
            out[f"叠字和标题合并时核对文字前缀 {text}"] = detector._read_title(255 - line) == expected
    out["标题字母受 cl_showpos 叠加产生变音符时折叠回基础字母且保留中文全角标点"] = (
        compact_text("PÄCK REWÄRDS") == "PACKREWARDS"
        and compact_text("普通（蓝色）") == "普通（蓝色）")
    lazy = ocr.LazyEngine(ocr.SMALL_CROP_PARAMS)
    out["空白画面通过外观排除，不加载识别引擎"] = (
        PackScreenDetector(lazy).read(BLACK).page == "other" and lazy.loads == 0 and lazy.calls == 0)

    button_frame = cv2.copyMakeBorder(BLACK, 0, 0, 440, 440, cv2.BORDER_CONSTANT)
    button_frame[1200:1204, 1712:2180] = (225, 225, 225)
    button_frame[1316:1320, 1740:2152] = (138, 136, 152)
    button = find_button(button_frame)
    out["3440×1440 白边按钮能配对 BGR 138、136、152 的暗底边"] = (
        button is not None and not button.orange and abs(button.top - 1200) <= 2 and abs(button.bottom - 1316) <= 2)
    banded = button_frame.copy()
    banded[1316:1320, 1740:2152] = (236, 236, 236)
    banded[1320:1390, 1500:2400] = (130, 120, 115)  # 设了心愿单时按钮下面那一栏的浅色底（素材池 12-10 那张的颜色）
    found = find_button(banded)
    out["按钮下面紧贴一整片浅色底时，仍按白色底边找到按钮"] = (
        found is not None and not found.orange and abs(found.top - 1200) <= 2 and abs(found.bottom - 1316) <= 2)
    button_frame[1200:1204, 1712:2180] = (65, 120, 215)
    hovered = find_button(button_frame)
    out["悬停橙边也能配对同样的暗底边"] = hovered is not None and hovered.orange
    high_button = BLACK[:1080, :1920].copy()
    high_button[827:832, 950:1310] = 225
    high_button[916:921, 970:1290] = 225
    shifted = find_button(high_button)
    out["1080p 提前出现的开启按钮可识别完整边框"] = shifted is not None and abs(shifted.top - 827) <= 2
    detector = PackScreenDetector(Mock())
    # 在按钮上方的箱型文字带放一条彩色文字，模拟 OCR 返回完整游戏标题。
    button_frame[1090:1110, 1860:1980] = (200, 80, 70)
    labels = ("《Apex Legends》 | 哥斯拉", "Apex 英雄 | 哥斯拉")
    with patch.object(detector.reader, "read", side_effect=labels) as read:
        out["中英文活动标题只返回活动名，不带游戏品牌前缀"] = (
            [detector._pack_type(button_frame, button) for _ in labels] == ["哥斯拉", "哥斯拉"]
            and read.call_count == 2)
    for kind, traditional, english in (("稀有", "稀有", "Rare"), ("史诗", "史詩", "Epic"),
                                       ("传说", "傳說", "Legendary")):
        names = (kind + "级心愿单", kind + "级心愿单组合包",
                 traditional + "級願望清單", traditional + "級願望清單組合包",
                 english + " Wishlist", english + " Wishlist Pack")
        with patch.object(detector.reader, "read", side_effect=names):
            out[f"{kind}心愿单的简繁英全名和简称都归入{kind}"] = (
                [detector._pack_type(button_frame, button) for _ in names] == [kind] * len(names))
    for label in ("心愿单", "心愿单生效", "願望清單", "Wishlist", "SpecialWishlistPack", "活动稀有级心愿单"):
        with patch.object(detector.reader, "read", return_value=label):
            out[f"心愿单提示或未知名称 {label} 不推断箱型"] = (
                detector._pack_type(button_frame, button) == Screen("chooser").pack_type)
    for group, names in (
        ("传奇/武器主题组合包", ("班加罗尔旗帜造型组合包", "傳說級狙擊槍組合包", "Legendary Sniper Pack",
                        "表情动作", "全息喷漆组合包", "Ash", "班加罗尔旗帜造型")),
        ("武器精通组合包", ("R-301 卡宾枪组合包", "R-301 卡賓槍組合包", "30-30", "C.A.R. SMG Pack")),
        ("传说", ("传说级 Apex 组合包", "Legendary Apex Pack")),
        (None, ("全息喷漆", "全息喷漆主题组合包系列 001", "传说级地平线皮肤组合包",
                "Legendary Horizon Skin Pack", "铁王冠", "未知活动组合包", "Unlisted Event Pack")),
    ):
        with patch.object(detector.reader, "read", side_effect=names):
            out[f"完整箱名与简称按目录核对 {group or '保留原名'}"] = (
                [detector._pack_type(button_frame, button) for _ in names] == [group or name for name in names])
    # 英文控件与复数通名必须拦截 联动标题撞上常驻简称时保留完整活动名且不计入保底
    import pack_storage

    controls = ("GET APEX PACKS", "GET APEX PACK", "APEX PACKS", "10 APEX PACKS", "CLAIM APEX PACKS", "PACKS")
    with patch.object(detector.reader, "read", side_effect=controls):
        out["英文控件与通名不误当活动箱，未收录英文活动包照常放行"] = (
            [detector._pack_type(button_frame, button) for _ in controls]
            == [Screen("chooser").pack_type] * len(controls))
    crossovers = ("Apex Legends | Alter", "《Apex 英雄》| 幻象", "《Apex Legends》| 暴走")
    with patch.object(detector.reader, "read", side_effect=crossovers):
        got_crossovers = [detector._pack_type(button_frame, button) for _ in crossovers]
    out["带活动前缀且撞常驻简称的联动箱保留原名且不计入保底"] = (
        got_crossovers == list(crossovers)
        and all(not pack_storage.is_spark_pack(item)
                and pack_storage.normalize_pack_type(item) == item for item in got_crossovers))
    with patch.object(detector.reader, "read", return_value=""):
        out["白边按钮仍在但少读一帧文字时保留选择"] = detector._chooser(button_frame, button) == Screen("chooser")
    with patch.object(detector.reader, "read", return_value="RESET"):
        out["白边按钮读到另一种操作时标记选择已变"] = detector._chooser(
            button_frame, button).selection_changed
    # 用手柄时按钮文字前面有按键图标，OCR 有时把它读成一个字符；多出两个字符、0 包照旧不认
    for label, quantity in (("开启2个", 2), ("A开启2个", 2), ("X開啟12", 12), ("AOPEN3PACKS", 3),
                            ("A开启0个", None), ("12开启3个", None)):
        texts = {"open-button": label}
        with patch.object(detector.reader, "read", side_effect=lambda name, *_a, **_kw: texts.get(name, "")):
            chosen = detector._chooser(button_frame, button)
        out[f"白边按钮读到 {label}：{'不认' if quantity is None else f'{quantity} 包'}"] = (
            chosen.quantity == quantity and chosen.selection_changed == (quantity is None))

    stacked = BLACK.copy()
    for start, y, count, color in ((1270, 1240, 9, (240, 240, 240)), (1270, 1265, 7, (40, 100, 220))):
        for x in range(start, start + count * 18, 18):
            stacked[y:y + 15, x:x + 11] = color
    for remaining, caption, expected in (
        ("刺余数", "APEX组合包", True), ("刺餘數", "APEX組合包", True), ("剩餘", "APEX組合包", True),
        ("REMAINING", "APEX PACK", True), ("剩余数", "史诗级组合包", True), ("剩余数", "传说级组合包", True),
        ("剩余数", "里程碑组合包", True), ("REMAINING", "EPIC APEX PACK", True),
        ("REMAINING", "APEX PACKS", True), ("剩余数", "G7组合包", True), ("剩余数", "R-99组合包", True),
        ("刺余数", "商店", False), ("刺余数", "组合包", False), ("刺余数", "PACKS", False),
        ("刺余数", "APEX", False), ("刺余数", "GET APEX PACKS", False), ("刺余数", "CLAIM APEX PACKS", False),
        ("剩余数", "获取APEX组合包", False), ("剩余数", "领取APEX组合包", False),
        ("剩余数", "領取APEX組合包", False), ("剩余数", "开启组合包", False),
        ("REMAINING", "BACKPACK", False), ("REMAINING", "BACKPACKS", False),
        ("REMAINING", "PACKAGE", False), ("剩余数", "1组合包", False),
        ("购买", "APEX组合包", False),
    ):
        labels = {"remaining": remaining, "apex": caption}
        with patch.object(detector.reader, "read", side_effect=lambda name, *_a, **_kw: labels[name]) as read:
            passed = detector._single(stacked) == expected
            out[f"单包库存行 {remaining}、标题 {caption}：{expected}"] = (
                passed and not detector._single(BLACK) and read.call_count == (1 if remaining == "购买" else 2))

    single = BLACK.copy()
    h, w = single.shape[:2]
    single[round(h * .53):round(h * .74), round(w * .40):round(w * .60)] = (50, 35, 185)
    for text, y in (("MYTHIC", .58), ("HEIRLOOM SHARDS", .65)):
        cv2.putText(single, text, (round(w * .41), round(h * y)), cv2.FONT_HERSHEY_SIMPLEX,
                    h / 1000, (255, 255, 255), max(1, round(h / 500)))
    engine = Mock(return_value=SimpleNamespace(txts=("HEIRLOOM", "SHARDS"), scores=(.94, .98)))
    detector = PackScreenDetector(engine)
    with patch.object(detector, "scores", return_value={"single": 1}):
        heirloom = detector.read(single)
        repeated = detector.read(single)
    out["单包神话横幅调用 Det + Rec，分框英语可合并，相同帧命中缓存"] = (
        heirloom == repeated == Screen("single", heirloom=True)
        and engine.call_count == 1 and not engine.call_args.kwargs)
    for label, score, expected in (("傳家寶碎片", .78, True), ("HEIRLOOM · SHARDS", .94, True),
                                   ("MYTHIC", .99, False), ("HEIRLOOM SHARDS", .77, False)):
        engine = Mock(return_value=SimpleNamespace(txts=(label,), scores=(score,)))
        detector = PackScreenDetector(engine)
        out[f"神话红色叠加文字核对 {label}（{score}）"] = (
            has_heirloom(single, "single", detector.reader, detector.cfg) == expected)

    batch = cv2.copyMakeBorder(BLACK, 0, 0, 440, 440, cv2.BORDER_CONSTANT)
    batch[1253:1382, 2730:3364] = (50, 35, 185)
    cv2.putText(batch, "HEIRLOOM SHARDS", (2970, 1325), cv2.FONT_HERSHEY_SIMPLEX,
                1.5, (255, 255, 255), 3)
    reader = Mock()
    reader.read.return_value = "传家宝碎片"
    cfg = load_packs_config()
    out["超宽批量奖励优先排除安全区，在右侧标题读碎片，空白跳过 OCR"] = (
        not has_heirloom(BLACK, "batch", reader, cfg)
        and has_heirloom(batch, "batch", reader, cfg)
        and reader.read.call_count == 1 and reader.read.call_args.args[0][:3] == ("heirloom", "batch", "edge"))
    reader.reset_mock()
    out["批量奖励优先核对校准框，旧框读不到时回退到右侧区域"] = (
        has_heirloom(batch, "batch", reader, cfg, roi=(2730, 1253, 634, 129))
        and reader.read.call_args.args[0][:3] == ("heirloom", "batch", "calibrated")
        and has_heirloom(batch, "batch", reader, cfg, roi=(0, 0, 200, 100))
        and reader.read.call_args.args[0][:3] == ("heirloom", "batch", "edge"))


def single_remaining_checks(out, folder):
    engine = ocr.LazyEngine(ocr.SMALL_CROP_PARAMS)
    detector = PackScreenDetector(engine)
    with patch.object(detector, "scores", return_value={"single": 1}):
        blank = BLACK.copy()
        blank[1250:1253, 1140:1220] = 255
        blank[1260:1288, 1190:1205] = 255
        out["单包底部只有线条和实心色块不启动 OCR"] = detector.read(blank) == Screen("single") and not engine.calls
        for value in (0, 1, 25):
            frame = BLACK.copy()
            color = (40, 100, 220) if value == 25 else (250, 250, 250)
            cv2.putText(frame, str(value), (1200 - 30 * len(str(value)), 1282), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)
            before = engine.calls
            result = detector.read(frame)
            out[f"模板单包实际 OCR 读取剩余 {value}，相同帧命中缓存"] = (
                result == detector.read(frame) == Screen("single", remaining=value) and engine.calls == before + 1)

    for text, confidence in (("-1", .99), ("2个", .99), ("1.5", .99), ("3", .4), ("", .99)):
        engine = Mock(return_value=SimpleNamespace(txts=(text,), scores=(confidence,)))
        detector = PackScreenDetector(engine)
        with patch.object(detector, "scores", return_value={"single": 1}):
            out[f"库存 {text!r} 置信度 {confidence} 不采纳且仍认单包"] = (
                detector.read(frame) == Screen("single") and engine.call_count == 1)
    with patch.object(detector, "scores", return_value={"batch": 1}), patch.object(detector, "_single_remaining") as read:
        out["非单包不探测底部库存"] = detector.read(frame).page == "batch" and not read.called

    shifted = BLACK.copy()
    for top, count, color in ((1240, 9, (240, 240, 240)), (1265, 7, (40, 100, 220))):
        for start in range(1380, 1380 + count * 18, 18):
            shifted[top:top + 15, start:start + 11] = color
    cv2.putText(shifted, "3", (1310, 1282), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)
    labels = {"remaining": "剩余数", "apex": "APEX组合包", "single-remaining": "3"}
    detector = PackScreenDetector()
    with patch.object(detector.reader, "read", side_effect=lambda name, *_args, **_kwargs: labels[name]):
        discovered = detector.read(shifted)
        rois = detector.last_discovered_rois.copy()
        resolver = Mock()
        resolver.resolve_pack.return_value = SimpleNamespace(field_rois=rois, pack_heirloom_rois={})
        detector.roi_resolver = resolver
        saved = detector.read(shifted)
    out["动态发现与已保存的单包锚点都向左读库存，不扩大校准框"] = (
        discovered == saved == Screen("single", remaining=3, single_label="APEX组合包")
        and detector.fast_path_hits == 1 and rois["pack_single_anchor"][0] > 1350)

    labels["apex"] = "史诗级组合包"
    labels["single-remaining"] = "1"
    with patch.object(detector.reader, "read", side_effect=lambda name, *_args, **_kwargs: labels[name]):
        epic_single = detector.read(shifted)
    out["单包奖励页底部显示史诗级组合包也能识别并透传按钮箱名"] = (
        epic_single == Screen("single", remaining=1, single_label="史诗级组合包"))

    wide_frame = BLACK.copy()
    # 模拟 Apex 宽体数字（如 1080p 下 32×31，宽高比 > 1.0）的两位剩余数 22
    wide_digit = BLACK[:31, :68].copy()
    cv2.putText(wide_digit, "22", (0, 29), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 100, 220), 3)
    wide_digit = cv2.resize(wide_digit, (96, 42), interpolation=cv2.INTER_LINEAR)
    wide_frame[1246:1288, 1110:1206] = wide_digit
    wide_detector = PackScreenDetector(ocr.LazyEngine(ocr.SMALL_CROP_PARAMS))
    with patch.object(wide_detector, "scores", return_value={"single": 1}):
        out["单包底部宽体两位数（w/h > 1.0）能完整读出 22"] = (
            wide_detector.read(wide_frame) == Screen("single", remaining=22))

    # 先用左边界 916 的窄箱名保存校准框，再复用它读取文字右移 26 px 的普通组合包。
    frame = np.zeros((1080, 1920, 3), np.uint8)
    anchor_roi = (916, 900, 220, 80)
    for y, count, color in ((904, 9, (240, 240, 240)), (930, 7, (40, 100, 220))):
        for x in range(942, 942 + count * 14, 14):
            frame[y:y + 15, x:x + 9] = color
    digits = np.zeros((31, 68, 3), np.uint8)
    cv2.putText(digits, "22", (0, 29), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 100, 220), 3)
    digits = cv2.resize(digits, (96, 42), interpolation=cv2.INTER_LINEAR)
    frame[930:972, 832:928] = digits
    field = FieldCalibration("pack_single_anchor", image_to_normalized(anchor_roi, (1920, 1080)), anchor_roi,
                             source="manual", verified=True, user_confirmed=True)
    now = "2026-12-13T12:00:00+09:00"
    profile = CalibrationProfile("old-single-anchor", (1920, 1080), (0, 0, 1920, 1080),
                                 {field.field: field}, now, now, page_type="pack",
                                 official_fingerprint=packs_rule_fingerprint(), source="manual", verified=True)
    store = ProfileStore(folder / "old-single-anchor-profile")
    store.save(profile)
    engine = ocr.LazyEngine(ocr.SMALL_CROP_PARAMS)
    detector = PackScreenDetector(engine, roi_resolver=RoiResolver(store))

    def saved_single(_frame, _roi):
        detector._last_single_label = "APEX组合包"
        return True

    with patch.object(detector, "_saved_single", side_effect=saved_single):
        result = detector.read(frame, bars=(0, 0, 0, 0))
        calls = engine.calls
        repeated = detector.read(frame, bars=(0, 0, 0, 0))
    out["复用偏左旧校准框时按当前帧文字左边界完整读取右移箱型的 22，重复帧命中缓存"] = (
        result == repeated == Screen("single", remaining=22, single_label="APEX组合包")
        and calls > 0 and engine.calls == calls and detector.fast_path_hits == 2)


def saved_title_checks(out, folder):
    class ResizeImgError(Exception):
        pass

    title = (65, 65, 500, 48)
    rois = {"pack_title": title, "pack_button": (950, 827, 360, 89),
            "pack_single_anchor": (900, 915, 140, 45)}
    resolver = Mock()
    resolver.resolve_pack.return_value = SimpleNamespace(field_rois=rois, pack_heirloom_rois={})
    engine = Mock(side_effect=ResizeImgError)
    detector = PackScreenDetector(engine, roi_resolver=resolver)
    blank = BLACK[:1080, :1920]
    now = datetime(2026, 12, 11, 12)
    with closing(storage.connect(":memory:")) as conn:
        watcher = PackWatcher(engine, conn, folder=folder, log_path=folder / "saved-title.log", roi_resolver=resolver)
        for width, height in ((215, 1), (216, 1), (441, 2), (200, 4)):
            frame = blank.copy()
            frame[80:80 + height, 75:75 + width] = 255
            watcher.update(frame, now, tick=0)
            out[f"保存的标题框误裁到 {width}×{height} 白条时，两条采集入口都跳过标题 OCR"] = (
                detector.read(frame).page == "other" and not engine.called and not watcher.counter.chooser)
            if height < 4:
                out[f"单行 OCR 在缩放前拒绝 {width}×{height} 白条"] = (
                    detector.reader._recognize("strip", frame[80:80 + height, 75:75 + width]) == [] and not engine.called)

        malformed = blank.copy()
        malformed[80:94, 75:195] = 255
        watcher.update(malformed, now, tick=0)
        out["引擎缩放异常局部降级为无读数"] = detector.read(malformed).page == "other" and engine.called

        chooser, reward = blank.copy(), blank.copy()
        chooser[827:832, 950:1310] = chooser[916:921, 970:1290] = 225
        chooser[857:877, 1030:1150] = 240
        reward[920:934, 910:1010] = 240
        reward[940:954, 910:977] = (40, 100, 220)
        results = [SimpleNamespace(txts=(text,), scores=(0.99,)) for text in ("OPEN 1 PACK", "REMAINING", "APEX PACK")]
        engine.side_effect = results
        detected = detector.read(chooser)
        out["异常帧之后直接读取仍能识别选择数量与单包奖励"] = (
            (detected.page, detected.quantity, detector.read(reward).page) == ("chooser", 1, "single"))
        engine.side_effect = results
        for i, frame in enumerate((chooser, blank, reward, reward)):
            watcher.update(frame, now + timedelta(seconds=i / 10), tick=i / 10)
        watcher.finish(now + timedelta(seconds=1))
        row = conn.execute("SELECT quantity, status, qty_shot, reward_shot FROM pack_batches").fetchone()
        out["异常帧之后仍核对出开启 1 包，选择页缺箱型时留两张凭证待核对"] = (
            row is not None and row[:2] == (1, "pending") and row["qty_shot"] != row["reward_shot"]
            and all(shot and (paths.DATA_DIR / shot).is_file() for shot in row[2:]))


def currency_checks(out):
    area = BLACK[:70, :160].copy()
    title, amount, icon = (145, 145, 145), (245, 245, 245), (240, 235, 145)

    def read(_key, image):
        if (image == title).all(axis=2).any():
            return "奖励货币"
        if (image == amount).all(axis=2).any() and not (image == icon).all(axis=2).any():
            return number
        return ""

    reader = Mock()
    reader.read.side_effect = read
    for name, title_y, amount_y, amount_x, number, expected in (
        ("暗标题、亮数字和青色图标", 8, 40, 42, "15", 15),
        ("货币为 0", 8, 40, 42, "0", 0),
        ("缺标题", None, 40, 42, "15", None),
        ("缺数字", 8, None, 42, "15", None),
        ("数字在标题上方", 40, 8, 42, "15", None),
        ("数字横向远离标题", 8, 40, 124, "15", None),
    ):
        area[:] = 0
        if title_y is not None:
            area[title_y:title_y + 12, 16:88] = title
        if amount_y is not None:
            area[amount_y:amount_y + 15, amount_x:amount_x + 20] = amount
            area[amount_y:amount_y + 12, amount_x - 20:amount_x - 5] = icon
        if expected == 15:
            out["模拟批量货币框阈值 140 只读标题、160 只读数字"] = (
                [text for text, _ in reward_lines(area, reader, "reward-currency", 140)] == ["奖励货币"]
                and [text for text, _ in reward_lines(area, reader, "reward-currency", 160)] == ["15"])
        out[f"批量货币字段回读：{name}"] = read_reward_currency(area, reader) == expected
    with patch("pack_rewards.reward_lines", return_value=[
        ("15", (40, 8, 22, 13)), ("奖励货币", (20, 40, 70, 13)),
    ]):
        out["同一阈值下数字在标题上方也不能配对"] = read_reward_currency(area, reader) is None


def reward_calibration_checks(out):
    frame = BLACK[:1080, :1920].copy()
    for y in (160, 275):
        for x in range(60, 60 + 5 * 115, 115):
            cv2.rectangle(frame, (x, y), (x + 98, y + 97), (255, 255, 255), 2)
    title = (70, 68, 340, 45)
    detector = PackScreenDetector(Mock())

    def lines(_area, _reader, key, _white):
        if key == "reward-currency":
            return [("獎勵貨幣", (25, 10, 75, 12)), ("0", (35, 29, 14, 15))]
        return [("制造金属", (20, 60, 93, 22))]

    with (patch.object(detector, "scores", return_value={"batch": 0}),
          patch.object(detector, "_title", return_value="other"),
          patch("pack_vision.reward_lines", side_effect=lines),
          patch("pack_rewards.reward_lines", side_effect=lines)):
        detected = detector.read(frame)
        out["标题遮挡时用五列奖励格及货币行识别批量奖励"] = (
            detected.page == "batch" and {"pack_reward_grid", "pack_reward_currency"} <= detector.last_discovered_rois.keys())
        detector.last_discovered_rois["pack_reward_title"] = title
        with patch.object(detector, "_read_title", return_value="batch"):
            implicit = calibrate_pack_frame(frame, detector, detected=detected)
            explicit = calibrate_pack_frame(frame, detector, detected=detected,
                                            discovered_rois={"pack_reward_title": title})
        out["只提供标题或沿用已发现区域各可核实并保存五项奖励字段"] = (
            implicit is not None and explicit is not None
            and set(implicit.fields) == set(explicit.fields) == set(PACK_REWARD_REQUIRED_FIELDS))
        if implicit:
            saved = {name: tuple(map(round, normalized_to_image(field.normalized_roi, implicit.resolution)))
                     for name, field in implicit.fields.items()}
            out["已保存路径用格子和货币识别标题遮挡的奖励页"] = detector._read_saved(frame, saved).page == "batch"
        with patch("pack_rewards.reward_lines", return_value=[]):
            out["只有奖励格时不通过奖励页回退验证"] = detector.read(frame).page == "other"


def real_sample_checks(out):
    if WISHLIST_SAMPLE.is_file():
        result = PackScreenDetector(ocr.LazyEngine(ocr.SMALL_CROP_PARAMS)).read(load(WISHLIST_SAMPLE))
        out["真实 16:9 截图：设了心愿单、按钮下面有浅色底和黄字时，读出选择页、1 包、稀有"] = (
            (result.page, result.quantity, result.pack_type) == ("chooser", 1, "稀有"))
    else:
        print(f"  ⏭ 跳过心愿单截图：找不到 {WISHLIST_SAMPLE}")
    if GAMEPAD_SAMPLE.is_file():
        result = PackScreenDetector(ocr.LazyEngine(ocr.SMALL_CROP_PARAMS)).read(load(GAMEPAD_SAMPLE))
        out["真实 16:11 手柄截图：按钮上有 Ⓐ 图标时，读出选择页、2 包、稀有"] = (
            result == Screen("chooser", 2, "稀有"))
    else:
        print(f"  ⏭ 跳过手柄截图：找不到 {GAMEPAD_SAMPLE}")
    if not SAMPLE.is_file():
        print(f"  ⏭ 跳过真实截图：找不到 {SAMPLE}（其他检查照常运行）")
        return
    engine = ocr.LazyEngine(ocr.SMALL_CROP_PARAMS)
    result = PackScreenDetector(engine).read(load(SAMPLE))
    out["真实 4:3 截图：Evo 的 Det 与 Rec 实际运行，读出选择页、26 包、稀有"] = (
        (result.page, result.quantity, result.pack_type) == ("chooser", 26, "稀有")
        and engine.calls >= 3 and engine._engine.use_det and engine._engine.text_det is not None
        and engine._engine.use_rec)


def real_reward_checks(out):
    samples = {
        "batch12_2k_reward.png": ("batch", True),
        "single_epic_reward.png": ("single", False),
        "batch5_4x3_reward.png": ("batch", False),
        "batch50_21x9_reward.png": ("batch", False),
        "godzilla_2_reward.png": ("batch", False),
    }
    for name, (page, heirloom) in samples.items():
        path = REWARD_SAMPLES / name
        if not path.is_file():
            print(f"  ⏭ 跳过真实奖励截图：找不到 {path}")
            continue
        frame = load(path)
        engine = ocr.LazyEngine(ocr.SMALL_CROP_PARAMS)
        detector = PackScreenDetector(engine)
        result = detector.read(frame)
        if heirloom:
            passed = (result == Screen(page, heirloom=True) and engine.calls > 0
                      and engine._engine.use_det and engine._engine.text_det is not None and engine._engine.use_rec)
        else:
            # 缩小的凭证可能没达到页面分类的最低尺寸，也直接检查奖励区域的颜色门槛。
            with patch.object(detector.reader, "read", side_effect=AssertionError("非传家宝调用了额外 OCR")):
                passed = not result.heirloom and not has_heirloom(frame, page, detector.reader, detector.cfg)
        out[f"真实奖励截图 {name}：传家宝标记为 {heirloom}"] = passed


def real_video_checks(out, folder):
    video = os.environ.get("EVO_PACK_REPLAY_VIDEO")
    if not video:
        print("  ⏭ 跳过真实录像：未指定 EVO_PACK_REPLAY_VIDEO")
        return
    origin = datetime(2026, 12, 3, 12)
    for name, mode in (("INTER_LINEAR", cv2.INTER_LINEAR), ("INTER_AREA", cv2.INTER_AREA)):
        cap = cv2.VideoCapture(video)
        try:
            if not cap.isOpened():
                raise ValueError(f"打不开开箱录像：{video}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            root = folder / name
            engine = ocr.LazyEngine(ocr.SMALL_CROP_PARAMS)
            logs = evo_log_list()
            with closing(storage.connect(root / "evo.db")) as conn:
                watcher = PackWatcher(engine, conn, folder=root / "receipts",
                                      log_path=root / "packs.log")
                frame_number, due = 0, 0.0
                while cap.grab():
                    at = frame_number / fps
                    frame_number += 1
                    if at + 1e-9 < due:
                        continue
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError(f"开箱录像第 {frame_number} 帧解码失败")
                    frame = cv2.resize(frame, (3142, 2160), interpolation=mode)
                    watcher.update(frame, origin + timedelta(seconds=at), tick=at)
                    due = at + watcher.wait
                watcher.finish(origin + timedelta(seconds=frame_number / fps))
                rows = [tuple(row) for row in conn.execute(
                    "SELECT quantity, pack_type, status, heirloom FROM pack_batches ORDER BY batch_id")]
            log = watcher.log_path.read_text(encoding="utf-8")
            det_rec = bool(engine.calls and engine._engine.use_det and engine._engine.text_det is not None
                           and engine._engine.use_rec)
            print(f"  {name} 3142×2160：{rows}，Det + Rec={det_rec}（{engine.calls} 次），evo.log {len(logs)} 行")
            out[f"真实 16:11 录像 {name} 写入一批 +1 稀有"] = (
                rows == [(1, "稀有", "confirmed", 0)] and log.count("已记账：+1 稀有") == 1 and det_rec and not logs)
        finally:
            cap.release()


def thin_crop_safety_checks(out, folder):
    """极扁白条（如 215×1、216×1、441×2）和 ResizeImgError 不应拖垮开箱观察器。"""
    class ResizeImgError(Exception):
        pass

    engine = ocr.LazyEngine(ocr.SMALL_CROP_PARAMS)
    reader = LineReader(engine)
    no_crash = True
    for width, height in ((215, 1), (216, 1), (441, 2)):
        strip = np.full((height, width, 3), 255, dtype=np.uint8)
        if reader.read_suffixes(f"thin-{width}x{height}", strip) != []:
            no_crash = False
    out["极扁白条（215×1、216×1、441×2）经 LineReader 不触发 ResizeImgError"] = no_crash

    failing = LineReader(Mock(side_effect=ResizeImgError("resize_w or resize_h <= 0")))
    out["OCR 内部抛出 ResizeImgError 时局部降级为空读数"] = (
        failing.read_suffixes("fallback", np.full((12, 80, 3), 255, dtype=np.uint8)) == [])

    # 模拟坏帧之后，后续正常选择页与奖励页仍能入库确认。
    now = datetime(2026, 12, 11, 18, 16)
    frame = BLACK[::4, ::4].copy()
    logs = evo_log_list()
    with closing(storage.connect(folder / "thin-safety.db")) as conn:
        watcher = PackWatcher(engine, conn, folder=folder / "thin-receipts",
                              log_path=folder / "thin-packs.log")
        watcher.detector.reader.read_suffixes("probe", np.full((1, 216, 3), 255, dtype=np.uint8))
        sequence = (
            (0.0, Screen("chooser", 1, "稀有")),
            (0.2, Screen("other")),
            (1.0, Screen("single")),
            (1.2, Screen("single")),
            (1.9, Screen("single")),
        )
        for at, screen in sequence:
            with patch.object(watcher.detector, "read", return_value=screen):
                watcher.update(frame, now + timedelta(seconds=at), tick=at)
        watcher.finish(now + timedelta(seconds=2.5))
        rows = [tuple(row) for row in conn.execute("SELECT quantity, pack_type, status FROM pack_batches")]
    out["极扁白条兜底后，后续正常开箱选择与奖励帧仍可核对记账"] = (
        rows == [(1, "稀有", "confirmed")] and not logs)


def hdr_and_six_row_checks(out):
    # 3440×1440 真实分布未映射 HDR 发灰帧 含左侧暗角 p1=1 抬升暗底 p5=52 与 85~115 中灰背景及零星 255 光标亮点
    hdr = np.full((1440, 3440, 3), 52, dtype=np.uint8)
    hdr[:1000, :100] = 1
    mid_gray = np.linspace(85, 115, 1600, dtype=np.uint8)[None, :, None]
    hdr[400:1440, 1200:2800] = mid_gray
    hdr[700:712, 1700:1712] = 255
    for x in range(90, 420, 12):
        hdr[76:124, x:x + 4] = (179, 179, 179)
    hdr[1200:1204, 1712:2180] = (62, 92, 152)
    hdr[1316:1320, 1740:2152] = (75, 80, 118)
    hdr[1242:1272, 1910:2070] = (179, 179, 179)
    hdr[1116:1132, 1870:2020] = (179, 179, 179)
    blue_hdr = (118, 90, 65)
    hdr[1078:1098, 1890:2010] = blue_hdr

    # 带中灰背景 暗角 p1=1 与零星 255 光标的 HDR 长按帧和未悬停选择帧均能命中按钮且背景不泛白
    hdr_mapped = normalize_hdr_frame(hdr)
    hdr_btn = find_button(hdr)
    unhovered = hdr.copy()
    unhovered[1200:1204, 1712:2180] = (179, 179, 179)
    unhovered[1316:1320, 1740:2152] = (179, 179, 179)
    unhovered_btn = find_button(unhovered)
    out["含暗角与中灰背景及光标亮点的未映射 HDR 帧触发归一化且不泛白并恢复橙边按钮"] = (
        hdr_mapped is not hdr
        and int(hdr_mapped[900, 2790, 0]) < load_packs_config()["button"]["white"]
        and hdr_btn is not None and hdr_btn.orange
        and abs(hdr_btn.top - 1200) <= 2 and abs(hdr_btn.bottom - 1316) <= 2
        and unhovered_btn is not None and not unhovered_btn.orange
        and abs(unhovered_btn.top - 1200) <= 2 and abs(unhovered_btn.bottom - 1316) <= 2)

    # 21:9 带鱼屏左右各 440 px 纯黑黑边（像素值 0）时，有效画面区仍触发 HDR 归一化且黑边保持为 0
    pillarboxed = hdr.copy()
    pillarboxed[:, :440] = 0
    pillarboxed[:, -440:] = 0
    pillarboxed_mapped = normalize_hdr_frame(pillarboxed)
    pillarboxed_btn = find_button(pillarboxed)
    pillarboxed_bars_btn = find_button(pillarboxed, bars=(440 / 3440, 0.0, 440 / 3440, 0.0))
    out["21:9 左右纯黑黑边的未映射 HDR 帧仍触发归一化并恢复橙边按钮"] = (
        pillarboxed_mapped is not pillarboxed
        and int(pillarboxed_mapped[1250, 1950, 0]) >= 250
        and int(pillarboxed_mapped[720, 100].max()) == 0
        and normalize_hdr_frame(pillarboxed_mapped) is pillarboxed_mapped
        and pillarboxed_btn is not None and pillarboxed_btn.orange
        and abs(pillarboxed_btn.top - 1200) <= 2 and abs(pillarboxed_btn.bottom - 1316) <= 2
        and pillarboxed_bars_btn is not None and pillarboxed_bars_btn.orange
        and abs(pillarboxed_bars_btn.top - 1200) <= 2 and abs(pillarboxed_bars_btn.bottom - 1316) <= 2)

    detector = PackScreenDetector(Mock())
    ocr_map = {
        "open-button": "",
        "hold-button": "按住打开",
        "upgrade": "升级10个",
        "type": "稀有",
    }
    with (patch.object(detector.reader, "read_suffixes", return_value=["开启组合包"]),
          patch.object(detector.reader, "read", side_effect=lambda name, *_a, **_kw: ocr_map.get(name, ""))):
        detected = detector.read(hdr)
        btn_roi = detector.last_discovered_rois.get("pack_button")
        type_roi = detector.last_discovered_rois.get("pack_type")
        cal_btn_ok = btn_roi is not None and detector.verify_calibration_roi(hdr, "pack_button", btn_roi, detected)
        cal_type_ok = type_roi is not None and detector.read_calibration_roi(hdr, "pack_type", type_roi) == "稀有"
    out["未映射 HDR 发灰帧经 PackScreenDetector.read 与自动校准验框同步恢复标题、蓝箱型、长按橙边与数量"] = (
        detected == Screen("chooser", 10, "稀有", holding=True)
        and "pack_title" in detector.last_discovered_rois
        and "pack_type" in detector.last_discovered_rois
        and cal_btn_ok and cal_type_ok)

    # 校验 HDR LUT 映射后纯白、蓝/金/红箱型颜色全部落回既有 SDR 阈值
    cfg_colors = load_packs_config()["colors"]
    gold_hdr = tuple(int(round(52 + ((c / 255.0) ** 2.2) * (179 - 52))) for c in (30, 185, 225))
    red_hdr = tuple(int(round(52 + ((c / 255.0) ** 2.2) * (179 - 52))) for c in (45, 50, 215))
    palette = np.full((600, 800, 3), 52, dtype=np.uint8)
    palette[20:120, 20:120] = (179, 179, 179)
    palette[20:120, 140:240] = blue_hdr
    palette[20:120, 260:360] = gold_hdr
    palette[20:120, 380:480] = red_hdr
    mapped_palette = normalize_hdr_frame(palette)
    hsv_palette = cv2.cvtColor(mapped_palette, cv2.COLOR_BGR2HSV)
    out["HDR 归一化后纯白恢复至 >=250 且蓝/金/红箱型全部落入既有 HSV 阈值"] = (
        hdr_mapped is not hdr
        and int(mapped_palette[50, 50, 0]) >= 250
        and cv2.inRange(hsv_palette[50:60, 170:180], tuple(cfg_colors["blue_purple"][0]),
                        tuple(cfg_colors["blue_purple"][1])).all()
        and cv2.inRange(hsv_palette[50:60, 290:300], tuple(cfg_colors["gold"][0]),
                        tuple(cfg_colors["gold"][1])).all()
        and cv2.inRange(hsv_palette[50:60, 410:420], tuple(cfg_colors["red"][0]),
                        tuple(cfg_colors["red"][1])).all())

    # 正常 SDR、极暗黑屏、高亮 SDR 与纯灰帧必须零拷贝原样透传
    sdr_normal = np.zeros((1080, 1920, 3), dtype=np.uint8)
    sdr_normal[:540, :] = 12
    sdr_normal[540:, :960] = 120
    sdr_normal[540:, 960:] = 248
    dark_cutscene = np.full((1080, 1920, 3), 12, dtype=np.uint8)
    dark_cutscene[:100, :100] = 40
    bright_sdr = np.full((1080, 1920, 3), 48, dtype=np.uint8)
    bright_sdr[:200, :] = 245
    flat_gray = np.full((1080, 1920, 3), 60, dtype=np.uint8)
    out["正常 SDR 帧、暗场黑屏帧与纯灰帧经 HDR 门控直接零拷贝原样返回"] = (
        normalize_hdr_frame(sdr_normal) is sdr_normal
        and normalize_hdr_frame(dark_cutscene) is dark_cutscene
        and normalize_hdr_frame(bright_sdr) is bright_sdr
        and normalize_hdr_frame(flat_gray) is flat_gray
        and normalize_hdr_frame(hdr_mapped) is hdr_mapped)

    # 10 连开 6 行 30 格批量奖励合成帧（1920×1080）：第 6 行底边约 y=816，货币行位于其下方 y=828~900
    six_row = BLACK[:1080, :1920].copy()
    for row_idx in range(6):
        y = 160 + row_idx * 112
        for col_idx in range(5):
            x = 60 + col_idx * 115
            cv2.rectangle(six_row, (x, y), (x + 98, y + 96), (255, 255, 255), 2)
    search_top = round(GRID_SEARCH[1] * 1080)
    search_bottom = round(GRID_SEARCH[3] * 1080)
    grid_area = six_row[search_top:search_bottom, :960]
    found_grid = reward_grid(grid_area)
    grid_bottom = search_top + found_grid[1] + found_grid[3] if found_grid is not None else 0
    out["10 连开 6 行 30 格奖励图由 reward_grid 完整框出全部 6 行"] = (
        found_grid is not None and grid_bottom >= 810 and found_grid[3] >= 640)

    batch_detector = PackScreenDetector(Mock())
    currency_called_y = []

    def fake_currency(area, _reader, *_a, **_kw):
        return 15 if area.size else None

    with (patch.object(batch_detector, "scores", return_value={"batch": 0}),
          patch.object(batch_detector, "_title", return_value="other"),
          patch("pack_vision.read_reward_currency", side_effect=fake_currency)):
        rois = batch_detector._batch_layout(six_row, (0, 0, 1920, 1080))
        if "pack_reward_currency" in rois:
            currency_called_y.append(rois["pack_reward_currency"][1])
    out["6 行批量奖励经 _batch_layout 将货币框落在第 6 行下方货币区"] = (
        "pack_reward_grid" in rois and "pack_reward_currency" in rois
        and rois["pack_reward_grid"][1] + rois["pack_reward_grid"][3] >= 812
        and bool(currency_called_y) and 812 <= currency_called_y[0] <= 845)


def line_reader_cache_checks(out):
    def render_line(text, width=260, height=38, color=(235, 235, 235)):
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.putText(canvas, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
        return canvas

    rem_19 = render_line("19 REMAINING", color=(40, 100, 220))
    rem_18 = render_line("18 REMAINING", color=(40, 100, 220))
    engine = Mock(side_effect=[
        SimpleNamespace(txts=("19 REMAINING",), scores=(0.99,)),
        SimpleNamespace(txts=("18 REMAINING",), scores=(0.99,)),
    ])
    reader = LineReader(engine)
    first = reader.read("remaining", rem_19, keep_spaces=True)
    second = reader.read("remaining", rem_18, keep_spaces=True)
    out["单数字变化 19 REMAINING -> 18 REMAINING 打破缓存并重新调用 OCR"] = (
        (first, second) == ("19 REMAINING", "18 REMAINING") and engine.call_count == 2)

    open_18 = render_line("OPEN 18 PACKS")
    open_19 = render_line("OPEN 19 PACKS")
    engine = Mock(side_effect=[
        SimpleNamespace(txts=("OPEN 18 PACKS",), scores=(0.99,)),
        SimpleNamespace(txts=("OPEN 19 PACKS",), scores=(0.99,)),
    ])
    reader = LineReader(engine)
    first = reader.read("open-button", open_18, keep_spaces=True)
    second = reader.read("open-button", open_19, keep_spaces=True)
    out["单数字变化 OPEN 18 PACKS -> OPEN 19 PACKS 打破缓存并重新调用 OCR"] = (
        (first, second) == ("OPEN 18 PACKS", "OPEN 19 PACKS") and engine.call_count == 2)

    # 静止帧与低幅噪点帧仍命中缓存 宽度变化时重跑 OCR
    noisy = np.clip(open_19.astype(np.int16) + 12, 0, 255).astype(np.uint8)
    wider = render_line("OPEN 19 PACKS", width=300)
    engine = Mock(return_value=SimpleNamespace(txts=("OPEN 19 PACKS",), scores=(0.99,)))
    reader = LineReader(engine)
    initial = reader.read("open-button", open_19, keep_spaces=True)
    same = reader.read("open-button", open_19.copy(), keep_spaces=True)
    jitter = reader.read("open-button", noisy, keep_spaces=True)
    hits_before_resize = engine.call_count
    resized = reader.read("open-button", wider, keep_spaces=True)
    out["完全静止帧与低幅噪点帧命中缓存不重复调用 OCR，宽度变化时失效缓存"] = (
        initial == same == jitter == resized == "OPEN 19 PACKS"
        and hits_before_resize == 1 and engine.call_count == 2)


def ultrawide_layout_mapping_checks(out):
    """验证带鱼屏（拉伸、左右黑边、原生 32:9）经 layout.Mapping 后的开箱识别与坐标回映。"""
    # 1. 16:9 全屏拉伸至 32:9（5120×1440，2.0× 横向拉伸）与 21:9（3440×1440）
    base_16x9 = BLACK.copy()
    base_16x9[1200:1204, 1272:1740] = (225, 225, 225)
    base_16x9[1316:1320, 1300:1712] = (138, 136, 152)
    base_16x9[1090:1110, 1420:1540] = (200, 80, 70)
    stretched_32x9 = cv2.resize(base_16x9, (5120, 1440), interpolation=cv2.INTER_LINEAR)
    raw_btn = find_button(stretched_32x9)
    mapped_btn = find_button(stretched_32x9, aspect=16 / 9)
    detector = PackScreenDetector(Mock())
    texts = {"open-button": "开启2个", "type": "稀有"}
    with patch.object(detector.reader, "read", side_effect=lambda name, *_a, **_kw: texts.get(name, "")):
        chosen = detector.read(stretched_32x9, aspect=16 / 9)
        btn_roi = detector.last_discovered_rois.get("pack_button")
    out["16:9 拉伸至 32:9（2.0×）按 layout.Mapping 找回开启按钮并映射回原图坐标"] = (
        (raw_btn is None or raw_btn.right < 3200) and mapped_btn is not None
        and abs(mapped_btn.left - 2544) <= 6 and abs(mapped_btn.right - 3480) <= 6
        and abs(mapped_btn.top - 1200) <= 2 and abs(mapped_btn.bottom - 1316) <= 2
        and chosen == Screen("chooser", 2, "稀有")
        and btn_roi is not None and abs(btn_roi[0] - 2544) <= 6 and abs(btn_roi[2] - 936) <= 12)

    # 2. 4:3 全屏拉伸至 21:9（3440×1440，1.79× 横向拉伸，超出旧搜索区右界）
    base_4x3 = np.zeros((1440, 1920, 3), dtype=np.uint8)
    base_4x3[1200:1204, 952:1360] = (225, 225, 225)
    base_4x3[1316:1320, 976:1336] = (138, 136, 152)
    stretched_4x3 = cv2.resize(base_4x3, (3440, 1440), interpolation=cv2.INTER_LINEAR)
    raw_4x3 = find_button(stretched_4x3)
    btn_4x3 = find_button(stretched_4x3, aspect=4 / 3)
    out["4:3 拉伸至 21:9（1.79×）按 game_aspect 还原后正常定位开启按钮"] = (
        (raw_4x3 is None or raw_4x3.right < 2300) and btn_4x3 is not None
        and abs(btn_4x3.left - round(952 * 3440 / 1920)) <= 6
        and abs(btn_4x3.right - round(1360 * 3440 / 1920)) <= 6)

    # 3. 21:9 显示器左右黑边（3440×1440 中间 2560×1440 16:9）+ 全局 layout 透传 + 几何变化失效缓存
    single_16x9 = BLACK.copy()
    for top, count, color in ((1240, 9, (240, 240, 240)), (1265, 7, (40, 100, 220))):
        for start in range(1270, 1270 + count * 18, 18):
            single_16x9[top:top + 15, start:start + 11] = color
    cv2.putText(single_16x9, "5", (1195, 1282), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)
    pillarboxed = cv2.copyMakeBorder(single_16x9, 0, 0, 440, 440, cv2.BORDER_CONSTANT)
    bars_21x9 = (440 / 3440, 0.0, 440 / 3440, 0.0)
    detector = PackScreenDetector(Mock())
    single_texts = {"remaining": "剩余数", "apex": "APEX组合包", "single-remaining": "5"}
    old_bars, old_aspect = layout.bars(), layout.game_aspect()
    try:
        layout.set_bars(bars_21x9)
        layout.set_game_aspect(None)
        with patch.object(detector.reader, "read", side_effect=lambda name, *_a, **_kw: single_texts.get(name, "")):
            found_single = detector.read(pillarboxed)
            anchor_roi = detector.last_discovered_rois.get("pack_single_anchor")
            cached_anchor = detector._last_single_anchor
        # 切换黑边几何后必须清空旧单包锚点缓存
        layout.set_bars(None)
        detector.read(np.zeros_like(pillarboxed))
        cleared_after_bars_change = detector._last_single_anchor is None
    finally:
        layout.set_bars(old_bars)
        layout.set_game_aspect(old_aspect)
    out["21:9 左右黑边在无校准器时仍吃全局 layout.bars，单包识别与原图坐标回映及缓存失效正常"] = (
        found_single == Screen("single", remaining=5, single_label="APEX组合包")
        and anchor_roi is not None and anchor_roi[0] >= 440 + 1260
        and cached_anchor == anchor_roi and cleared_after_bars_change)

    # 4. 原生 32:9（5120×1440）：单包默认锚点居中、批量 5 列格子不被 32:9 稀释、右侧传家宝横幅可识别
    frame_32x9 = np.zeros((1440, 5120, 3), dtype=np.uint8)
    detector = PackScreenDetector(Mock())
    anchor_32 = detector._single_anchor(frame_32x9, None)
    # 在居中 16:9 安全区（x0=1280, w=2560）左侧摆出 5 列等距奖励格与底部货币行
    grid_32x9 = frame_32x9.copy()
    for row in range(2):
        for col in range(5):
            x = 1280 + 110 + col * 190
            y = 260 + row * 190
            cv2.rectangle(grid_32x9, (x, y), (x + 150, y + 150), (220, 220, 220), 2)
    with patch.object(detector, "_read_calibration_roi_in_view",
                      side_effect=lambda _f, name, _r: "100" if name == "pack_reward_currency" else None):
        layout_32 = detector._batch_layout(grid_32x9, (0, 0, 5120, 1440))
    heirloom_32x9 = frame_32x9.copy()
    heirloom_32x9[1253:1382, 4460:5060] = (50, 35, 185)
    cv2.putText(heirloom_32x9, "HEIRLOOM SHARDS", (4540, 1325), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    reader = Mock()
    reader.read.return_value = "传家宝碎片"
    out["原生 32:9 单包锚点居中安全区，批量五列格子与右侧神话横幅不被整屏宽度稀释"] = (
        anchor_32 == (2506, 1234, 179, 61)
        and "pack_reward_grid" in layout_32 and "pack_reward_currency" in layout_32
        and 1280 <= layout_32["pack_reward_grid"][0] <= 1450
        and has_heirloom(heirloom_32x9, "batch", reader, load_packs_config())
        and reader.read.call_args.args[0][:3] == ("heirloom", "batch", "edge"))


def main():
    print("开箱视觉、单行 OCR 和传家宝识别")
    out = {}
    folder = paths.DATA_DIR / "pack-vision-tests"
    folder.mkdir()
    vision_checks(out)
    single_remaining_checks(out, folder)
    saved_title_checks(out, folder)
    currency_checks(out)
    reward_calibration_checks(out)
    thin_crop_safety_checks(out, folder)
    hdr_and_six_row_checks(out)
    line_reader_cache_checks(out)
    ultrawide_layout_mapping_checks(out)
    real_sample_checks(out)
    real_reward_checks(out)
    real_video_checks(out, folder)
    return report(out)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
