"""Dark-field phase-partition certificate for the two-phase teaching work order.

The certificate is built only from original detector frames already imported into a
RingBench project.  Every certified observation keeps its raw counts and the exact
original-pixel range used.  A coarse (binned-filter) spot is the unit-cell average
response of its whole footprint and can never be split into per-cell fractions; a
missing fine read stays missing and is never replaced by a coarse average or a
neighbouring cell.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import math

import numpy as np

from .errors import WorkbenchError
from .values import items, label, mapping, number, token

RESPONSE_A = 0.21
RESPONSE_B = 0.91
HALF = 5
BAND = 2
SIGMA_MAX = 0.040
CELL_PITCH = 8
MIN_SUPPORT = 0.80
PHASE_B_MINIMUM = 0.50
SITE_ORDER = (
    "west", "left-border", "left-center", "right-center", "right-border", "east",
)
# Receipt region code -> (member sites, evidence channel on the original frames).
REGION_CODES = {
    "W14": (("west",), "west"),
    "R12": (("east",), "east"),
    "M23": (("left-center", "right-center"), "joint"),
    "B33": (("west", "left-border", "left-center"), "west-joined"),
    "F32": (("right-center", "right-border", "east"), "east-joined"),
    "L22": (("left-border", "left-center"), "derived-l22"),
}
FRAME_ROLES = ("open", "fine", "coarse", "additional-west")
DERIVED_WEIGHTS = {"west-joined": 3.0 / 5.0, "joint": 2.0 / 5.0}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _finite(value, field):
    v = number(value, field, -10 ** 9, 10 ** 9)
    return v


def _point(value, field):
    pair = items(value, field, minimum=2, maximum=2)
    return [_finite(pair[0], f"{field} X"), _finite(pair[1], f"{field} Y")]


def read_build_spec(body):
    """Validate the certificate build request (frame roles + acquisition metadata)."""
    v = mapping(body, "暗场证书请求")
    roles = mapping(v.get("frame_roles"), "帧职责")
    frame_roles = {}
    for role in FRAME_ROLES:
        fid = roles.get(role)
        if role == "additional-west":
            if fid is not None:
                frame_roles[role] = token(fid, f"{role} 帧编号")
            continue
        frame_roles[role] = token(fid, f"{role} 帧编号")
    sigmas = mapping(v.get("channel_sigma"), "通道份额标准差")
    channel_sigma = {
        key: number(sigmas.get(key), f"通道 {key} 标准差", 0.0, SIGMA_MAX)
        for key in ("west-joined", "joint", "east-joined", "west", "east")
    }
    acquisition = mapping(v.get("acquisition"), "采集工卡")
    sites_raw = mapping(acquisition.get("native_sites"), "原格坐标")
    native_sites = {}
    for site in SITE_ORDER:
        if site not in sites_raw:
            raise WorkbenchError(f"采集工卡缺少原格 {site}。")
        native_sites[site] = _point(sites_raw[site], f"原格 {site} 中心")
    footprints = []
    for entry in items(acquisition.get("coarse_footprints"), "粗滤足迹", minimum=1, maximum=16):
        row = mapping(entry, "粗滤足迹")
        members = items(row.get("members"), "粗滤足迹成员", minimum=1, maximum=len(SITE_ORDER))
        unknown = [m for m in members if m not in native_sites]
        if unknown:
            raise WorkbenchError(f"粗滤足迹包含未知原格 {unknown}。")
        footprints.append({
            "id": label(row.get("id"), "粗滤足迹编号", 48),
            "members": list(members),
            "detector_xy": _point(row.get("detector_xy"), "粗滤探测斑中心"),
        })
    extra = mapping(acquisition.get("additional_independent_exposure"), "西三格另次曝光")
    additional = {
        "frame": label(extra.get("frame"), "另次西曝光文件名", 140),
        "aperture_xy": _point(extra.get("aperture_xy"), "另次西曝光斑心"),
        "same_footprint": label(extra.get("same_footprint"), "另次西曝光足迹", 48),
    }
    responses = items(acquisition.get("phase_response"), "相响应", minimum=2, maximum=2)
    if len(responses[0]) != 2 or len(responses[1]) != 2:
        raise WorkbenchError("相响应必须为两行两列。")
    response_a = number(responses[1][0], "A 相响应")
    response_b = number(responses[1][1], "B 相响应")
    if not (math.isclose(response_a, RESPONSE_A, abs_tol=1e-9)
            and math.isclose(response_b, RESPONSE_B, abs_tol=1e-9)):
        raise WorkbenchError("本批证书只接受独立实标 A=.21、B=.91 的线性相响应。")
    return {
        "specimen": label(v.get("specimen") or acquisition.get("workpiece") or "specimen",
                          "试片编号", 80),
        "frame_roles": frame_roles,
        "channel_sigma": channel_sigma,
        "native_sites": native_sites,
        "footprints": footprints,
        "additional": additional,
    }


def square_window(cx, cy):
    """Inclusive 11x11 original-pixel square around an integer spot centre."""
    x, y = int(round(cx)), int(round(cy))
    return {
        "center_xy": [x, y],
        "inner_xyxy": [x - HALF, y - HALF, x + HALF + 1, y + HALF + 1],
        "background_xyxy": [x - HALF - BAND, y - HALF - BAND,
                            x + HALF + BAND + 1, y + HALF + BAND + 1],
        "half": HALF,
        "background_band": BAND,
    }


def square_net(frame, cx, cy):
    """Net counts in the +/-5 px square; background from the adjacent outer band.

    Missing inner pixels keep the read missing: no padding, no neighbour fill.
    """
    h, w = frame.shape
    x, y = int(round(cx)), int(round(cy))
    x0, x1 = x - HALF, x + HALF + 1
    y0, y1 = y - HALF, y + HALF + 1
    inner = frame[y0:y1, x0:x1]
    expected = (2 * HALF + 1) ** 2
    if inner.shape != (2 * HALF + 1, 2 * HALF + 1):
        raise WorkbenchError("计数斑完整窗超出探测器边界，无法按工卡原窗核读。")
    valid = int(np.isfinite(inner).sum())
    if valid != expected:
        return {
            "status": "missing", "gross": None, "background": None, "net": None,
            "valid_pixels": valid, "full_pixels": expected, "window": square_window(x, y),
        }
    bx0, bx1 = max(0, x - HALF - BAND), min(w, x + HALF + BAND + 1)
    by0, by1 = max(0, y - HALF - BAND), min(h, y + HALF + BAND + 1)
    region = frame[by0:by1, bx0:bx1].astype(np.float64)
    yy, xx = np.mgrid[by0:by1, bx0:bx1]
    cheb = np.maximum(np.abs(xx - x), np.abs(yy - y))
    band = region[(cheb > HALF) & (cheb <= HALF + BAND) & np.isfinite(region)]
    if band.size < 8:
        raise WorkbenchError("有证背景像素不足，无法计算真实净计数。")
    background = float(band.mean())
    gross = float(inner.astype(np.float64).sum())
    return {
        "status": "measured", "gross": gross, "background": background,
        "net": gross - background * expected, "valid_pixels": valid,
        "full_pixels": expected, "window": square_window(x, y),
    }


def to_fraction(ratio):
    if ratio is None or not math.isfinite(ratio):
        return None
    return (ratio - RESPONSE_A) / (RESPONSE_B - RESPONSE_A)


@dataclass(frozen=True)
class FrameBundle:
    frames: dict
    arrays: dict
    digests: dict


def build_certificate(spec, bundle):
    """Compute every original observation, region certificate and the adopted partition."""
    roles = spec["frame_roles"]
    unknown = set(roles) - set(FRAME_ROLES)
    if unknown:
        raise WorkbenchError(f"未知帧职责 {sorted(unknown)}。")
    for role in ("open", "fine", "coarse"):
        if role not in roles:
            raise WorkbenchError(f"缺少 {role} 原帧。")
    open_f = bundle.arrays[roles["open"]]
    fine_f = bundle.arrays[roles["fine"]]
    coarse_f = bundle.arrays[roles["coarse"]]
    extra_f = (
        bundle.arrays[roles["additional-west"]]
        if "additional-west" in roles else None
    )
    shape = open_f.shape
    for role, arr in bundle.arrays.items():
        if arr.shape != shape:
            raise WorkbenchError("证书使用的原帧必须同尺寸、同探测器坐标。")

    sites = spec["native_sites"]
    observations = []
    open_net, fine_net, fine_status = {}, {}, {}
    for site in SITE_ORDER:
        cx, cy = sites[site]
        open_read = square_net(open_f, cx, cy)
        observations.append({
            "id": f"open:{site}", "kind": "open", "site": site,
            "frame_id": roles["open"], "frame_digest": bundle.digests[roles["open"]],
            **open_read,
        })
        open_net[site] = open_read["net"]
        fine_read = square_net(fine_f, cx, cy)
        observations.append({
            "id": f"fine:{site}", "kind": "fine", "site": site,
            "frame_id": roles["fine"], "frame_digest": bundle.digests[roles["fine"]],
            **fine_read,
        })
        fine_net[site] = fine_read["net"]
        fine_status[site] = fine_read["status"]

    coarse_ratio, coarse_fraction = {}, {}
    footprint_by_id = {}
    for fp in spec["footprints"]:
        cx, cy = fp["detector_xy"]
        read = square_net(coarse_f, cx, cy)
        if read["status"] != "measured":
            raise WorkbenchError(f"粗滤足迹 {fp['id']} 缺读，不能据此签发。")
        members = fp["members"]
        open_mean = float(np.mean([open_net[m] for m in members]))
        ratio = read["net"] / open_mean
        coarse_ratio[fp["id"]] = ratio
        coarse_fraction[fp["id"]] = to_fraction(ratio)
        footprint_by_id[fp["id"]] = fp
        observations.append({
            "id": f"coarse:{fp['id']}", "kind": "coarse", "footprint": fp["id"],
            "sites": members, "frame_id": roles["coarse"],
            "frame_digest": bundle.digests[roles["coarse"]],
            "open_mean_net": open_mean, "open_sites": list(members),
            "ratio": ratio, "fraction_b": to_fraction(ratio), **read,
        })

    extra_info = spec["additional"]
    west_id = extra_info["same_footprint"]
    west_ratio = coarse_ratio.get(west_id)
    extra_observation = None
    if extra_f is not None and west_ratio is not None:
        cx, cy = extra_info["aperture_xy"]
        read = square_net(extra_f, cx, cy)
        if read["status"] == "measured":
            members = footprint_by_id[west_id]["members"]
            open_mean = float(np.mean([open_net[m] for m in members]))
            ratio = read["net"] / open_mean
            extra_observation = {
                "id": "additional:west-joined", "kind": "additional-west",
                "footprint": west_id, "sites": members,
                "frame_id": roles["additional-west"],
                "frame_digest": bundle.digests[roles["additional-west"]],
                "open_mean_net": open_mean, "ratio": ratio,
                "fraction_b": to_fraction(ratio), **read,
            }
            observations.append(extra_observation)
            west_ratio = 0.5 * (west_ratio + ratio)

    fine_fraction = {
        site: (to_fraction(fine_net[site] / open_net[site])
               if fine_status[site] == "measured" else None)
        for site in SITE_ORDER
    }
    sigmas = spec["channel_sigma"]
    region_values = {
        "west": (fine_fraction["west"], sigmas["west"], "fine", ["fine:west"]),
        "east": (fine_fraction["east"], sigmas["east"], "fine", ["fine:east"]),
        "joint": (coarse_fraction.get("joint"), sigmas["joint"], "coarse",
                  ["coarse:joint"] if "joint" in coarse_fraction else []),
        "west-joined": (to_fraction(west_ratio), sigmas["west-joined"],
                        "coarse-averaged" if extra_observation else "coarse",
                        [f"coarse:{west_id}"] + (
                            ["additional:west-joined"] if extra_observation else [])),
        "east-joined": (coarse_fraction.get("east-joined"), sigmas["east-joined"], "coarse",
                        ["coarse:east-joined"] if "east-joined" in coarse_fraction else []),
    }
    if "joint" in coarse_ratio and west_id in coarse_ratio:
        derived_ratio = (
            DERIVED_WEIGHTS["west-joined"] * west_ratio
            + DERIVED_WEIGHTS["joint"] * coarse_ratio["joint"]
        )
        derived_sigma = math.sqrt(
            (DERIVED_WEIGHTS["west-joined"] * sigmas["west-joined"]) ** 2
            + (DERIVED_WEIGHTS["joint"] * sigmas["joint"]) ** 2
        )
        region_values["derived-l22"] = (
            to_fraction(derived_ratio), derived_sigma, "derived",
            [f"coarse:{west_id}"]
            + (["additional:west-joined"] if extra_observation else [])
            + ["coarse:joint"],
        )

    regions = []
    for code, (members, channel) in REGION_CODES.items():
        fraction_b, sigma_b, evidence, supports = region_values.get(
            channel, (None, None, "unavailable", []))
        eligible = (
            fraction_b is not None and sigma_b is not None and sigma_b <= SIGMA_MAX
            and math.isfinite(fraction_b) and 0.0 <= fraction_b <= 1.0
        )
        regions.append({
            "code": code,
            "sites": list(members),
            "evidence": evidence,
            "support_observations": supports,
            "fraction_b": fraction_b,
            "sigma_b": sigma_b,
            "sigma_limit": SIGMA_MAX,
            "eligible": bool(eligible),
            "ineligible_reason": None if eligible else "份额无法证明或不确定度超限",
            "stop_fit": None,
        })

    proposed = select_partition([r for r in regions if r["eligible"]])
    # A cell still needs a supplementary fine read whenever it has no measured fine
    # spot of its own: coarse-block membership is a region certificate, not a per-cell
    # fraction, and must never be copied down into the missing fine cells.
    missing_cells = [s for s in SITE_ORDER if fine_status[s] != "measured"]
    frame_docs = [
        {"role": role, "frame_id": fid, "frame_digest": bundle.digests[fid],
         "title": bundle.frames[fid].title}
        for role, fid in roles.items()
    ]
    return {
        "version": 1,
        "specimen": spec["specimen"],
        "created_at": _now(),
        "constants": {
            "response_a": RESPONSE_A, "response_b": RESPONSE_B,
            "square_half_px": HALF, "background_band_px": BAND,
            "sigma_max": SIGMA_MAX, "cell_pitch_px": CELL_PITCH,
            "minimum_support_fraction": MIN_SUPPORT, "phase_b_minimum": PHASE_B_MINIMUM,
        },
        "frames": frame_docs,
        "native_sites": sites,
        "observations": observations,
        "fine_missing_sites": [s for s in SITE_ORDER if fine_status[s] != "measured"],
        "regions": regions,
        "proposed_partition": proposed,
        "adopted_partition": [],
        "supplement_sites": missing_cells,
        "stop": None,
        "receipts": [],
        "valid": True,
    }


def select_partition(eligible_regions):
    """Largest non-overlapping certified coverage; keep fine evidence on ties.

    Enumeration is exhaustive over the fixed region catalogue; coverage (number of
    distinct native cells) dominates, then the number of fine/derived sub-blocks that
    split a coarse block, then lexicographic order for a deterministic result.
    """
    catalogue = [(r["code"], tuple(r["sites"])) for r in eligible_regions]
    best = None
    for mask in range(1 << len(catalogue)):
        chosen = [catalogue[i] for i in range(len(catalogue)) if mask & (1 << i)]
        covered = [site for _, sites in chosen for site in sites]
        if len(covered) != len(set(covered)):
            continue
        score = (len(set(covered)), len(chosen), tuple(sorted(code for code, _ in chosen)))
        if best is None or score > best[0]:
            best = (score, tuple(code for code, _ in chosen))
    return list(best[1]) if best is not None else []


def verify_stop(certificate, first, second, digests):
    """Confirm the single-shot head opening on two independent original codes."""
    h, w = first.shape
    if second.shape != (h, w):
        raise WorkbenchError("两张接件头开口原码尺寸不一致。")

    def lit_rect(frame):
        values = frame.astype(np.float64)
        finite = np.isfinite(values)
        if not finite.all():
            raise WorkbenchError("开口原码存在缺读像素，无法确认完整开口。")
        threshold = (float(values.min()) + float(values.max())) / 2.0
        lit = values > threshold
        ys, xs = np.where(lit)
        if xs.size == 0:
            raise WorkbenchError("开口原码没有照亮区。")
        return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

    rect_first = lit_rect(first)
    rect_second = lit_rect(second)
    overlap = [
        max(rect_first[0], rect_second[0]), max(rect_first[1], rect_second[1]),
        min(rect_first[2], rect_second[2]), min(rect_first[3], rect_second[3]),
    ]
    if overlap[2] <= overlap[0] or overlap[3] <= overlap[1]:
        raise WorkbenchError("两次独立原码确认的开口没有共同区域。")
    opening_w = overlap[2] - overlap[0]
    opening_h = overlap[3] - overlap[1]
    pitch = CELL_PITCH
    for region in certificate["regions"]:
        width_cells = len(region["sites"])
        fits = width_cells * pitch <= opening_w and pitch <= opening_h
        region["stop_fit"] = bool(fits)
    # Re-optimize within the head-verifiable regions so a constrained opening never
    # silently drops adoptable coverage; the non-overlap and fine/derived tie-breaks
    # are identical to the original partition selection.
    fitting = [r for r in certificate["regions"] if r["eligible"] and r["stop_fit"]]
    certificate["stop"] = {
        "frame_digests": digests,
        "shape": [w, h],
        "lit_rect_first_xyxy": rect_first,
        "lit_rect_second_xyxy": rect_second,
        "common_opening_xyxy": overlap,
        "opening_width_px": opening_w,
        "opening_height_px": opening_h,
        "cell_pitch_px": pitch,
        "single_shot": True,
    }
    certificate["adopted_partition"] = select_partition(fitting)
    return certificate


def evaluate_receipt(certificate, *, workpiece, receipt, sites, setup_xyxy, offset_xy,
                     darkfield, dark, flat, digests):
    """Evaluate one independent receiver return against an adopted certificate region."""
    if not certificate.get("adopted_partition"):
        raise WorkbenchError("证书尚未通过接件头开口复验，不能组织接件。")
    if workpiece != certificate["specimen"]:
        raise WorkbenchError("回件试片标识与证书试片不一致，拒绝混用工单。")
    adopted = {
        region["code"]: region for region in certificate["regions"]
        if region["code"] in certificate["adopted_partition"]
    }
    match = [code for code, region in adopted.items() if tuple(region["sites"]) == tuple(sites)]
    if not match:
        raise WorkbenchError("回件足迹不属于本张证书已采用的互不重叠分区。")
    region = adopted[match[0]]
    x0, y0, x1, y1 = (int(round(v)) for v in setup_xyxy)
    ox, oy = (int(round(v)) for v in offset_xy)
    ax0, ay0, ax1, ay1 = x0 + ox, y0 + oy, x1 + ox, y1 + oy
    h, w = darkfield.shape
    base = {
        "receipt": receipt, "region_code": region["code"], "sites": list(sites),
        "workpiece": workpiece, "frame_digests": digests,
        "setup_xyxy": list(setup_xyxy), "stage_offset_xy": list(offset_xy),
        "actual_xyxy": [ax0, ay0, ax1, ay1],
        "first_checkout_fraction_b": region["fraction_b"],
    }
    if dark.shape != darkfield.shape or flat.shape != darkfield.shape:
        return _pending(certificate, base, "暗场、暗照、平场尺寸不一致，缺必要同坐标材料。")
    if not (0 <= ax0 < ax1 <= w and 0 <= ay0 < ay1 <= h):
        return _pending(certificate, base, "沿实测偏移后的实际读取窗落在回件帧之外。")
    sig = darkfield[ay0:ay1, ax0:ax1].astype(np.float64)
    dk = dark[ay0:ay1, ax0:ax1].astype(np.float64)
    fl = flat[ay0:ay1, ax0:ax1].astype(np.float64)
    flat_net = fl - dk
    usable = np.isfinite(sig) & np.isfinite(dk) & np.isfinite(fl) & (flat_net > 0)
    pixels = int(sig.size)
    support = float(usable.sum()) / pixels
    base["support_fraction"] = support
    base["usable_pixels"] = int(usable.sum())
    base["candidate_pixels"] = pixels
    if support < MIN_SUPPORT:
        return _pending(certificate, base,
                        f"足迹有效比例 {support:.3f} 低于 {MIN_SUPPORT:.2f}。")
    corrected = (sig[usable] - dk[usable]) / flat_net[usable]
    mean_corrected = float(corrected.mean())
    fraction_b = (mean_corrected - RESPONSE_A) / (RESPONSE_B - RESPONSE_A)
    base["corrected_mean"] = mean_corrected
    base["fraction_b"] = fraction_b
    if fraction_b < PHASE_B_MINIMUM:
        base["verdict"] = "returned"
        base["reason"] = (
            f"本次实读 B 份额 {fraction_b:.4f} 低于签收下限 {PHASE_B_MINIMUM:.2f}，退件。"
        )
    else:
        base["verdict"] = "accepted"
        base["reason"] = (
            f"本次实读 B 份额 {fraction_b:.4f} 达到签收下限 {PHASE_B_MINIMUM:.2f}，可签。"
        )
    certificate["receipts"] = [
        item for item in certificate["receipts"] if item["receipt"] != receipt
    ] + [base]
    return certificate


def _pending(certificate, base, reason):
    base["verdict"] = "pending"
    base["reason"] = reason + " 待补，不得按零或无证处理。"
    certificate["receipts"] = [
        item for item in certificate["receipts"] if item["receipt"] != base["receipt"]
    ] + [base]
    return certificate


def read_certificate(value, frame_ids):
    """Validate a certificate restored from persisted project state."""
    if value is None:
        return None
    v = mapping(value, "暗场分区证书")
    if not isinstance(v.get("observations"), list) or not isinstance(v.get("regions"), list):
        raise WorkbenchError("暗场分区证书结构不完整。")
    known = set(frame_ids)
    for frame in items(v.get("frames"), "证书帧引用", minimum=1, maximum=8):
        row = mapping(frame, "证书帧引用")
        token(row.get("frame_id"), "证书帧编号")
        if row["frame_id"] not in known:
            raise WorkbenchError("证书引用的原帧已不在工程中。")
    for region in v["regions"]:
        if region.get("code") not in REGION_CODES:
            raise WorkbenchError("证书包含未知接件区域。")
    adopted = v.get("adopted_partition", [])
    if not isinstance(adopted, list) or any(not isinstance(c, str) for c in adopted):
        raise WorkbenchError("证书采用分区格式无效。")
    return v


def digest_array(data):
    return sha256(np.asarray(data, dtype="<f4").tobytes()).hexdigest()
