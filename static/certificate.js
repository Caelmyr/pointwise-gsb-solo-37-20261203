import {el, escape, fmt, on, stats, table} from "./dom.js";

const ROLES = [
  ["open", "开放原帧 open.npy"],
  ["fine", "细滤原帧 fine-filter.npy"],
  ["coarse", "粗滤原帧 binned-filter.npy"],
  ["additional-west", "西三格另次 additional-west.npy（可空）"],
];
const SIGMAS = [
  ["west-joined", "西三格（两读平均）", 0.0233345],
  ["joint", "内侧两格", 0.031],
  ["east-joined", "东三格", 0.033],
  ["west", "西端单格", 0.03],
  ["east", "东端单格", 0.03],
];
const ACQ_SAMPLE = {
  native_sites: {
    west: [16, 51], "left-border": [38, 51], "left-center": [60, 51],
    "right-center": [82, 51], "right-border": [104, 51], east: [128, 51],
  },
  phase_response: [[1.0, 1.0], [0.21, 0.91]],
  coarse_footprints: [
    {id: "west-joined", members: ["west", "left-border", "left-center"], detector_xy: [27, 51]},
    {id: "joint", members: ["left-center", "right-center"], detector_xy: [56, 51]},
    {id: "east-joined", members: ["right-center", "right-border", "east"], detector_xy: [80, 51]},
  ],
  additional_independent_exposure: {
    frame: "additional-west.npy", aperture_xy: [27, 51], same_footprint: "west-joined",
  },
  workpiece: "specimen-A",
};

function frameOptions(ctx, selected) {
  return ctx.current.frames.map((f) =>
    `<option value="${escape(f.id)}" ${f.id === selected ? "selected" : ""}>${escape(f.title)}</option>`
  ).join("");
}

function regionRows(cert) {
  return table(
    ["接件区", "原格", "证据", "B 份额", "σ(B)", "开口适配", "资格"],
    cert.regions.map((r) => [
      r.code, r.sites.join("、"), r.evidence,
      r.fraction_b === null ? "缺证" : fmt(r.fraction_b, 4),
      r.sigma_b === null ? "—" : fmt(r.sigma_b, 5),
      r.stop_fit === null ? "未核" : (r.stop_fit ? "可装入" : "装不进"),
      r.eligible ? "有证" : r.ineligible_reason,
    ]),
  );
}

function receiptRows(cert) {
  if (!cert.receipts.length) return '<p class="note">还没有独立回件记录。</p>';
  return table(
    ["接件号", "区域", "有效足迹", "首签 B 份额", "本次 B 份额", "判定", "依据"],
    cert.receipts.map((r) => [
      r.receipt, r.region_code, fmt(r.support_fraction, 3),
      r.first_checkout_fraction_b === undefined ? "—" : fmt(r.first_checkout_fraction_b, 4),
      r.fraction_b === undefined ? "—" : fmt(r.fraction_b, 4),
      r.verdict === "accepted" ? "可签" : r.verdict === "returned" ? "退件" : "待补",
      r.reason,
    ]),
  );
}

function observationRows(cert) {
  return table(
    ["观测", "类型", "原格/足迹", "状态", "毛计数", "背景", "净计数", "原窗 xyxy"],
    cert.observations.map((o) => [
      o.id, o.kind, (o.sites || (o.site ? [o.site] : [])).join("、"),
      o.status, fmt(o.gross), fmt(o.background), fmt(o.net),
      o.window.inner_xyxy.join(","),
    ]),
  );
}

export async function certificateTools(ctx) {
  const existing = ctx.state.phase_certificate;
  const sessionRoles = ctx.session.certRoles ?? {};
  const sessionSigma = ctx.session.certSigma ?? Object.fromEntries(SIGMAS.map(([k, , v]) => [k, v]));
  ctx.controls.innerHTML = `<form id="cert-build" class="side-group">
    <h2>暗场分区证书</h2>
    <p class="note">按工卡原格、探测脚印与 A/B 独立实标（.21 / .91）核 B 份额；缺读细格保持缺证。</p>
    ${ROLES.map(([role, text]) => `<label>${escape(text)}<select name="${role}">
      <option value="">— 不选择 —</option>${frameOptions(ctx, sessionRoles[role])}</select></label>`).join("")}
    <h3>独立实标通道 σ（上限 .040）</h3>
    ${SIGMAS.map(([key, text, dflt]) =>
      `<label>${escape(text)}<input type="number" step="any" name="sigma_${key}"
        value="${escape(sessionSigma[key] ?? dflt)}" min="0" max="0.04" required></label>`).join("")}
    <label>试片编号<input name="specimen" value="${escape(ctx.session.certSpecimen ?? "specimen-A")}" required></label>
    <label>采集工卡 acquisition.json<textarea name="acquisition" rows="6" required>${
      escape(ctx.session.certAcq ?? JSON.stringify(ACQ_SAMPLE, null, 1))
    }</textarea></label>
    <button type="submit">开出证书</button>
  </form>
  <form id="cert-stop" class="side-group">
    <h3>接件头开口复验（两张独立原码）</h3>
    <label>开口原码一<input type="file" name="stop_first" accept=".npy" required></label>
    <label>开口原码二<input type="file" name="stop_second" accept=".npy" required></label>
    <button type="submit" class="secondary">核开口并采用分区</button>
  </form>
  <form id="cert-receipt" class="side-group">
    <h3>独立回件核收（同片同区另次原码）</h3>
    <label>接件号<input name="receipt" placeholder="如 A-W14-T14" required></label>
    <label>试片标识<input name="workpiece" placeholder="specimen-A / specimen-B" required></label>
    <label>足迹原格（逗号分隔）<input name="sites" placeholder="west" required></label>
    <label>装台 xyxy（逗号分隔）<input name="setup" placeholder="16,12,24,20" required></label>
    <label>实测台偏移 xy（逗号分隔）<input name="offset" placeholder="-3,1" required></label>
    <label>另次暗场 darkfield.npy<input type="file" name="darkfield" accept=".npy" required></label>
    <label>暗照 dark.npy<input type="file" name="dark" accept=".npy" required></label>
    <label>平场 flat.npy<input type="file" name="flat" accept=".npy" required></label>
    <button type="submit" class="secondary">核收回件</button>
  </form>`;

  const renderCertificate = (cert) => {
    if (!cert) {
      ctx.body.innerHTML = '<p class="pending">当前工程还没有暗场分区证书。在右侧选择四档原帧并粘贴采集工卡后开出。</p>';
      return;
    }
    const adopted = new Set(cert.adopted_partition);
    ctx.body.innerHTML = `<div class="plot-wrap">
      ${stats([
        ["试片", cert.specimen],
        ["有证接件区", String(cert.regions.filter((r) => r.eligible).length)],
        ["建议/采用分区", (cert.proposed_partition || []).join("、") || "—"],
        ["已采用", cert.adopted_partition.length ? cert.adopted_partition.join("、") : "待开口复验"],
        ["覆盖原格", String(new Set(cert.adopted_partition.flatMap((c) =>
          cert.regions.find((r) => r.code === c).sites)).size) + "/6"],
        ["待补细格", cert.supplement_sites.join("、")],
      ])}
      <h3>接件区域证书</h3>${regionRows(cert)}
      <p class="note">采用分区互不重叠：${[...adopted].join("、") || "尚未采用"}。
        粗块只证整块平均，缺读细格不沿用粗平均、不以邻格代填、不把无证当零。</p>
      <h3>原计数与实际原窗</h3>${observationRows(cert)}
      <h3>接件头开口</h3>${cert.stop ? stats([
        ["共同开口 xyxy", cert.stop.common_opening_xyxy.join(",")],
        ["开口尺寸 px", `${cert.stop.opening_width_px} × ${cert.stop.opening_height_px}`],
        ["相邻格实尺 px", String(cert.stop.cell_pitch_px)],
        ["同次单拍", cert.stop.single_shot ? "是" : "否"],
      ]) : '<p class="note">尚未用两张独立原码复验开口。</p>'}
      <h3>独立回件记录</h3>${receiptRows(cert)}
    </div>`;
  };

  const refresh = async () => {
    const data = await ctx.get("phase-certificate");
    if (ctx.live()) renderCertificate(data.certificate);
  };

  const form = el("cert-build");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const fd = new FormData(form);
    const frame_roles = {};
    for (const [role] of ROLES) {
      const fid = fd.get(role);
      if (fid) frame_roles[role] = fid;
    }
    let acquisition;
    try {
      acquisition = JSON.parse(fd.get("acquisition"));
    } catch (error) {
      ctx.notify("采集工卡 JSON 无法解析。", true);
      return;
    }
    ctx.session.certRoles = frame_roles;
    ctx.session.certSpecimen = fd.get("specimen");
    ctx.session.certAcq = fd.get("acquisition");
    ctx.session.certSigma = Object.fromEntries(
      SIGMAS.map(([key]) => [key, Number(fd.get(`sigma_${key}`))]),
    );
    const result = await ctx.own(() => ctx.transact("phase-certificate/build", "POST", {
      specimen: fd.get("specimen"), frame_roles, acquisition,
      channel_sigma: ctx.session.certSigma,
    }, "暗场分区证书已开出并随工程保存"));
    if (result) renderCertificate(result.certificate);
  });

  on("cert-stop", "submit", async (event) => {
    event.preventDefault();
    const fd = new FormData(event.currentTarget);
    const payload = new FormData();
    payload.set("revision", ctx.current.revision);
    payload.set("stop_first", fd.get("stop_first"));
    payload.set("stop_second", fd.get("stop_second"));
    const result = await ctx.own(() => ctx.apiUpload(
      `phase-certificate/stop`, payload, "接件头开口已复验，分区已采用",
    ));
    if (result) {
      ctx.current.state.phase_certificate = result.certificate;
      ctx.current.revision = result.project.revision;
      renderCertificate(result.certificate);
    }
  });

  on("cert-receipt", "submit", async (event) => {
    event.preventDefault();
    const fd = new FormData(event.currentTarget);
    const list = (name) => fd.get(name).split(",").map((v) => Number(v.trim()));
    const metadata = {
      revision: ctx.current.revision,
      workpiece: fd.get("workpiece"), receipt: fd.get("receipt"),
      sites: fd.get("sites").split(",").map((v) => v.trim()),
      origin_setup_xyxy: list("setup"),
      separate_measured_stage_offset_xy: list("offset"),
    };
    const payload = new FormData();
    payload.set("metadata", JSON.stringify(metadata));
    payload.set("darkfield", fd.get("darkfield"));
    payload.set("dark", fd.get("dark"));
    payload.set("flat", fd.get("flat"));
    const result = await ctx.own(() => ctx.apiUpload(
      "phase-certificate/receipt", payload, "回件已核收并记录",
    ));
    if (result) {
      ctx.current.state.phase_certificate = result.certificate;
      ctx.current.revision = result.project.revision;
      ctx.notify(`${result.receipt.receipt}：${result.receipt.reason}`);
      renderCertificate(result.certificate);
    }
  });

  await refresh();
}
