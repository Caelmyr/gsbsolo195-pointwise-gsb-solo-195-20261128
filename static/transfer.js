"use strict";

const el = id => document.getElementById(id);
const state = { card: null, plan: null, knitout: "" };

const post = async (url, body) => {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "请求未完成。");
  return data;
};

const rgb = c => `rgb(${c[0]},${c[1]},${c[2]})`;
const rackText = r => (r === 0 ? "0" : (r > 0 ? `+${r}` : `${r}`));

function swatch(colour, label) {
  const node = document.createElement("div");
  node.className = "loop-chip";
  const patch = document.createElement("div");
  patch.className = "swatch";
  patch.style.background = rgb(colour);
  const tag = document.createElement("small");
  tag.textContent = label;
  node.append(patch, tag);
  return node;
}

function renderCard(data, objectUrl) {
  state.card = data;
  state.plan = null;
  el("card-image").src = objectUrl;
  el("card-readout").hidden = false;
  el("make-plan").disabled = false;
  el("verify-btn").disabled = false;

  const loops = el("loop-swatches");
  loops.replaceChildren(...data.loop_colours.map((c, i) => swatch(c, `f${i} · 活目${i}`)));

  const caps = el("capacity-row");
  caps.replaceChildren(...data.capacities.map((value, i) => {
    const cell = document.createElement("div");
    cell.className = "capacity-cell";
    cell.innerHTML = `<strong>${value}</strong><small>纱段 ${i}–${i + 1}</small>`;
    return cell;
  }));

  const chips = el("chip-row");
  chips.replaceChildren(...data.chips.map((chip, needle) => {
    const cell = document.createElement("div");
    cell.className = "chip-cell";
    const pair = document.createElement("div");
    pair.className = "chip-pair";
    chip.colours.forEach(colour => {
      const dot = document.createElement("span");
      dot.style.background = rgb(colour);
      pair.append(dot);
    });
    const tag = document.createElement("small");
    tag.textContent = `前针 f${needle} → 活目 ${chip.wanted_loops.length ? chip.wanted_loops.join("/") : "?"}`;
    cell.append(pair, tag);
    return cell;
  }));

  const warning = el("card-warning");
  if (data.unmatched_colours.length) {
    warning.hidden = false;
    warning.textContent = `有 ${data.unmatched_colours.length} 枚色签颜色不在七只活目原色内，按不可兑现处理。`;
  } else {
    warning.hidden = true;
  }
  clearOutputs();
}

function clearOutputs() {
  el("plan-summary").hidden = true;
  el("final-row").replaceChildren();
  el("move-timeline").replaceChildren();
  el("verify-result").hidden = true;
  el("verify-timeline").replaceChildren();
  el("download-knitout").disabled = true;
  if (!state.plan) el("knitout-text").value = "";
}

async function readCard(file) {
  const form = new FormData();
  form.append("card", file);
  const response = await fetch("/api/transfer-bench/read-card", { method: "POST", body: form });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "量卡读取失败。");
  renderCard(data, URL.createObjectURL(file));
}

function chipTargets() {
  return state.card.chips.map(chip => chip.wanted_loops);
}

function renderPlan(payload) {
  if (!payload.feasible) {
    el("knitout-text").value = "";
    el("plan-summary").hidden = false;
    el("plan-summary").innerHTML =
      `<div class="metric"><strong>无解</strong><small>${payload.error}</small></div>`;
    el("move-timeline").replaceChildren();
    el("final-row").replaceChildren();
    el("download-knitout").disabled = true;
    return;
  }
  const { plan, knitout } = payload;
  state.plan = plan;
  state.knitout = knitout;
  el("knitout-text").value = knitout;
  el("download-knitout").disabled = false;

  const summary = el("plan-summary");
  summary.hidden = false;
  const total = state.card.chips.filter(c => c.wanted_loops.length).length;
  summary.innerHTML =
    `<div class="metric"><strong>${plan.transfer_count}</strong><small>实际移圈次数</small></div>` +
    `<div class="metric"><strong>${plan.honoured_count} / ${total}</strong><small>兑现色签</small></div>` +
    `<div class="metric"><strong>${plan.final_order.map(i => `活目${i}`).join(" · ")}</strong><small>末针色序 f0→f6</small></div>`;

  renderTimeline(plan.trajectories, el("move-timeline"));
  renderFinal(plan);
}

function renderTimeline(trajectories, root) {
  const racks = [0, 2, -1, 0];
  root.replaceChildren(...racks.map((rack, stop) => {
    const block = document.createElement("div");
    block.className = "stop-block";
    const head = document.createElement("header");
    head.innerHTML = `<span>停档 ${stop + 1} · rack ${rackText(rack)}</span><span>背床 j 针横位 j+${rack}</span>`;
    block.append(head);
    const idle = document.createElement("div");
    idle.className = "rack-line";
    idle.textContent = stop === 0 ? "初始挂针 f0..f6" : `平滑摇床到 ${rackText(rack)}，途中不移圈`;
    block.append(idle);
    trajectories.forEach((traj, loop) => {
      const previous = stop === 0 ? ["f", loop] : traj[stop - 1];
      const slot = traj[stop];
      if (previous[0] !== slot[0]) {
        const line = document.createElement("div");
        line.className = "xfer-line";
        line.innerHTML = `xfer ${previous[0]}${previous[1]} ${slot[0]}${slot[1]}` +
          `<span class="loop-tag">活目${loop}（${rgb(state.card.loop_colours[loop])}）</span>`;
        block.append(line);
      }
    });
    return block;
  }));
}

function renderFinal(plan) {
  const root = el("final-row");
  const kept = new Set(plan.honoured_needles);
  root.replaceChildren(...plan.final_order.map((loop, needle) => {
    const slot = document.createElement("div");
    slot.className = "final-slot" + (kept.has(needle) ? " kept" : "");
    const patch = document.createElement("div");
    patch.className = "swatch";
    patch.style.background = rgb(state.card.loop_colours[loop]);
    const tag = document.createElement("small");
    tag.textContent = `f${needle} · 活目${loop}`;
    slot.append(patch, tag);
    return slot;
  }));
}

function renderVerify(result) {
  const box = el("verify-result");
  box.hidden = false;
  box.className = "verify-result " + (result.safe ? "safe" : "unsafe");
  if (result.safe) {
    box.innerHTML =
      `<h3><span class="badge ok">可安全跑完</span> 共 ${result.step} 令</h3>` +
      `<div class="detail">末针色序 f0→f6：${result.final_order.map(i => `活目${i}`).join(" · ")}<br>` +
      `兑现色签 ${result.honoured_count} / ${result.chip_total}（前针 ${result.honoured_needles.length ? result.honoured_needles.map(n => "f" + n).join("、") : "无"}）</div>`;
  } else {
    box.innerHTML =
      `<h3><span class="badge bad">不能照此跑</span> 卡在第 ${result.step} 令</h3>` +
      `<div class="detail">${result.error}</div>`;
  }
  const root = el("verify-timeline");
  if (!result.events) {
    root.replaceChildren();
    return;
  }
  root.replaceChildren(...result.events.map(event => {
    const block = document.createElement("div");
    block.className = "stop-block";
    if (event.xfer) {
      const line = document.createElement("div");
      line.className = "xfer-line";
      line.innerHTML = `第 ${event.step} 令 · xfer ${event.xfer[0]} ${event.xfer[1]}` +
        `<span class="loop-tag">活目${event.loop} · rack ${rackText(event.rack)}</span>`;
      block.append(line);
    } else {
      const line = document.createElement("div");
      line.className = "rack-line";
      line.textContent = `第 ${event.step} 令 · rack ${rackText(event.declared)}`;
      block.append(line);
    }
    return block;
  }));
}

el("card-file").addEventListener("change", async event => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    await readCard(file);
  } catch (err) {
    alert(err.message);
  }
});

el("sample-card").addEventListener("click", async () => {
  try {
    const response = await fetch("/api/transfer-bench/sample-card.png");
    const blob = await response.blob();
    const file = new File([blob], "sample-card.png", { type: "image/png" });
    await readCard(file);
  } catch (err) {
    alert(err.message);
  }
});

el("make-plan").addEventListener("click", async () => {
  if (!state.card) return;
  try {
    const payload = await post("/api/transfer-bench/plan", {
      capacities: state.card.capacities,
      chips: chipTargets(),
    });
    renderPlan(payload);
  } catch (err) {
    alert(err.message);
  }
});

el("download-knitout").addEventListener("click", () => {
  if (!state.knitout) return;
  const blob = new Blob([state.knitout], { type: "text/plain" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "cuff-transfer.k";
  link.click();
  URL.revokeObjectURL(url);
});

el("knitout-file").addEventListener("change", async event => {
  const file = event.target.files[0];
  if (!file) return;
  el("knitout-text").value = await file.text();
});

el("verify-btn").addEventListener("click", async () => {
  if (!state.card) return;
  const text = el("knitout-text").value;
  if (!text.trim()) {
    alert("先贴上或载入要核验的 knitout 文件。");
    return;
  }
  try {
    const result = await post("/api/transfer-bench/verify", {
      capacities: state.card.capacities,
      chips: chipTargets(),
      knitout: text,
    });
    renderVerify(result);
  } catch (err) {
    alert(err.message);
  }
});
