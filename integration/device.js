"use strict";
(() => {
  const el = id => document.getElementById(id);
  const controlIds = ["pumpOnBtn", "pumpOffBtn", "buzzerOnBtn", "buzzerOffBtn", "manualOnBtn", "manualOffBtn", "resetBtnCmd"];
  let state = { connection: "offline", online: false, sensor: null, can_command: false };
  let localAI = {mode:"UNKNOWN", source:"", text:"CHƯA CÓ NGUỒN ẢNH"};
  let busy = false;
  let version = 0;
  let historyBusy = false;

  el("controlNotice").before(el("espControlActions"));
  el("loginCard").classList.add("hidden");
  el("dashboard").classList.remove("hidden");
  el("logoutBtn").classList.add("hidden");
  document.querySelector(".subtitle").textContent = "ESP32 · Camera AI";
  document.querySelector(".hero-main .eyebrow").textContent = "Cảnh báo chung";
  document.querySelector(".hero-note").textContent = "Theo dõi cảm biến ESP32 và CNN K7. CNN báo lửa/khói trên TFT; vùng lửa lớn có thể kích còi theo tỷ lệ trong ảnh. Bơm hoạt động theo logic cảm biến và điều khiển ESP32.";
  document.querySelectorAll(".hero-side .eyebrow")[1].textContent = "Kết nối ESP32";
  document.querySelector(".control-card .section-hint").textContent = "ESP32";
  document.querySelector(".control-card .footer-note").textContent = "Bơm/còi riêng khả dụng ở chế độ SAFE.";

  async function api(path, body) {
    const response = await fetch(path, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Máy chủ chưa xử lý được yêu cầu.");
    return result;
  }

  function summary() {
    const sensorMode = state.online ? state.sensor?.mode : "UNKNOWN";
    const simulated = state.connection === "mock" ? " [MÔ PHỎNG]" : "";
    const espAlarm = ["ALARM", "MANUAL"].includes(sensorMode);
    const jetson = state.jetson || {};
    const jetsonFire = jetson.online && ["FIRE", "FIRE_SMOKE"].includes(jetson.status);
    const jetsonSmoke = jetson.online && ["SMOKE", "FIRE_SMOKE"].includes(jetson.status);
    const cnnOnESP = state.online && state.sensor?.cnnActive;
    const cnnFire = (!!el("aiPanel") && localAI.mode === "ALARM") || (cnnOnESP && state.sensor.cnnFire);
    const cnnSmoke = (!!el("aiPanel") && localAI.mode === "WARNING") || (cnnOnESP && state.sensor.cnnSmoke);
    const cnnSource = localAI.source === "image" ? "ẢNH" : localAI.source === "video" ? "VIDEO" : "WEBCAM";
    const aiAlarm = jetsonFire || cnnFire;
    const warning = sensorMode === "WARNING" || jetsonSmoke || cnnSmoke;
    const box = el("systemMode");
    box.className = "status-box " + (espAlarm || aiAlarm ? "ALARM" : warning ? "WARNING" : "UNKNOWN");
    if (espAlarm || aiAlarm) {
      box.textContent = "CẢNH BÁO: " + [espAlarm ? "ESP " + sensorMode + simulated : "", jetsonFire ? "JETSON PHÁT HIỆN LỬA" : "", jetsonSmoke ? "JETSON PHÁT HIỆN KHÓI" : "", cnnFire ? `CNN K7 (${cnnSource}) PHÁT HIỆN LỬA` : "", cnnSmoke ? `CNN K7 (${cnnSource}) PHÁT HIỆN KHÓI` : ""].filter(Boolean).join(" · ");
    } else if (warning) {
      box.textContent = "CẢNH BÁO: " + [sensorMode === "WARNING" ? "CẢM BIẾN ESP" + simulated : "", jetsonSmoke ? "JETSON PHÁT HIỆN KHÓI" : "", cnnSmoke ? `CNN K7 (${cnnSource}) PHÁT HIỆN KHÓI` : ""].filter(Boolean).join(" · ");
    } else {
      box.textContent = `ESP: ${sensorMode === "UNKNOWN" ? "CHƯA CÓ DỮ LIỆU MỚI" : sensorMode}${simulated} · Jetson: ${jetson.online ? "KHÔNG PHÁT HIỆN LỬA/KHÓI" : "CHƯA CÓ DỮ LIỆU MỚI"}${el("aiPanel") ? " · CNN K7: " + localAI.text : ""}`;
    }
  }

  function number(id, value, suffix = "") {
    el(id).textContent = typeof value === "number" && Number.isFinite(value) ? value + suffix : "—";
    el(id).className = "sensor-value";
  }

  function flag(id, value, yes, no, alarm = false) {
    const item = el(id);
    item.textContent = typeof value === "boolean" ? (value ? yes : no) : "—";
    const compact = item.classList.contains("compact-value");
    item.className = "sensor-value" + (compact ? " compact-value" : "") + (value === true ? (alarm ? " bad" : " device-active") : value === false ? " device-idle" : "");
  }

  function render(next) {
    state = next;
    const j = state.jetson || {};
    const jd = j.data || {};
    const labels = {FIRE:"PHÁT HIỆN LỬA", SMOKE:"PHÁT HIỆN KHÓI", FIRE_SMOKE:"PHÁT HIỆN LỬA VÀ KHÓI", SAFE:"KHÔNG PHÁT HIỆN LỬA/KHÓI"};
    el("jetsonMode").textContent = j.online ? labels[j.status] : "CHƯA CÓ DỮ LIỆU JETSON MỚI";
    el("jetsonMode").className = "status-box " + (j.online ? jd.fire ? "ALARM" : jd.smoke ? "WARNING" : "SAFE" : "UNKNOWN");
    el("jetsonMessage").textContent = j.error || (state.connection !== "firebase" ? "Chưa kết nối" : j.online ? "Đang giám sát" : "Camera ngoại tuyến");
    const pct = v => typeof v === "number" ? (100*v).toFixed(1) + "%" : "—";
    el("jetsonDetails").textContent = `Lửa: ${pct(jd.fireConf)} · Khói: ${pct(jd.smokeConf)} · FPS: ${jd.fps ?? "—"} · Cập nhật: ${jd.updatedAt ? new Date(jd.updatedAt).toLocaleString("vi-VN") : "—"}${j.online ? "" : " (chưa có dữ liệu mới)"}`;
    const data = state.sensor || {};
    if (el('aiHardwareConnection')) {
      const bridge = state.cnn_alarm || {};
      const messages = {idle:'Chưa có khung CNN để gửi.', queued:'Đang gửi cảnh báo CNN đến ESP.',
        sent:'Đã gửi kết quả CNN qua Firebase.', stopped:'Đã dừng gửi cảnh báo CNN.',
        disconnected:'Kết nối ESP32 để nhận cảnh báo CNN trên TFT/còi.',
        firmware_update_required:'ESP cần firmware hỗ trợ cảnh báo CNN.', error:bridge.error || 'Chưa gửi được cảnh báo CNN.'};
      el('aiHardwareConnection').textContent = messages[bridge.status] || messages.idle;
      if (state.online && data.cnnActive) el('aiHardwareConnection').textContent +=
        ` ESP đang nhận CNN: ${data.cnnFire ? 'LỬA' : ''}${data.cnnFire && data.cnnSmoke ? ' + ' : ''}${data.cnnSmoke ? 'KHÓI' : ''}${!data.cnnFire && !data.cnnSmoke ? 'không phát hiện lửa/khói' : ''}${data.cnnNearFire ? ' · VÙNG LỬA LỚN / yêu cầu còi' : ''}.`;
    }
    const source = state.connection === "mock" ? "MÔ PHỎNG ESP32" : state.connection === "firebase" ? "ESP32 / Firebase" : "Chưa kết nối ESP32";
    el("userInfo").textContent = source;
    document.querySelector(".hero-indicator").textContent = el("aiPanel") ? "CNN K7 · Jetson" : "Jetson";
    el("espBadge").textContent = source + (state.connection === "offline" ? "" : state.online ? " · Có dữ liệu mới" : " · Chưa có dữ liệu mới");
    el("dataStatus").textContent = "◉ " + el("espBadge").textContent;
    el("espMode").textContent = "ESP: " + (state.online ? data.mode : "CHƯA CÓ DỮ LIỆU MỚI");
    el("espSimulation").classList.toggle("hidden", state.connection !== "mock");
    el("espScenario").value = state.scenario || "normal";
    el("espEnableControl").textContent = state.armed ? "Khóa điều khiển" : "Mở điều khiển";
    el("espEnableControl").disabled = busy;
    el("espControlStatus").textContent = state.can_command ? "ĐÃ MỞ ĐIỀU KHIỂN" : "ĐANG KHÓA ĐIỀU KHIỂN";
    const connected = state.connection === "firebase" && state.online;
    el("espConnectConfigured").textContent = connected ? "Đã kết nối" : "Kết nối ESP32";
    el("espConnectConfigured").disabled = busy || connected;
    document.querySelectorAll(".dashboard-grid .section-hint").forEach(item => {
      item.textContent = source + (state.sensor && !state.online ? " · Dữ liệu cũ" : "");
    });
    number("temperature", data.tempC, " °C"); number("humidity", data.humi, " %");
    if (data.dhtOk === false) { el("temperature").textContent = "Lỗi DHT"; el("humidity").textContent = "Lỗi DHT"; }
    number("mq2", data.mq2AO); number("flameDo", data.flameDO); number("flameAo", data.flameAO);
    number("servoAngle", data.servoAngle, "°");
    flag("fire", data.fire, "CÓ LỬA", "KHÔNG", true); flag("gas", data.gas, "CÓ KHÍ", "KHÔNG", true);
    for (const id of ["buzzer", "pump", "rgb", "manualBtn", "resetBtn"]) flag(id, data[id], "ON", "OFF");
    const seconds = typeof data.updatedAt === "number" ? Math.floor(data.updatedAt / 1000) : null;
    el("updatedAt").textContent = "⏱ ESP hoạt động: " + (seconds === null ? "—" : `${Math.floor(seconds / 3600)}h ${Math.floor(seconds % 3600 / 60)}m ${seconds % 60}s`);
    const stamp = data.lastSeen;
    el("espLastSeen").textContent = typeof stamp === "number" ? "Cập nhật: " + new Date(stamp).toLocaleString("vi-VN") + (state.online ? " · Đang cập nhật" : " · Đã cũ hoặc chưa hợp lệ") : "Chưa có dữ liệu";
    const pending = state.last_command?.status === "PENDING";
    for (const id of controlIds) el(id).disabled = busy || !state.can_command || pending;
    for (const id of ["pumpOnBtn", "pumpOffBtn", "buzzerOnBtn", "buzzerOffBtn"]) {
      el(id).disabled ||= data.mode !== "SAFE";
    }
    let notice = !state.online ? state.connection === "offline" ? "Bấm Mở điều khiển để bắt đầu." : "ESP chưa có dữ liệu mới." :
      !state.firmware_ready ? "Firmware chưa hỗ trợ điều khiển." :
      !state.armed ? "Chưa mở điều khiển." :
      state.connection === "mock" ? "Chế độ mô phỏng." : "Đã sẵn sàng.";
    if (state.last_command) {
      const labels = {PENDING:"Đang chờ phản hồi", ACKNOWLEDGED:"ESP đã nhận/xử lý", REJECTED:"ESP từ chối lệnh", TIMEOUT:"Hết thời gian chờ"};
      notice += " Lệnh: " + (labels[state.last_command.status] || state.last_command.status) + ".";
      if (state.last_command.delivery_uncertain && state.last_command.status === "PENDING") notice += " Chưa xác nhận gửi lệnh.";
    }
    if (state.online && data.cnnActive && data.cnnNearFire) notice += ' CNN đang yêu cầu còi vì vùng lửa lớn; nút Reset trên ESP được ưu tiên.';
    el("controlNotice").textContent = notice;
    el("controlNotice").classList.toggle("unlocked", Boolean(state.can_command));
    if (state.error) el("espMessage").textContent = state.error;
    else if (state.legacy_firmware) el("espMessage").textContent = "Đã đọc bản ghi firmware cũ. Nạp firmware tích hợp v2 để có thời điểm cập nhật và phản hồi lệnh.";
    else if (state.connection === "firebase") el("espMessage").textContent = state.online ? "ESP đã kết nối" : "Đang chờ dữ liệu ESP";
    else if (state.connection === "mock") el("espMessage").textContent = "Chế độ mô phỏng";
    else el("espMessage").textContent = "Chưa kết nối ESP32";
    summary();
  }

  async function mutate(path, body, connectForControl = false) {
    if (busy) return;
    busy = true;
    version += 1;
    render(state);
    el("espMessage").textContent = path.endsWith("/arm") ? "Đang cập nhật quyền điều khiển…" : path.endsWith("/command") ? "Đang gửi lệnh, chờ ESP phản hồi…" : "Đang kết nối Firebase…";
    el("espConnectConfigured").disabled = true;
    el("espConnect").disabled = true;
    el("espDisconnect").disabled = true;
    try {
      if (connectForControl && body.enabled && state.connection === "offline") {
        render(await api("/api/device/connect-configured", {}));
      }
      render(await api(path, body));
    } catch (error) {
      // Re-read state: a failed login intentionally disconnects the previous source.
      try { render(await api("/api/device")); } catch (_) { render({...state, online:false, can_command:false, armed:false}); }
      el("espMessage").textContent = error.message;
    } finally {
      busy = false;
      renderControls();
      el("espConnect").disabled = false;
      el("espDisconnect").disabled = false;
    }
  }

  function renderControls() {
    const message = el("espMessage").textContent;
    render(state);
    el("espMessage").textContent = message;
  }

  el("espSource").onchange = () => {
    const firebase = el("espSource").value === "firebase";
    el("espEmailField").classList.toggle("hidden", !firebase);
    el("espPasswordField").classList.toggle("hidden", !firebase);
    el("espEmail").required = firebase;
    el("espPassword").required = firebase;
  };
  el("espConnectForm").onsubmit = async event => {
    event.preventDefault();
    const payload = {mode:el("espSource").value};
    if (payload.mode === "firebase") { payload.email = el("espEmail").value; payload.password = el("espPassword").value; }
    el("espPassword").value = "";
    await mutate("/api/device/connect", payload);
  };
  el("espConnectConfigured").onclick = () => {
    if (state.connection === "firebase" && state.online) return;
    el("espSource").value = "firebase"; el("espSource").onchange();
    void mutate("/api/device/connect-configured", {});
  };
  el("espDisconnect").onclick = () => { el("espSource").value = "offline"; el("espSource").onchange(); void mutate("/api/device/connect", {mode:"offline"}); };
  el("espEnableControl").onclick = () => void mutate("/api/device/arm", {enabled:!state.armed}, true);
  el("espScenario").onchange = () => void mutate("/api/device/scenario", {name:el("espScenario").value});
  const commands = {pumpOnBtn:["pump",true],pumpOffBtn:["pump",false],buzzerOnBtn:["buzzer",true],buzzerOffBtn:["buzzer",false],manualOnBtn:["manualAlarm",true],manualOffBtn:["manualAlarm",false],resetBtnCmd:["resetAlarm",true]};
  for (const [id,[action,value]] of Object.entries(commands)) el(id).onclick = () => void mutate("/api/device/command", {action,value});

  window.addEventListener("ai-state", event => { localAI = event.detail; summary(); });

  async function refresh() {
    if (busy) return;
    const token = version;
    try { const next = await api("/api/device"); if (token === version) render(next); }
    catch (_) { if (token === version) render({...state, jetson:{online:false}, online:false, can_command:false, armed:false, error:"Mất kết nối máy chủ cục bộ. Kiểm tra cửa sổ chạy web."}); }
  }

  async function history() {
    if (historyBusy) return;
    historyBusy = true;
    try {
      const result = await api("/api/history");
      el("historyRows").replaceChildren();
      for (const row of result.events) {
        if (row.source === "ai" && !el("aiPanel")) continue;
        const tr = document.createElement("tr");
        const source = {mock:"MÔ PHỎNG", firebase:"ESP THẬT", ai:"CNN K7", jetson:"JETSON YOLOv8n"}[row.source] || row.source;
        const category = {camera:"Camera Jetson",sensor:"Cảm biến",detection:"Nhận diện từng khung",command:"Gửi lệnh",command_result:"Phản hồi lệnh"}[row.category] || row.category;
        const p = row.payload;
        const details = row.category === "sensor" ? `Nhiệt: ${p.dhtOk === false ? "lỗi DHT" : p.tempC ?? "—"} · Ẩm: ${p.humi ?? "—"} · MQ2: ${p.mq2AO ?? "—"}` :
          row.category === "camera" ? `Lửa: ${p.fireConf} · Khói: ${p.smokeConf} · FPS: ${p.fps}` : row.category === "detection" ? `${p.input_source} · ${p.detections?.length || 0} hộp · ${p.processing_ms} ms` : `${p.action} = ${p.value}`;
        for (const text of [new Date(row.timestamp_ms).toLocaleString("vi-VN"), source, category, row.mode, details]) {
          const td = document.createElement("td"); td.textContent = text; tr.append(td);
        }
        el("historyRows").append(tr);
      }
      el("historyMessage").textContent = "100 bản ghi gần nhất";
    } catch (_) { el("historyMessage").textContent = "Chưa tải được lịch sử từ máy chủ."; }
    finally { historyBusy = false; }
  }
  el("jetsonOpenVideo").onclick = () => {
    try {
      const url = new URL(el("jetsonVideoURL").value);
      if (!["http:","https:"].includes(url.protocol) || url.username || url.password) throw new Error();
      window.open(url.href, "_blank", "noopener,noreferrer");
    } catch (_) { el("jetsonMessage").textContent = "Nhập URL http/https của Jetson, ví dụ http://192.168.1.20:8080/video."; }
  };
  document.querySelectorAll(".sidebar nav a").forEach(link => link.addEventListener("click", () => {
    document.querySelectorAll(".sidebar nav a").forEach(item => item.classList.toggle("nav-active",item===link));
    if (link.getAttribute("href") === "#history") el("history").open = true;
  }));
  el("espSource").onchange();
  render(state);
  void refresh(); void history();
  setInterval(() => { void refresh(); }, 2000);
  setInterval(() => { void history(); }, 5000);
})();
