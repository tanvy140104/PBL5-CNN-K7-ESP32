"use strict";
(() => {
  const el = id => document.getElementById(id);
  const video = el("aiVideo"), resultImage = el("aiResult"), canvas = document.createElement("canvas");
  let epoch = 0, source = "", camera = null, objectURL = null, timer = null;
  let request = null, ready = false, lastResultAt = 0, pendingSince = 0, videoPending = false;
  let unavailable = false;
  const smokeConfirmation = new window.CNNSmokeConfirmation();
  let rawInputURL = null;
  let lastFrameTime = null, lastInputBlob = null;
  let hardwareStream = crypto.randomUUID();
  const names = {image:"ẢNH", video:"VIDEO", webcam:"WEBCAM LAPTOP"};
  const modeLabels = {ALARM:"PHÁT HIỆN LỬA", WARNING:"PHÁT HIỆN KHÓI", NO_DETECTION:"KHÔNG PHÁT HIỆN LỬA/KHÓI"};

  function mode(code, text) {
    el("aiMode").className = "status-box " + (code === "ALARM" ? "ALARM" : code === "WARNING" ? "WARNING" : "UNKNOWN");
    el("aiMode").textContent = text;
    window.dispatchEvent(new CustomEvent("ai-state", {detail:{mode:code, text, source, live:source === "video" || source === "webcam"}}));
  }
  function historical(reason) {
    mode("UNKNOWN", reason);
    if (resultImage.getAttribute("src") && !el("aiTiming").textContent.includes("Kết quả cũ")) el("aiTiming").textContent += " · Kết quả cũ chỉ để xem lại.";
  }
  function releaseHardware() {
    const stream = hardwareStream;
    hardwareStream = crypto.randomUUID();
    // Invalidate in-flight predictions too. Firmware also expires the last frame locally.
    void fetch('/api/cnn/stop', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({stream}), keepalive:true}).catch(() => {});
  }
  function reset(reason = "CHƯA CÓ NGUỒN ẢNH") {
    releaseHardware();
    smokeConfirmation.reset(); lastFrameTime = null; lastInputBlob = null;
    epoch += 1; source = ""; videoPending = false; lastResultAt = 0; pendingSince = 0;
    clearTimeout(timer); timer = null;
    if (request) request.abort(); request = null;
    if (camera) { camera.getTracks().forEach(track => track.stop()); camera = null; }
    video.pause(); video.srcObject = null; video.removeAttribute("src"); video.load();
    if (objectURL) { URL.revokeObjectURL(objectURL); objectURL = null; }
    historical(reason);
    return epoch;
  }
  function display(result, tag, frameTime, inputBlob) {
    if (tag !== epoch) return;
    if (!modeLabels[result.mode] || !Array.isArray(result.detections) || typeof result.image_base64 !== "string") {
      throw new Error("Kết quả CNN không đúng định dạng.");
    }
    lastResultAt = Date.now(); lastInputBlob = inputBlob;
    const live = source === "video" || source === "webcam";
    const hasFire = result.detections.some(d=>d.name === "fire");
    const hasSmoke = result.detections.some(d=>d.name === "smoke");
    const smokeState = live ? smokeConfirmation.update(result.detections) : {confirmed:hasSmoke,streak:1,required:1};
    const waitingSmoke = live && hasSmoke && !smokeState.confirmed;
    const effectiveMode = hasFire ? "ALARM" : smokeState.confirmed ? "WARNING" : waitingSmoke ? "UNKNOWN" : "NO_DETECTION";
    const dataURL = "data:image/jpeg;base64," + result.image_base64;
    resultImage.src = dataURL; resultImage.classList.remove("hidden");
    el("aiDownload").href = dataURL; el("aiDownload").classList.remove("hidden");
    if (rawInputURL) URL.revokeObjectURL(rawInputURL);
    rawInputURL = URL.createObjectURL(inputBlob);
    el("aiSaveExample").href = rawInputURL;
    el("aiSaveExample").download = "cnn_k7_review_" + new Date().toISOString().replace(/[:.]/g,"-") + ".jpg";
    el("aiSaveExample").classList.remove("hidden");
    el("aiDetections").replaceChildren();
    for (const detection of result.detections) {
      const li = document.createElement("li");
      const label = detection.name === "fire" ? "Lửa" : detection.name === "smoke" ? "Khói" : detection.name;
      li.textContent = `${label}: ${(100*detection.score).toFixed(1)}%` + (detection.name === "smoke" && waitingSmoke ? ` · Ứng viên, chờ ${smokeState.streak}/${smokeState.required} khung` : "");
      el("aiDetections").append(li);
    }
    const model = result.model || {};
    el("aiTiming").textContent = `${model.run_id || "HF-014"} · ${model.device || "laptop"} · ${result.processing_ms} ms · ngưỡng lửa ${model.thresholds?.fire ?? model.threshold ?? 0.5} / khói ${model.thresholds?.smoke ?? 0.8} · ${result.width} × ${result.height}` + (frameTime === null ? " · Ảnh tĩnh" : ` · Khung nguồn tại ${frameTime.toFixed(2)} giây · Tổng ${result.client_elapsed_ms} ms · Trễ nguồn ${Math.max(0,video.currentTime-frameTime).toFixed(2)} giây`);
    mode(effectiveMode, waitingSmoke && !hasFire ? `${names[source]}: ỨNG VIÊN KHÓI ${smokeState.streak}/${smokeState.required} KHUNG · CHƯA XÁC NHẬN` : `${names[source]}: ${modeLabels[effectiveMode]}`);
    el("aiStatus").textContent = source === "image" ? "Đã phân tích ảnh tĩnh." : "Đang nhận diện " + (source === "webcam" ? "webcam laptop" : "video") + ".";
    const alarm = result.hardware_alarm || {};
    const ratio = (alarm.fireAreaPermille || 0) / 10;
    el('aiHardwareStatus').textContent = `Vùng lửa ${ratio.toFixed(1)}% khung hình · ` +
      (alarm.nearFire ? 'VÙNG LỬA LỚN: yêu cầu còi' : alarm.near_streak ? `Chờ xác nhận ${alarm.near_streak}/${alarm.required_frames} khung` : 'Chưa đạt ngưỡng còi theo kích thước') +
      '. Ước lượng theo ảnh, không phải khoảng cách đo bằng mét.';
  }
  function cancelFrame() {
    releaseHardware();
    smokeConfirmation.reset(); lastFrameTime = null;
    epoch += 1; clearTimeout(timer); timer = null; videoPending = false;
    if (request) request.abort(); request = null;
    pendingSince = 0; lastResultAt = 0;
  }
  async function jpeg(image) {
    const width = image.videoWidth || image.naturalWidth || image.width;
    const height = image.videoHeight || image.naturalHeight || image.height;
    if (!width || !height) throw new Error("Chưa có khung hình để phân tích.");
    const ratio = Math.min(1, 960 / Math.max(width, height));
    canvas.width = Math.max(1, Math.round(width * ratio)); canvas.height = Math.max(1, Math.round(height * ratio));
    canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
    return await new Promise((resolve,reject) => canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error("Không chuyển được ảnh.")), "image/jpeg", 0.86));
  }
  async function infer(blob, tag, frameTime, capturedAt = performance.now()) {
    if (tag !== epoch) return;
    const controller = new AbortController(); request = controller; pendingSince = Date.now();
    const timeout = setTimeout(() => controller.abort(), 45000);
    try {
      const response = await fetch("/api/predict", {method:"POST", headers:{"Content-Type":"image/jpeg", "X-AI-Source":source, "X-AI-Stream":hardwareStream, "X-AI-Sensitivity":el("aiSensitivity").value}, body:blob, signal:controller.signal});
      const result = await response.json();
      if (tag !== epoch) return;
      if (!response.ok) throw new Error(result.error || "Không xử lý được khung hình.");
      if (source !== "image" && (video.paused || video.ended)) return;
      result.client_elapsed_ms = Math.round(performance.now() - capturedAt);
      display(result, tag, frameTime, blob);
    } finally {
      clearTimeout(timeout);
      if (request === controller) { request = null; pendingSince = 0; }
    }
  }
  async function loop(tag) {
    if (tag !== epoch || !["video","webcam"].includes(source) || video.paused || video.ended || videoPending) return;
    if (request || video.readyState < 2) { timer = setTimeout(() => loop(tag), 200); return; }
    const frameTime = video.currentTime;
    if (lastFrameTime !== null && Math.abs(frameTime-lastFrameTime)<0.001) { timer=setTimeout(()=>loop(tag),200);return; }
    lastFrameTime = frameTime;
    const started = Date.now(), capturedAt = performance.now(); videoPending = true;
    try {
      const blob = await jpeg(video);
      await infer(blob, tag, frameTime, capturedAt);
    } catch (error) {
      if (tag === epoch) { releaseHardware(); smokeConfirmation.reset(); mode("UNKNOWN", "CNN CHƯA CÓ KẾT QUẢ MỚI"); el("aiStatus").textContent = "Không xử lý được: " + (error.name === "AbortError" ? "đã hết thời gian chờ CNN." : error.message); }
    } finally {
      if (tag === epoch) { videoPending = false; timer = setTimeout(() => loop(tag), Math.max(10, 100 - (Date.now() - started))); }
    }
  }
  function waitLoaded(target, event) {
    return new Promise((resolve,reject) => {
      const done = () => { cleanup(); resolve(); };
      const fail = () => { cleanup(); reject(new Error("Trình duyệt không đọc được tệp này. Hãy thử JPEG/PNG hoặc MP4/WebM.")); };
      const cleanup = () => { target.removeEventListener(event,done); target.removeEventListener("error",fail); };
      target.addEventListener(event,done,{once:true}); target.addEventListener("error",fail,{once:true});
    });
  }
  el("aiFile").onchange = async () => {
    const file = el("aiFile").files[0]; if (!file || !ready) return;
    const tag = reset("ĐANG ĐỌC TỆP…");
    try {
      objectURL = URL.createObjectURL(file);
      if (file.type.startsWith("image/")) {
        source = "image"; el("aiMedia").classList.add("image-only");
        const image = new Image(); const loaded = waitLoaded(image,"load"); image.src = objectURL; await loaded;
        if (tag !== epoch) return;
        mode("UNKNOWN", "ĐANG PHÂN TÍCH ẢNH…"); el("aiStatus").textContent = "CNN đang xử lý ảnh, vui lòng chờ.";
        await infer(await jpeg(image), tag, null);
      } else if (file.type.startsWith("video/")) {
        source = "video"; el("aiMedia").classList.remove("image-only");
        const loaded = waitLoaded(video,"loadeddata"); video.src = objectURL; video.muted = true; await loaded;
        if (tag !== epoch) return;
        mode("UNKNOWN", "ĐANG CHỜ KHUNG HÌNH VIDEO…"); await video.play();
      } else throw new Error("Hãy chọn tệp ảnh hoặc video.");
    } catch (error) {
      if (tag === epoch) { reset("KHÔNG XỬ LÝ ĐƯỢC TỆP"); el("aiStatus").textContent = "Không xử lý được: " + error.message; }
    }
  };
  el("aiWebcam").onclick = async () => {
    if (!ready) return;
    const tag = reset("ĐANG MỞ WEBCAM…"); el("aiFile").value = "";
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("Hãy mở web bằng http://127.0.0.1:8765 trong Chrome hoặc Edge.");
      const stream = await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},facingMode:"user"},audio:false});
      if (tag !== epoch) { stream.getTracks().forEach(track => track.stop()); return; }
      camera = stream; source = "webcam"; el("aiMedia").classList.remove("image-only");
      const loaded = waitLoaded(video,"loadeddata"); video.srcObject = camera; video.muted = true; await loaded;
      if (tag !== epoch) return;
      camera.getVideoTracks().forEach(track => track.addEventListener("ended", () => { if (tag === epoch) { reset("WEBCAM ĐÃ NGẮT"); el("aiStatus").textContent = "Webcam đã bị ngắt. Bấm mở webcam để thử lại."; } }));
      await video.play();
    } catch (error) {
      if (tag !== epoch) return;
      reset("KHÔNG MỞ ĐƯỢC WEBCAM");
      const messages = {NotAllowedError:"Bạn cần cho phép quyền camera trong trình duyệt.",NotFoundError:"Không tìm thấy webcam.",NotReadableError:"Webcam đang bận hoặc chưa truy cập được. Đóng ứng dụng khác đang dùng camera."};
      el("aiStatus").textContent = messages[error.name] || error.message;
    }
  };
  video.addEventListener("play", () => {
    if (!["video","webcam"].includes(source)) return;
    mode("UNKNOWN", "ĐANG CHỜ KẾT QUẢ CNN…"); el("aiStatus").textContent = "Đang lấy khung hình để nhận diện.";
    clearTimeout(timer); void loop(epoch);
  });
  video.addEventListener("pause", () => { if (["video","webcam"].includes(source)) { cancelFrame(); historical(video.ended ? "VIDEO ĐÃ KẾT THÚC" : "VIDEO / WEBCAM ĐANG TẠM DỪNG"); } });
  video.addEventListener("ended", () => { if (source === "video") { releaseHardware(); historical("VIDEO ĐÃ KẾT THÚC"); } });
  video.addEventListener("seeking", () => { if (source === "video") { cancelFrame(); historical("ĐANG CHUYỂN VỊ TRÍ VIDEO…"); } });
  video.addEventListener("seeked", () => { if (source === "video" && !video.paused) void loop(epoch); });
  el("aiSensitivity").onchange = async () => {
    cancelFrame();const tag=epoch;historical("ĐÃ ĐỔI ĐỘ NHẠY KHÓI");
    if(source==="image" && lastInputBlob){
      try{await infer(lastInputBlob,tag,null);}catch(error){if(tag===epoch)el("aiStatus").textContent="Không xử lý được: "+error.message;}
    }else if(["video","webcam"].includes(source) && !video.paused)void loop(tag);
  };
  el("aiStop").onclick = () => { reset(); el("aiFile").value = ""; el("aiStatus").textContent = "Đã dừng CNN và tắt webcam. Có thể chọn nguồn khác."; };
  window.addEventListener("beforeunload", () => { reset(); if (rawInputURL) URL.revokeObjectURL(rawInputURL); });
  setInterval(() => {
    if (!["video","webcam"].includes(source) || video.paused) return;
    const stamp = lastResultAt || pendingSince;
    if (stamp && Date.now() - stamp > 15000) { smokeConfirmation.reset(); mode("UNKNOWN", "CNN CHƯA CÓ KHUNG HÌNH MỚI"); el("aiStatus").textContent = "Quá 15 giây chưa có kết quả mới. Khung kết quả cũ chỉ để xem lại."; }
  },1000);
  async function health() {
    try {
      const response = await fetch("/api/health"); if (!response.ok) throw new Error("Chưa kết nối được máy chủ CNN.");
      const info = await response.json();
      if (!info.local_inference_available) { unavailable = true; el("aiPanel").classList.add("hidden"); return; }
      if (el("aiModelInfo")) el("aiModelInfo").textContent = `${info.model.architecture} · ${info.model.run_id} · ${info.model.device} · Tấn Vỹ`;
      el("aiSensitivity").disabled = false; el("aiSensitivity").querySelector('option[value="sensitive"]').disabled = !(info.model.sensitivity_modes || []).includes("sensitive");
      ready = true; el("aiFile").disabled = false; el("aiWebcam").disabled = false;
      el("aiStatus").textContent = "CNN sẵn sàng";
    } catch (error) {
      el("aiStatus").textContent = error.message; if (!unavailable) setTimeout(health,3000);
    }
  }
  mode("UNKNOWN", "CHƯA CÓ NGUỒN ẢNH"); void health();
})();
