const chatBox = document.getElementById("chat-box");
const input = document.getElementById("input");
const sendBtn = document.getElementById("send");
const fileInput = document.getElementById("file-input");
const previewBar = document.getElementById("preview-bar");
const statusDot = document.getElementById("status");
const statusText = document.getElementById("status-text");

let busy = false;
let pendingImages = [];

function renderText(text) {
  let html = text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
  html = html.replace(/!\[([^\]]*)\]\((\/uploads\/[^)]+)\)/g,
    '<img src="$2" alt="$1" class="chat-img" loading="lazy">');
  html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener">$1</a>');
  html = html.replace(/\n/g, '<br>');
  return html;
}

function addMsg(role, text) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.innerHTML = renderText(text);
  div.appendChild(bubble);
  chatBox.appendChild(div);
  chatBox.scrollTop = chatBox.scrollHeight;
  return bubble;
}

async function send() {
  const text = input.value.trim();
  if ((!text && !pendingImages.length) || busy) return;

  // 上传待发送的图片
  let imageMarkdown = "";
  for (const f of pendingImages) {
    const fd = new FormData();
    fd.append("file", f);
    try {
      const r = await fetch("/api/upload", { method: "POST", body: fd });
      const d = await r.json();
      if (d.ok) imageMarkdown += `\n![${f.name}](${d.url})`;
    } catch (e) { /* skip */ }
  }
  pendingImages = [];
  previewBar.innerHTML = "";
  input.value = "";
  autoResize();

  const fullText = text + imageMarkdown;
  if (!fullText.trim()) { input.focus(); return; }

  addMsg("user", fullText);
  const bubble = addMsg("assistant", "");
  bubble.classList.add("typing");
  busy = true;
  sendBtn.disabled = true;

  let rawText = "";
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: fullText, user_id: "web-user" }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const chunks = buf.split("\n\n");
      buf = chunks.pop();
      for (const chunk of chunks) {
        const line = chunk.trim();
        if (!line.startsWith("data:")) continue;
        try {
          const data = JSON.parse(line.slice(5).trim());
          if (data.delta) rawText += data.delta;
          bubble.innerHTML = renderText(rawText);
          bubble.classList.toggle("typing", !data.done);
          chatBox.scrollTop = chatBox.scrollHeight;
        } catch (e) { /* skip */ }
      }
    }
  } catch (e) {
    bubble.textContent = "Connection error.";
    bubble.classList.remove("typing");
  }
  busy = false;
  sendBtn.disabled = false;
  input.focus();
}

function autoResize() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 140) + "px";
}

// ---------- 图片上传 ----------

fileInput.addEventListener("change", () => {
  for (const f of fileInput.files) {
    if (!f.type.startsWith("image/")) continue;
    pendingImages.push(f);
    const reader = new FileReader();
    reader.onload = (e) => {
      const wrap = document.createElement("div");
      wrap.className = "preview-item";
      const img = document.createElement("img");
      img.src = e.target.result;
      const del = document.createElement("button");
      del.className = "remove-btn"; del.textContent = "x";
      del.onclick = () => {
        pendingImages = pendingImages.filter(x => x !== f);
        wrap.remove();
      };
      wrap.append(img, del);
      previewBar.appendChild(wrap);
    };
    reader.readAsDataURL(f);
  }
  fileInput.value = "";
});

sendBtn.addEventListener("click", send);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
});
input.addEventListener("input", autoResize);

// 健康检查
async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    if (res.ok) {
      statusDot.className = "status-dot ok";
      statusText.textContent = "Online";
    } else throw new Error();
  } catch (e) {
    statusDot.className = "status-dot err";
    statusText.textContent = "Offline";
  }
}
checkHealth();
setInterval(checkHealth, 15000);
