// Mirrors the state shuttle sends and posts back what is tapped. Everything
// shown goes in as text, never as HTML: models and files can contain markup.
"use strict";

const $ = (id) => document.getElementById(id);
const log = $("log"), input = $("input"), statusLine = $("status");
// Tells this page's drafts from other pages'.
const page = [...crypto.getRandomValues(new Uint8Array(16))].map((b) => b.toString(16).padStart(2, "0")).join("");
const keep = (key, value) => { try { localStorage.setItem(key, value); } catch { /* private browsing */ } };
const kept = (key) => { try { return localStorage.getItem(key); } catch { return null; } };

let entries = [], nodes = [], connected = false;
let meta = { busy: false, status: "", model: "", session: "", sessions: [], models: [], servers: [], aliases: {}, queue: [] };
let photos = [];
// While unlocked: the token, when it runs out, and the timer.
let unlocked = null;

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function button(text, cls, act) {
  const node = el("button", cls, text);
  node.type = "button";
  node.onclick = act;
  return node;
}

async function copyText(text, node) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    // Over plain http there is no clipboard, but this still works.
    const box = el("textarea");
    box.value = text;
    (document.querySelector("dialog[open]") ?? document.body).append(box);
    box.select();
    document.execCommand("copy");
    box.remove();
  }
  const label = node.textContent;
  node.textContent = "Copied";
  setTimeout(() => { node.textContent = label; }, 1200);
}

// ---- Showing entries

const render = {
  user(e) {
    const node = el("div", "user");
    if (e.text) node.append(el("div", "text", e.text));
    for (const id of e.images) {
      const img = el("img");
      img.src = `/image/${id}`;
      img.alt = "attached";
      node.append(img);
    }
    const actions = el("div", "actions");
    actions.append(button("Copy", "small", (ev) => copyText(e.text, ev.target)));
    if (e.n !== null) {
      actions.append(
        button("Edit", "small", () => rewind(e, "edit")),
        button("Retry", "small", () => rewind(e, { retry: null })),
        button("Retry with…", "small", () => pickModel((name) => rewind(e, { retry: name }))),
        button("Branch", "small", () => rewind(e, "branch")),
      );
    }
    node.append(actions);
    return node;
  },

  reply(e) {
    const node = el("div", "reply");
    const details = el("details");
    details.hidden = !e.thinking;
    details.append(el("summary", "", "Thinking"), el("div", "dim text thinking", e.thinking));
    const body = el("div", "body");
    body.append(...Markdown.blocks(e.text));
    node.append(details, body);
    if (!e.live && e.text.trim()) {
      const actions = el("div", "actions");
      actions.append(
        button("Copy", "small", (ev) => copyText(e.text, ev.target)),
        button("Quote", "small", () => quote(e.text)),
      );
      if (window.speechSynthesis) actions.append(button("Read aloud", "small", () => speak(e.text)));
      node.append(actions);
    }
    return node;
  },

  tool(e) {
    const asking = e.ask !== null;
    const node = el("div", asking ? "tool ask" : "tool");
    const answer = e.allowed === null ? "" : e.auto ? " · ran without asking" : e.allowed ? " · approved" : " · not approved";
    const detail = [el("pre", "", e.args)];
    if (e.preview) detail.push(diff(e.preview));
    if (asking) {
      node.append(el("div", "name", `Allow ${e.name}?`), ...detail);
      const buttons = el("div", "buttons");
      const decide = (allow) => async () => {
        for (const b of buttons.children) b.disabled = true;
        if (!await post("/approve", { id: e.ask, allow })) for (const b of buttons.children) b.disabled = false;
      };
      buttons.append(button("Deny", "", decide(false)), button("Approve", "allow", decide(true)));
      node.append(buttons);
    } else {
      const details = el("details");
      details.append(el("summary", "", e.name + answer), ...detail);
      node.append(details);
    }
    if (e.failed) node.append(el("div", "error text", e.failed));
    return node;
  },

  output(e) {
    const node = el("div", "output");
    for (const [tone, text] of e.lines) node.append(el("div", tone, text));
    return node;
  },
};

function diff(text) {
  const pre = el("pre");
  for (const line of text.split("\n")) {
    const cls = line.startsWith("+") ? "add" : line.startsWith("-") ? "del" : "";
    pre.append(el("div", cls, line || " "));
  }
  return pre;
}

function show(i) {
  const node = render[entries[i].kind](entries[i]);
  node.classList.add("entry");
  if (nodes[i]) {
    // Leave open what was opened.
    const open = nodes[i].querySelector("details")?.open;
    if (open && node.querySelector("details")) node.querySelector("details").open = true;
    nodes[i].replaceWith(node);
  } else log.append(node);
  nodes[i] = node;
}

// Follow the end, unless the reader has scrolled up.
function following(change) {
  const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
  change();
  if (atEnd) log.scrollTop = log.scrollHeight;
}

// A reply is drawn again as it grows, but not for every word.
let redraw = null;
function drawSoon(i) {
  redraw ??= setTimeout(() => {
    redraw = null;
    if (entries[i]?.live && nodes[i]) following(() => nodes[i].querySelector(".body").replaceChildren(...Markdown.blocks(entries[i].text)));
  }, 80);
}

// ---- What shuttle sends

function receive(m) {
  if (m.type === "all") {
    clearTimeout(redraw);
    redraw = null;
    entries = m.entries;
    nodes = [];
    log.replaceChildren();
    entries.forEach((_, i) => show(i));
    log.scrollTop = log.scrollHeight;
    showMeta(m.meta);
  } else if (m.type === "meta") {
    showMeta(m.meta);
  } else if (m.type === "status") {
    meta.status = m.text;
    showStatus();
    showModelsBusy();
  } else if (m.type === "entry") {
    const ended = entries[m.i]?.live && !m.entry.live;
    following(() => { entries[m.i] = m.entry; show(m.i); });
    // It would be hidden behind the list.
    const wrong = m.entry.kind === "output" && m.entry.lines.filter(([tone]) => tone === "error").map(([, text]) => text).join("\n");
    if (wrong && $("models").open) modelsProblem(wrong);
    if (m.entry.kind === "output" && m.entry.lines[0]?.[1].startsWith("pulled ")) downloaded();
    if (ended && m.entry.text && kept("auto-read") === "on" && !document.hidden) speak(m.entry.text);
    showStatus();
  } else if (m.type === "append") {
    entries[m.i][m.field] += m.text;
    if (m.field === "text") drawSoon(m.i);
    else following(() => {
      const thinking = nodes[m.i].querySelector(".thinking");
      thinking.append(m.text);
      thinking.parentElement.hidden = false;
    });
  } else if (m.type === "draft" && m.page === page) {
    input.value = m.text;
    photos = m.images;
    showPhotos();
    fit();
    input.focus();
  }
}

const label = (model) => meta.aliases[model] ?? model;

function showMeta(next) {
  meta = next;
  $("session").textContent = meta.session;
  $("model").textContent = label(meta.model);
  document.title = `${meta.session} · shuttle`;
  $("queue").replaceChildren(...meta.queue.map((q) => {
    const row = el("div", "queued");
    row.append(
      el("span", "", `⏳ ${q.text || "image"}`),
      button("Edit", "small", () => unqueue(q.id, true)),
      button("Remove", "small", () => unqueue(q.id, false)),
    );
    return row;
  }));
  if ($("sessions").open) listSessions();
  if ($("models").open) {
    listModels();
    showModelsBusy();
  }
  $("open-servers").hidden = !meta.servers.length;
  if ($("servers").open) listServers();
  showStatus();
}

function showStatus(problem) {
  $("stop").hidden = !(connected && meta.busy);
  $("send").disabled = !connected;
  $("send").textContent = meta.busy ? "Queue" : "Send";
  statusLine.classList.toggle("bad", !!problem);
  const asking = entries.some((e) => e.kind === "tool" && e.ask !== null);
  statusLine.textContent = problem
    || (!connected ? "connecting…" : asking ? "waiting for your approval" : meta.busy ? meta.status || "working" : "");
}

function connect() {
  const source = new EventSource("/events");
  source.onmessage = (e) => {
    const back = !connected;
    connected = true;
    receive(JSON.parse(e.data));
    if (back) showStatus();
  };
  source.onerror = () => {
    connected = false;
    showStatus();
    // It retries by itself, except after being refused.
    if (source.readyState === EventSource.CLOSED) {
      showStatus("can't connect; is shuttle serve still running?");
      setTimeout(connect, 5000);
    }
  };
}

// ---- Sending

// Post something. Gives the answer, or null after passing why it failed to
// `problem`.
async function ask(path, body, problem = showStatus) {
  const headers = { "content-type": "application/json", "x-shuttle": "1", "x-page": page };
  if (unlocked) headers["x-unlock"] = unlocked.token;
  let res;
  try {
    res = await fetch(path, { method: "POST", headers, body: JSON.stringify(body ?? {}) });
  } catch {
    problem("couldn't reach shuttle");
    return null;
  }
  if (!res.ok) {
    problem(await res.text());
    // Locked at the other end, whatever this page thinks.
    if (res.status === 423 && headers["x-unlock"] === unlocked?.token) lock();
    return null;
  }
  return res.headers.get("content-type")?.includes("json") ? res.json() : {};
}
const post = async (path, body, problem) => await ask(path, body, problem) !== null;
const quietly = (text) => post("/send", { text, quiet: true });

function rewind(e, how) {
  const last = !entries.some((other) => other.kind === "user" && other.n > e.n);
  if (how !== "branch" && !last && !confirm("This drops everything after that message. Go on?")) return;
  post("/rewind", { n: e.n, expect: e.text, how });
}

async function unqueue(id, edit) {
  const back = await ask("/unqueue", { id });
  if (!back || !edit) return;
  input.value = [back.text, input.value].filter(Boolean).join("\n");
  photos.push(...back.images);
  showPhotos();
  fit();
}

function quote(text) {
  const picked = String(getSelection()).trim();
  const quoted = (picked || text.trim()).split("\n").map((l) => `> ${l}`).join("\n");
  input.value = `${quoted}\n\n${input.value}`;
  fit();
  input.focus();
}

function fit() {
  input.style.height = "auto";
  input.style.height = input.scrollHeight + 2 + "px";
}

$("form").onsubmit = async (e) => {
  e.preventDefault();
  const text = input.value, images = photos;
  if (!connected || !(text.trim() || images.length)) return;
  input.value = "";
  photos = [];
  showPhotos();
  fit();
  log.scrollTop = log.scrollHeight;
  // Give it back if it didn't get there.
  if (!await post("/send", { text, images }) && !input.value) {
    input.value = text;
    photos = images;
    showPhotos();
    fit();
  }
};
input.oninput = fit;
input.onkeydown = (e) => {
  // On a phone's keyboard Enter is the only way to start a new line.
  const touch = matchMedia("(pointer: coarse)").matches;
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && !touch) {
    e.preventDefault();
    $("form").requestSubmit();
  }
};
$("stop").onclick = () => post("/stop");

// ---- Photos

function showPhotos() {
  $("photos").replaceChildren(...photos.map((b64, i) => {
    const node = button("", "", () => { photos.splice(i, 1); showPhotos(); });
    node.setAttribute("aria-label", "Remove photo");
    const img = el("img");
    img.src = `data:image/${b64.startsWith("/9j/") ? "jpeg" : "png"};base64,${b64}`;
    img.alt = "";
    node.append(img);
    return node;
  }));
}

// Shrunk as the window does, since models scale them down anyway. Drawing it
// afresh also leaves behind where and when it was taken.
async function addPhoto(file) {
  const picture = await createImageBitmap(file);
  const scale = Math.min(1, 1568 / Math.max(picture.width, picture.height));
  const canvas = el("canvas");
  canvas.width = Math.round(picture.width * scale);
  canvas.height = Math.round(picture.height * scale);
  const pen = canvas.getContext("2d");
  pen.fillStyle = "#fff";
  pen.fillRect(0, 0, canvas.width, canvas.height);
  pen.drawImage(picture, 0, 0, canvas.width, canvas.height);
  photos.push(canvas.toDataURL("image/jpeg", 0.88).split(",")[1]);
}

async function addPhotos(files) {
  for (const file of files) {
    try {
      await addPhoto(file);
    } catch {
      showStatus(`couldn't read ${file.name}`);
    }
  }
  showPhotos();
  const model = meta.models.find((m) => m.name === meta.model);
  if (photos.length && model && !model.vision) showStatus(`${label(meta.model)} can't read images; pick a model that can`);
}

$("attach").onclick = () => $("files").click();
$("files").onchange = async (e) => {
  await addPhotos([...e.target.files]);
  e.target.value = "";
};
input.onpaste = (e) => {
  const files = [...e.clipboardData.files].filter((f) => f.type.startsWith("image/"));
  if (files.length) {
    e.preventDefault();
    addPhotos(files);
  }
};

// ---- Reading aloud, with the device's own voices

function speak(text) {
  const speech = window.speechSynthesis;
  if (!speech) return;
  const stopping = speech.speaking;
  speech.cancel();
  // A second tap stops it.
  if (stopping && speak.text === text) return;
  speak.text = text;
  // In short pieces: some browsers cut long ones off.
  for (const line of Markdown.spoken(text)) {
    for (const piece of line.match(/[^.!?]+[.!?]*\s*|[.!?]+/g) ?? []) speech.speak(new SpeechSynthesisUtterance(piece));
  }
}

// ---- Drawers

for (const dialog of document.querySelectorAll("dialog")) {
  dialog.querySelector(".close").onclick = () => dialog.close();
  dialog.addEventListener("click", (e) => { if (e.target === dialog) dialog.close(); });
}

function item(on, text, about, pick) {
  const row = el("div", on ? "item on" : "item");
  const main = button("", "pick", pick);
  main.append(text);
  if (about) main.append(el("div", "", about));
  row.append(main);
  return row;
}

function listSessions() {
  const all = meta.sessions.some(([name]) => name === meta.session) ? meta.sessions : [[meta.session, "new"], ...meta.sessions];
  $("session-list").replaceChildren(...all.map(([name, when]) => {
    const row = item(name === meta.session, name, when, () => openSession(name));
    row.append(button("Rename", "small", () => {
      const next = prompt("New name (no spaces)", name)?.trim();
      if (next && next !== name) quietly(`/rename ${name} ${next}`);
    }));
    if (name !== meta.session) {
      row.append(button("Delete", "small", () => needing(() => {
        if (confirm(`Delete the session "${name}"? This can't be undone.`)) quietly(`/forget ${name}`);
      })));
    }
    return row;
  }));
}

async function openSession(name) {
  $("sessions").close();
  if (name !== meta.session) await quietly(`/session ${name}`);
}

$("open-sessions").onclick = () => { listSessions(); $("sessions").showModal(); };
$("new-session").onsubmit = (e) => {
  e.preventDefault();
  const name = $("new-name").value.trim().replace(/\s+/g, "-");
  if (!name) return;
  $("new-name").value = "";
  openSession(name);
};

// What choosing a model does: switch to it, unless retrying a message.
let picked = null;
// The model whose details are open, with its short name as typed so far.
let managing = null;
const modelsProblem = (why) => { $("models-problem").textContent = why; };
const manage = (text) => {
  modelsProblem("");
  return post("/send", { text, quiet: true }, modelsProblem);
};

function pickModel(act) {
  picked = act;
  managing = null;
  modelsProblem("");
  $("models-title").textContent = act ? "Retry with" : "Models";
  $("pull").hidden = !!act;
  listModels();
  showModelsBusy();
  $("models").showModal();
  if (!meta.busy) post("/models", {}, () => {});
}

// A download runs behind the list, so say how it's going there too.
function showModelsBusy() {
  $("models-busy").hidden = !(connected && meta.busy && meta.status);
  $("models-status").textContent = meta.status;
}

function listModels() {
  // The list is drawn afresh whenever anything changes, even mid-word.
  const typing = document.activeElement?.id === "alias" ? document.activeElement.selectionStart : null;
  const rows = meta.models.flatMap((m) => {
    const about = [label(m.name) === m.name ? "" : m.name, m.size, m.can].filter(Boolean).join(" · ");
    const row = item(m.name === meta.model, label(m.name), about, () => {
      $("models").close();
      if (picked) picked(m.name);
      else if (m.name !== meta.model) quietly(`/model ${m.name}`);
    });
    if (picked) return [row];
    const open = managing?.name === m.name;
    const more = button("⋯", "bare", () => {
      managing = open ? null : { name: m.name, alias: meta.aliases[m.name] ?? "" };
      listModels();
    });
    more.ariaLabel = `Manage ${label(m.name)}`;
    more.ariaExpanded = open;
    row.append(more);
    return open ? [row, modelDetails(m)] : [row];
  });
  $("model-list").replaceChildren(...(rows.length ? rows : [el("p", "dim", "No models found. Is the model server running?")]));
  if (typing !== null && $("alias")) {
    $("alias").focus();
    $("alias").setSelectionRange(typing, typing);
  }
}

function modelDetails(m) {
  const box = el("div", "details");
  const facts = [["Family", m.family], ["Parameters", m.size], ["Quantization", m.quant], ["Longest context", m.context?.toLocaleString()], ["Can use", m.can]];
  const list = el("dl");
  for (const [name, value] of facts) if (value) list.append(el("dt", "", name), el("dd", "", value));

  const form = el("form", "row"), alias = el("input"), save = el("button", "", "Save");
  alias.id = "alias";
  alias.placeholder = "Short name";
  alias.ariaLabel = `Short name for ${m.name}`;
  alias.autocapitalize = "off";
  alias.autocomplete = "off";
  alias.spellcheck = false;
  alias.value = managing.alias;
  alias.oninput = () => { managing.alias = alias.value; };
  form.append(alias, save);
  form.onsubmit = (e) => {
    e.preventDefault();
    const old = meta.aliases[m.name] ?? "", next = alias.value.trim().replace(/\s+/g, "-");
    // Left empty, the model goes back to its own name.
    if (next !== old) needing(() => manage(next ? `/alias ${m.name} ${next}` : `/unalias ${old}`));
  };
  box.append(list, form);

  if (m.name === meta.model) {
    box.append(el("p", "dim", "In use. Switch to another model to remove this one."));
  } else {
    box.append(button("Remove from disk", "remove", () => needing(() => {
      if (confirm(`Delete ${m.name} from the computer's disk?`)) manage(`/remove ${m.name}`);
    })));
  }
  return box;
}

$("open-models").onclick = () => pickModel(null);
$("models-stop").onclick = () => post("/stop", {}, modelsProblem);
$("pull-name").oninput = () => {
  $("pull-options").hidden = !/^\s*(https:\/\/)?(hf\.co|huggingface\.co)\//i.test($("pull-name").value);
};
function downloaded() {
  $("pull").reset();
  $("pull-options").hidden = true;
}
$("pull").onsubmit = (e) => {
  e.preventDefault();
  let what = $("pull-name").value.trim();
  if (!what) return;
  if (!$("pull-options").hidden) {
    const quant = $("pull-quant").value.trim();
    if (quant) what += ` --quant ${quant}`;
    if ($("pull-gguf").checked) what += " --format gguf";
  }
  needing(async () => {
    modelsProblem("");
    // What was typed stays until it has downloaded, in case it needs a change.
    await post("/send", { text: `/pull ${what}` }, modelsProblem);
  });
};

// Local servers, such as ComfyUI.
const local = ["localhost", "127.0.0.1"].includes(location.hostname);
const serversProblem = (why) => { $("servers-problem").textContent = why; };

function listServers() {
  $("server-list").replaceChildren(...meta.servers.map((s) => {
    const row = el("div", "item"), about = el("div", "pick", s.name);
    const link = local ? s.here : s.away;
    const only = s.status === "running" && !link ? " · opens only on the computer" : "";
    about.append(el("div", s.status === "exited" ? "error" : "", s.status + only));
    row.append(about);
    if (link) {
      const open = el("a", "small", "Open");
      open.href = link;
      open.target = "_blank";
      open.rel = "noopener noreferrer";
      row.append(open);
    }
    const act = (text, action, sure) => row.append(button(text, "small", () => needing(async () => {
      if (sure && !confirm(sure)) return;
      serversProblem("");
      // A log goes in the transcript; the rest show here.
      const reading = action === "log";
      const sent = await post("/send", { text: `/servers ${action} ${s.name}`, quiet: !reading }, serversProblem);
      if (sent && reading) $("servers").close();
    })));
    if (s.ours) act("Stop", "stop", `Stop ${s.name}? Anything it is working on is lost.`);
    if (s.status === "stopped" || s.status === "exited") act("Start", "start");
    if (s.ours || s.status === "exited") act("Log", "log");
    return row;
  }));
}

const askServers = () => { if (!meta.busy) post("/servers", {}, () => {}); };
$("open-servers").onclick = () => {
  serversProblem("");
  listServers();
  $("servers").showModal();
  askServers();
};
// Notice when one that is starting is ready.
setInterval(() => {
  if ($("servers").open && !document.hidden && meta.servers.some((s) => s.status === "starting")) askServers();
}, 2000);

// ---- Unlocking

const bytes = (b64) => Uint8Array.from(atob(b64.replaceAll("-", "+").replaceAll("_", "/")), (c) => c.charCodeAt(0));
const b64 = (buffer) => btoa(String.fromCharCode(...new Uint8Array(buffer))).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
const problem = (why) => { $("unlock-problem").textContent = why; };

// Do something that needs the page unlocked, unlocking it first if need be.
let pending = null;
function needing(act) {
  if (unlocked) return act();
  pending = act;
  startUnlock();
}

async function startUnlock() {
  const adding = (text, possible = true) => {
    $("unlock-text").textContent = text;
    $("get-code").hidden = $("add-passkey").hidden = !possible;
    if (!$("unlock").open) $("unlock").showModal();
  };
  problem("");
  if (!window.isSecureContext || !window.PublicKeyCredential) {
    return adding("Passkeys need this page opened over https. Turn on HTTPS certificates for your tailnet, then start shuttle serve again: it prints the new address and the command for it.", false);
  }
  const begun = await ask("/passkey/begin");
  if (!begun) return;
  if (!begun.ids.length) {
    return adding("Add a passkey for this device first. shuttle shows a code in the terminal it was started from; type it here, and your device will check it's you.");
  }
  try {
    const got = await navigator.credentials.get({ publicKey: {
      challenge: bytes(begun.challenge),
      rpId: begun.host,
      allowCredentials: begun.ids.map((id) => ({ type: "public-key", id: bytes(id) })),
      userVerification: "required",
    } });
    const r = got.response;
    const answer = { id: b64(got.rawId), client: b64(r.clientDataJSON), auth: b64(r.authenticatorData), signature: b64(r.signature) };
    const opened = await ask("/unlock", answer, (why) => adding(why));
    if (opened) nowUnlocked(opened);
  } catch {
    // Cancelled, or this device has none of them.
    adding("That didn't unlock it. Close this and try again, or if this device has no passkey yet, add one with a code from the computer.");
  }
}

function nowUnlocked({ token, seconds }) {
  if (unlocked) clearInterval(unlocked.timer);
  const until = Date.now() + seconds * 1000;
  let ticks = 0;
  const tick = () => {
    const left = Math.max(0, Math.ceil((until - Date.now()) / 1000));
    if (!left) return lock();
    $("left").textContent = `${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}`;
    // shuttle locks it if it stops hearing from this page.
    if (ticks++ % 5 === 0) post("/here", {}, () => {});
  };
  unlocked = { token, timer: setInterval(tick, 1000) };
  $("unlock").close();
  showLock();
  tick();
  const act = pending;
  pending = null;
  act?.();
}

function lock() {
  if (!unlocked) return;
  clearInterval(unlocked.timer);
  // keepalive gets it sent even as the page goes away.
  const headers = { "content-type": "application/json", "x-shuttle": "1", "x-unlock": unlocked.token };
  fetch("/lock", { method: "POST", headers, body: "{}", keepalive: true }).catch(() => {});
  unlocked = null;
  showLock();
}

function showLock() {
  $("auto").checked = false;
  $("unlocked").classList.remove("auto");
  $("unlocked").hidden = !unlocked;
  $("padlock").textContent = unlocked ? "🔓" : "🔒";
  $("padlock").setAttribute("aria-label", unlocked ? "Lock" : "Unlock");
  $("settings-locked").hidden = !!unlocked;
  $("settings-open").hidden = !unlocked;
  if (!unlocked) for (const id of ["common", "others"]) $(id).replaceChildren();
}

$("padlock").onclick = () => {
  pending = null;
  if (unlocked) lock();
  else startUnlock();
};
$("auto").onchange = async (e) => {
  const on = e.target.checked;
  const done = await post("/auto", { on });
  if (!done) e.target.checked = false;
  $("unlocked").classList.toggle("auto", done && on);
};
// Hidden when the screen locks, and when another app comes to the front.
document.addEventListener("visibilitychange", () => { if (document.hidden) lock(); });
addEventListener("pagehide", lock);

$("get-code").onclick = async () => {
  problem("");
  if (await post("/passkey/code", {}, problem)) $("code").focus();
};
$("add-passkey").onsubmit = async (e) => {
  e.preventDefault();
  problem("");
  const begun = await ask("/passkey/begin", {}, problem);
  if (!begun) return;
  try {
    const made = await navigator.credentials.create({ publicKey: {
      challenge: bytes(begun.challenge),
      rp: { id: begun.host, name: "shuttle" },
      user: { id: new TextEncoder().encode("shuttle"), name: "shuttle", displayName: "shuttle" },
      // ES256, which phones and Macs use.
      pubKeyCredParams: [{ type: "public-key", alg: -7 }],
      authenticatorSelection: { userVerification: "required", residentKey: "preferred" },
      excludeCredentials: begun.ids.map((id) => ({ type: "public-key", id: bytes(id) })),
    } });
    const r = made.response;
    const answer = { code: $("code").value, client: b64(r.clientDataJSON), auth: b64(r.getAuthenticatorData()) };
    if (await post("/passkey/add", answer, problem)) {
      $("code").value = "";
      startUnlock();
    }
  } catch (why) {
    problem(why.name === "InvalidStateError" ? "This device has a passkey already. Close this and unlock with it." : "No passkey was made.");
  }
};

// ---- Settings

// Shown first, with plainer names.
const COMMON = {
  system_prompt: "System prompt", think: "Thinking", "options.temperature": "Temperature",
  "options.num_ctx": "Context window (tokens)", context_tokens: "History sent (tokens)",
};
const settingProblem = (why) => { $("settings-problem").textContent = why; };

async function change(key, raw) {
  settingProblem("");
  const next = await ask("/set", raw === undefined ? { key } : { key, raw }, settingProblem);
  if (next) showSettings(next);
}

function showSettings(all) {
  const common = Object.keys(COMMON).map((key) => all.find((s) => s.key === key) ?? { key, value: null, set: false });
  $("common").replaceChildren(...common.map(setting));
  $("others").replaceChildren(...all.filter((s) => !(s.key in COMMON)).map(setting));
}

function setting(s) {
  const node = el("div", "setting"), top = el("div", "label");
  const name = (COMMON[s.key] ?? s.key) + (s.overridden ? " •" : "");
  let field;
  if (typeof s.value === "boolean" && s.key !== "think") {
    field = el("input");
    field.type = "checkbox";
    field.checked = s.value;
    field.onchange = () => change(s.key, String(field.checked));
  } else if (s.key === "think") {
    field = el("select");
    for (const [text, value] of [["Model's default", "null"], ["On", "true"], ["Off", "false"]]) field.append(new Option(text, value));
    field.value = String(s.value);
    field.onchange = () => change(s.key, field.value);
  } else {
    const long = s.key === "system_prompt";
    field = el(long ? "textarea" : "input");
    if (long) field.rows = 5;
    field.value = s.value === null ? "" : typeof s.value === "string" ? s.value : JSON.stringify(s.value);
    field.placeholder = s.secret && s.set ? "set, and not shown; type to replace it" : "default";
    field.autocapitalize = "off";
    const was = field.value;
    field.onchange = () => {
      if (field.value === was || (long && !field.value.trim())) return;
      // Quoted, a string stays one even if it looks like a number.
      const text = typeof s.value === "string" && !long ? JSON.stringify(field.value) : field.value;
      change(s.key, field.value.trim() ? text : "null");
    };
  }
  field.setAttribute("aria-label", name);
  const tick = field.type === "checkbox";
  top.append(el("span", "", name));
  const end = el("span");
  if (s.overridden) end.append(button("Reset", "small", () => change(s.key)));
  if (tick) end.append(field);
  top.append(end);
  node.append(top);
  if (!tick) node.append(field);
  return node;
}

async function openSettings() {
  settingProblem("");
  if (!$("settings").open) $("settings").showModal();
  if (!unlocked) return;
  const all = await ask("/settings", {}, settingProblem);
  if (all) showSettings(all);
}

$("open-settings").onclick = openSettings;
$("settings-unlock").onclick = () => needing(openSettings);
$("add-setting").onsubmit = async (e) => {
  e.preventDefault();
  const key = $("add-key").value.trim(), value = $("add-value").value.trim();
  if (!key || !value) return;
  await change(key, value);
  $("add-key").value = $("add-value").value = "";
};
$("auto-read").checked = kept("auto-read") === "on";
$("auto-read").onchange = (e) => keep("auto-read", e.target.checked ? "on" : "off");
if (!window.speechSynthesis) $("auto-read").parentElement.hidden = true;

connect();
