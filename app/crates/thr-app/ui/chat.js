let messages = []; // what the model is sent: { role, content }
let loaded = null; // { name, path, dial, context, vram, bytes } or null
let away = null; // { model, key, because, coming_back } when we made room for another program
let working = null; // "loading", "answering" or null

// Shows only what can be used right now.
function draw() {
  $("pick").hidden = !!loaded || !!away || !$("engine").hidden;
  $("now").hidden = !loaded;
  $("write").hidden = !loaded;
  $("new").hidden = !messages.length;
  $("new").disabled = working === "answering";
  $("model").disabled = working === "loading";
  $("load").textContent = working === "loading" ? "Stop loading" : "Load";
  $("send").textContent = working === "answering" ? "Stop" : "Send";
  if (loaded) {
    const size = loaded.vram ? `, uses ${gb(loaded.vram)} of graphics memory (measured)` : "";
    $("loaded").textContent = `${loaded.name}, loaded at ${loaded.dial}${size}`;
    $("reload").hidden = loaded.dial === dial() || working === "answering";
  }
}

function offerModels() {
  const before = $("model").value;
  const ready = report.models.filter((m) => m.need);
  $("model").replaceChildren(...ready.map((m) => Object.assign(el("option", `${m.name}: ${m.label}`), { value: m.path })));
  if (ready.some((m) => m.path === before)) $("model").value = before;
  $("load").disabled = !ready.length;
  explain();
  draw();
}

function explain() {
  const m = report?.models.find((m) => m.path === $("model").value);
  $("why").textContent = m ? m.why + "." : "No models found yet. Add their folder on the Models page.";
}
$("model").onchange = explain;

async function refresh() {
  const s = await call("status");
  loaded = s.loaded;
  away = s.away;
  $("engine").hidden = !!s.engine;
  draw();
  return s;
}

$("engine").onsubmit = async (e) => {
  e.preventDefault();
  $("trouble").textContent = "";
  try {
    // Windows' "Copy as path" adds quotes.
    await call("set_engine", { folder: $("engine-folder").value.trim().replace(/^"|"$/g, "") });
    await refresh();
    look();
  } catch (e) {
    $("trouble").textContent = String(e);
  }
};

async function load(path) {
  working = "loading";
  loaded = away = null;
  drawRoom({});
  $("trouble").textContent = "";
  $("state").textContent = "Loading. A big model can take a minute or more.";
  draw();
  try {
    loaded = await call("load", { path, dial: dial() });
  } catch (e) {
    if (String(e) !== "Stopped") $("trouble").textContent = String(e);
  }
  working = null;
  $("state").textContent = "";
  draw();
  if (loaded) $("text").focus();
}
$("pick").onsubmit = (e) => {
  e.preventDefault();
  working === "loading" ? call("stop") : load($("model").value);
};
$("reload").onclick = () => load(loaded.path);
$("unload").onclick = async () => {
  await call("unload");
  await refresh();
};
$("new").onclick = () => {
  messages = [];
  $("log").replaceChildren();
  $("trouble").textContent = $("state").textContent = "";
  draw();
  $("text").focus();
};

$("text").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!working) send();
  }
};
$("write").onsubmit = (e) => {
  e.preventDefault();
  working === "answering" ? call("stop") : send();
};

async function send() {
  const text = $("text").value.trim();
  if (!text) return;
  $("text").value = "";
  $("trouble").textContent = "";
  const mine = bubble("You", "you");
  mine.words.append(el("div", text, "words"));
  const theirs = bubble(loaded.name, "ai");
  messages.push({ role: "user", content: text });
  working = "answering";
  draw();
  scroll();

  let answer = "", thinking = "", waiting = false, speed = "", note = "";
  const paint = () => {
    waiting = false;
    const low = atBottom();
    if (thinking) theirs.think(thinking, !answer);
    theirs.words.replaceChildren(...format(answer));
    if (low) scroll();
  };
  const pieces = new window.__TAURI__.core.Channel();
  pieces.onmessage = ({ kind, value }) => {
    if (kind === "reading") $("state").textContent = `Reading the chat: ${value[0]} of ${value[1]} tokens`;
    if (kind === "thinking") thinking += value;
    if (kind === "text") answer += value;
    if (kind === "thinking" || kind === "text") $("state").textContent = kind === "text" ? "Writing..." : "Thinking...";
    if (kind === "cutShort") note = " The answer was cut short: this chat has filled the model's memory. Start a new chat.";
    if (kind === "speed") speed = `${value[0]} tokens at ${value[1].toFixed(1)} tokens a second (measured).`;
    if (!waiting) {
      waiting = true;
      requestAnimationFrame(paint);
    }
  };
  try {
    const finished = await call("send", { messages, pieces });
    if (!finished) note = "Stopped. The part above stays in the chat.";
    if (!finished && (await call("status")).away) note = "Stopped to make room. The part above stays in the chat.";
    $("state").textContent = speed + note;
  } catch (e) {
    $("trouble").textContent = String(e);
    $("state").textContent = "";
  }
  paint();
  if (answer) {
    messages.push({ role: "assistant", content: answer });
  } else {
    // Nothing came back, so the question goes back in the box instead of staying unanswered.
    messages.pop();
    mine.box.remove();
    theirs.box.remove();
    if (!$("text").value) $("text").value = text;
  }
  working = null;
  await refresh(); // the engine may have ended
  if (loaded) $("text").focus();
}

function bubble(who, cls) {
  const box = el("article", "", cls);
  const words = el("div", "");
  box.append(el("h3", who), words);
  $("log").append(box);
  let more = null;
  return {
    box,
    words,
    think(text, open) {
      if (!more) {
        more = document.createElement("details");
        more.append(el("summary", "Thinking"), el("p", ""));
        more.open = true;
        words.before(more);
      }
      more.lastChild.textContent = text;
      if (!open && !more.dataset.closed) {
        more.open = false; // closes once, when the answer starts. After that it is up to the reader
        more.dataset.closed = "yes";
      }
    },
  };
}

const atBottom = () => $("log").scrollHeight - $("log").scrollTop - $("log").clientHeight < 60;
function scroll() {
  $("log").scrollTop = $("log").scrollHeight;
}

// A small part of Markdown: code blocks, `code` and **bold**. Everything goes in as text, never HTML.
function format(text) {
  const out = [];
  let code = null, lang = "", fence = "", plain = [];
  const flush = () => {
    const t = plain.join("\n").replace(/^\n+|\n+$/g, "");
    if (t) {
      const div = el("div", "", "words");
      for (const part of t.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/)) {
        if (/^`[^`]+`$/.test(part)) div.append(el("code", part.slice(1, -1)));
        else if (/^\*\*[^*]+\*\*$/.test(part)) div.append(el("strong", part.slice(2, -2)));
        else div.append(part);
      }
      out.push(div);
    }
    plain = [];
  };
  const block = () => out.push(codeBlock(code.join("\n"), lang));
  for (const line of text.split("\n")) {
    const mark = line.match(/^\s*(`{3,})\s*([\w+#.-]*)/);
    if (code) {
      if (mark && mark[1].length >= fence.length && !mark[2]) {
        block();
        code = null;
      } else code.push(line);
    } else if (mark) {
      flush();
      [code, fence, lang] = [[], mark[1], mark[2]];
    } else plain.push(line);
  }
  code ? block() : flush(); // an unfinished block shows while it is being written
  return out;
}

function codeBlock(text, lang) {
  const pre = document.createElement("pre");
  const bar = el("div", "");
  const copy = Object.assign(el("button", "Copy"), { type: "button" });
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(text);
      copy.textContent = "Copied";
    } catch {
      getSelection().selectAllChildren(pre.lastChild);
      copy.textContent = "Selected: press Ctrl and C";
    }
    setTimeout(() => (copy.textContent = "Copy"), 2500);
  };
  bar.append(el("span", lang || "code"), copy);
  pre.append(bar, el("code", text));
  return pre;
}

document.addEventListener("change", (e) => e.target.name === "dial" && draw());

refresh().then((s) => {
  folder = s.folder;
  $("folder").value = folder ?? "";
  look();
});
