// File and folder names come from disk, so they only ever go in as text, never as HTML.
const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => Object.assign(document.createElement(tag), { textContent: text, className: cls ?? "" });
const gb = (n) => n > 0 && n < 1e8 ? Math.max(1, Math.round(n / 1e6)) + " MB" : (n / 1e9).toFixed(1) + " GB";
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

const call = (name, args) => window.__TAURI__.core.invoke(name, args);
const dial = () => document.querySelector("[name=dial]:checked").value;

let folder = null;
let asked = 0;
let report = null; // the last answer from "look", also used by the chat page

for (const d of ["low", "medium", "high", "xhigh", "max"]) {
  const label = el("label", "");
  const input = Object.assign(document.createElement("input"), { type: "radio", name: "dial", value: d, checked: d === "high" });
  input.onchange = look;
  label.append(input, d);
  $("dial").append(label);
}

for (const b of document.querySelectorAll("nav button")) {
  b.onclick = () => {
    for (const o of document.querySelectorAll("nav button")) {
      const on = o === b;
      on ? o.setAttribute("aria-current", "page") : o.removeAttribute("aria-current");
      $(o.dataset.page).hidden = !on;
    }
  };
}

$("add").onsubmit = (e) => {
  e.preventDefault();
  folder = $("folder").value.trim() || null;
  look();
};

async function look() {
  const mine = ++asked; // a slow answer must not replace a newer one
  $("summary").textContent = "Looking for models...";
  $("problem").textContent = "";
  try {
    const r = await call("look", { dial: dial(), folder });
    if (mine === asked) show(r);
  } catch (e) {
    if (mine !== asked) return;
    $("summary").textContent = "The list below was not updated.";
    $("problem").textContent = String(e);
  }
}

function show(r) {
  report = r;
  offerModels();
  const apps = [...new Set(r.models.map((m) => m.from))];
  $("summary").textContent = r.models.length
    ? `Found ${plural(r.models.length, "file")} in ${new Intl.ListFormat("en").format(apps)}.`
    : "No models found yet. Add the folder where you keep them.";
  $("list").replaceChildren(...r.models.map((m) => {
    const li = el("li", "");
    const left = el("div", ""), right = el("div", "");
    const facts = m.need
      ? [m.what, gb(m.bytes), m.bits.toFixed(2) + " bits", m.tools ? "can use tools" : "no tool support", "from " + m.from]
      : ["from " + m.from];
    left.append(el("h3", m.name), el("p", facts.join(", "), "small"));
    right.append(el("strong", m.label), el("p", m.why, "small"));
    li.append(left, right);
    return li;
  }));
  $("skipped").hidden = !r.skipped.length;
  $("skipped").querySelector("summary").textContent = `${plural(r.skipped.length, "file")} could not be used`;
  $("skipped").querySelector("ul").replaceChildren(...r.skipped.map((s) => {
    const li = el("li", "");
    li.append(el("strong", s.why), el("p", s.path, "small"));
    return li;
  }));

  const g = r.pc.gpu;
  facts($("facts"), [
    ["Graphics card", g ? `${g.name}, ${gb(g.vram)}, ${g.used == null ? "use unknown" : gb(g.used) + " in use"}` : "None with its own memory was found"],
    ...r.pc.other_gpus.map((n) => ["Also found", n]),
    ["Memory", `${gb(r.pc.ram)}, ${gb(r.pc.ram_free)} free`],
    ["Processor", `${r.pc.cpu}, ${r.pc.cores} cores`],
  ]);
  facts($("places"), r.places.map((p) => [p.app, `${p.path} (${p.there ? "found" : "not there"})`]));
  const card = g ? `${gb(r.limits.vram)} on the graphics card and ` : "";
  $("limits").textContent = `At ${r.dial}, the AI may use ${card}${gb(r.limits.ram)} of RAM.`;
}

function facts(dl, rows) {
  dl.replaceChildren(...rows.flatMap(([k, v]) => [el("dt", k), el("dd", v)]));
}
