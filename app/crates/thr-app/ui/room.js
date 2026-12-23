// Making room for other programs: what happened, why, and how to change it.
let shown = ""; // the state on screen, so nothing is redrawn while you are clicking

function drawRoom({ away, note }) {
  $("away").hidden = !away;
  if (away) {
    $("away-why").textContent = away.coming_back
      ? `${away.because} is quiet again, so ${away.model.name} is loading.`
      : `${away.because} needs the room, so ${away.model.name} was unloaded. Your chat is still here. The model comes back once ${away.because} is quiet.`;
    $("never").textContent = `Never for ${away.because}`;
  }
  $("note").textContent = !note ? "" : note.call === "pause"
    ? `${note.name} is working hard and memory is short. The model makes room once this chat rests for a minute.`
    : `${note.name} is working hard. The model stays loaded.`;
}

$("back").onclick = () => load(away.model.path);
$("never").onclick = async () => {
  await call("choose", { key: away.key, choice: "never" });
  load(away.model.path);
};
$("make-room").onchange = (e) => call("make_room", { on: e.target.checked });

function drawPrograms(rows) {
  $("none").hidden = rows.length > 0;
  $("programs").replaceChildren(...rows.map((r) => {
    const li = el("li", "");
    const about = el("div", "");
    const facts = r.load == null
      ? ["not open"]
      : [`${r.priority} priority`, `load about ${Math.round(r.load)}%`, ...(r.vram ? [gb(r.vram) + " of graphics memory"] : [])];
    about.append(el("strong", r.name), el("p", facts.join(", "), "small"));
    const pick = document.createElement("select");
    pick.setAttribute("aria-label", `Make room for ${r.name}?`);
    for (const [value, text] of [["", "Decide by itself"], ["always", "Always make room"], ["never", "Never"]]) {
      pick.append(Object.assign(el("option", text), { value, selected: (r.choice ?? "") === value }));
    }
    pick.onchange = () => call("choose", { key: r.key, choice: pick.value || null });
    li.append(about, pick);
    return li;
  }));
}

setInterval(async () => {
  if (!$("pc").hidden && !$("programs").contains(document.activeElement)) drawPrograms(await call("programs"));
  if (working === "loading") return;
  const s = await call("status", { typing: document.hasFocus() && !!$("text").value });
  $("make-room").checked = s.make_room;
  const now = JSON.stringify([s.loaded, s.away, s.note]);
  if (now === shown || working) return; // an answer that is coming in reports its own end
  shown = now;
  loaded = s.loaded;
  away = s.away;
  drawRoom(s);
  draw();
}, 1000);
