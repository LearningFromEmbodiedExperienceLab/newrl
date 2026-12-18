export function setupTraining() {
  const field = name => document.getElementById("training-" + name);
  const auto = field("auto"), load = field("load"), request = field("request");
  let version = 0;
  let timer;
  async function update(action, body = {}) {
    clearTimeout(timer);
    const current = ++version;
    try {
      const response = await fetch(action ? "/training/" + action : "/training.json", action ? {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
      } : {cache: "no-store"});
      const state = await response.json();
      if (current !== version) return;
      if (!response.ok) throw new Error(state.error || "Monitor unavailable");
      for (const key of ["run", "loaded", "latest"]) field(key).textContent = state[key];
      field("age").textContent = state.age + " s ago";
      auto.checked = state.auto;
      load.disabled = state.loaded >= state.latest;
      request.disabled = !state.enabled || state.pending;
      field("status").textContent = state.message || (!state.enabled ? "Watching saved checkpoints" :
        state.pending ? "Waiting for trainer…" : "");
      document.getElementById("training").hidden = false;
    } catch (error) {
      if (current === version) field("status").textContent = error.message;
    } finally {
      if (current === version) timer = setTimeout(update, 2000);
    }
  }
  auto.onchange = () => update("auto", {enabled: auto.checked});
  load.onclick = () => update("load");
  request.onclick = () => update("request");
  update();
}
