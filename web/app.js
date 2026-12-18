(function () {
  "use strict";
  const thread = document.getElementById("thread");
  const form = document.getElementById("ask");
  const input = document.getElementById("q");
  const send = document.getElementById("send");
  const roleButtons = Array.from(document.querySelectorAll("[data-role]"));
  const roleNames = { associate: "Associate", supervisor: "Supervisor", hr: "HR" };
  const badges = { answered: "Verified answer", handoff: "Passed to a person", refused: "Restricted", error: "Couldn't answer" };
  let role = "associate";
  let busy = false;

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function toBottom() {
    window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
  }

  fetch("/api/info")
    .then((r) => r.json())
    .then((info) => {
      document.getElementById("company").textContent = info.company + " · sample data";
      Object.assign(roleNames, info.roles);
    })
    .catch(() => {});

  roleButtons.forEach((button) => {
    button.addEventListener("click", () => {
      if (button.dataset.role === role) return;
      role = button.dataset.role;
      roleButtons.forEach((b) => b.setAttribute("aria-checked", String(b === button)));
      thread.appendChild(el("p", "note", "Now asking as " + roleNames[role]));
      toBottom();
    });
  });

  document.getElementById("chips").addEventListener("click", (event) => {
    if (event.target.tagName === "BUTTON") ask(event.target.textContent);
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    ask(input.value);
  });

  function ask(question) {
    question = question.trim();
    if (!question || busy) return;
    busy = true;
    send.disabled = true;
    input.value = "";
    const mine = el("div", "msg me", question);
    mine.appendChild(el("small", null, "Asked as " + roleNames[role]));
    thread.appendChild(mine);
    const typing = el("div", "typing");
    typing.setAttribute("aria-label", "Waiting for the answer");
    typing.append(el("i"), el("i"), el("i"));
    thread.appendChild(typing);
    toBottom();
    fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: question, role: role }),
    })
      .then((r) => r.json().then((data) => {
        if (!r.ok) throw new Error(data.error || "The request failed.");
        return data;
      }))
      .then(render)
      .catch((err) => render({ outcome: "error", message: err.message }))
      .finally(() => {
        typing.remove();
        busy = false;
        send.disabled = false;
        input.focus();
        toBottom();
      });
  }

  function render(r) {
    const card = el("article", "msg card");
    card.appendChild(el("span", "badge " + r.outcome, badges[r.outcome] || r.outcome));
    card.appendChild(el("p", "answer", r.message));
    if (r.sources && r.sources.length) {
      const list = el("ul", "sources");
      r.sources.forEach((s) => {
        const item = el("li");
        item.appendChild(el("b", null, s.label));
        item.appendChild(el("q", null, s.quote));
        list.appendChild(item);
      });
      card.appendChild(list);
    }
    if (r.checks && r.checks.length) {
      const checks = el("ul", "checks");
      r.checks.forEach((c) => checks.appendChild(el("li", null, c)));
      card.appendChild(checks);
    }
    if (r.outcome === "handoff") {
      const box = el("div", "handoff-box");
      box.appendChild(el("b", null, "Ticket " + r.ticket + " · " + r.handoff_to));
      box.appendChild(el("div", null, "Why: " + r.reason));
      card.appendChild(box);
    }
    const meta = [];
    if (r.outcome === "refused" && !r.model) meta.push("Refused before any AI call");
    if (r.seconds) meta.push(r.seconds.toFixed(1) + " s");
    if (r.input_tokens) meta.push((r.input_tokens + r.output_tokens).toLocaleString() + " tokens");
    if (meta.length) card.appendChild(el("div", "meta", meta.join(" · ")));
    thread.appendChild(card);
  }
})();
