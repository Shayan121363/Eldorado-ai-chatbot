(() => {
  const API_BASE = window.ELDORADO_API_BASE || "";

  const chatWindow = document.getElementById("eld-chat-window");
  const launcher = document.getElementById("eld-launcher");
  const iconChat = document.getElementById("eld-launcher-icon-chat");
  const iconClose = document.getElementById("eld-launcher-icon-close");
  const closeBtn = document.getElementById("eld-close-btn");
  const clearBtn = document.getElementById("eld-clear-btn");
  const demoOpenBtn = document.getElementById("demo-open-widget");

  const statusDot = document.getElementById("eld-status-dot");
  const statusText = document.getElementById("eld-status-text");
  const messagesEl = document.getElementById("eld-messages");
  const suggestionsEl = document.getElementById("eld-suggestions");
  const formEl = document.getElementById("eld-form");
  const inputEl = document.getElementById("eld-input");
  const sendBtn = document.getElementById("eld-send-btn");

  let isOpen = false;
  let isLoading = false;
  let history = [];
  let suggestedQuestions = [];

  const WELCOME_TEXT =
    "Hi! I'm the Eldorado AI Assistant. Ask me about Fortnite Rank Boosting, Save The World Boosting, or how to place an order on Eldorado.gg.";

  function setOpen(open) {
    isOpen = open;
    chatWindow.classList.toggle("is-open", isOpen);
    chatWindow.setAttribute("aria-hidden", String(!isOpen));
    launcher.setAttribute("aria-expanded", String(isOpen));
    iconChat.classList.toggle("eld-hidden", isOpen);
    iconClose.classList.toggle("eld-hidden", !isOpen);

    if (isOpen) {
      setTimeout(() => inputEl.focus(), 180);
    }
  }

  function appendMessage(role, content, sources = []) {
    const row = document.createElement("div");
    row.className = `eld-msg-row ${role}`;

    const bubble = document.createElement("div");
    bubble.className = "eld-bubble";
    bubble.textContent = content;
    row.appendChild(bubble);

    if (role === "assistant" && Array.isArray(sources) && sources.length > 0) {
      const sourcesWrap = document.createElement("div");
      sourcesWrap.className = "eld-sources";
      sources.forEach((src) => {
        const pill = document.createElement("span");
        pill.className = "eld-source-pill";
        pill.textContent = src;
        sourcesWrap.appendChild(pill);
      });
      row.appendChild(sourcesWrap);
    }

    messagesEl.appendChild(row);
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function showTypingIndicator() {
    const row = document.createElement("div");
    row.id = "eld-typing-row";
    row.className = "eld-msg-row assistant";
    row.innerHTML = `
      <div class="eld-bubble eld-typing" aria-label="Assistant is typing">
        <span></span><span></span><span></span>
      </div>
    `;
    messagesEl.appendChild(row);
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function removeTypingIndicator() {
    const typingRow = document.getElementById("eld-typing-row");
    if (typingRow) {
      typingRow.remove();
    }
  }

  function renderSuggestions() {
    suggestionsEl.innerHTML = "";
    if (history.length > 0 || suggestedQuestions.length === 0) {
      return;
    }

    suggestedQuestions.forEach((question) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "eld-chip";
      btn.textContent = question;
      btn.addEventListener("click", () => sendMessage(question));
      suggestionsEl.appendChild(btn);
    });
  }

  function resetConversation() {
    history = [];
    messagesEl.innerHTML = "";
    appendMessage("assistant", WELCOME_TEXT);
    renderSuggestions();
  }

  async function checkHealth() {
    try {
      const resp = await fetch(`${API_BASE}/health`);
      if (!resp.ok) throw new Error("Health check failed");
      const data = await resp.json();
      statusDot.className = "eld-status-dot online";
      statusText.textContent = data.llm_configured
        ? "Online • Ready"
        : "Online • Add Gemini Key";
    } catch {
      statusDot.className = "eld-status-dot offline";
      statusText.textContent = "Backend Offline";
    }
  }

  async function loadSuggestedQuestions() {
    try {
      const resp = await fetch(`${API_BASE}/suggested-questions`);
      if (!resp.ok) throw new Error("Failed to load suggestions");
      const data = await resp.json();
      suggestedQuestions = data.questions || [];
    } catch {
      suggestedQuestions = [
        "What Fortnite boosting services are available on Eldorado.gg?",
        "How do I buy Fortnite boosting on Eldorado.gg?",
        "Does Eldorado.gg offer Fortnite Rank Boosting?",
      ];
    }
    renderSuggestions();
  }

  async function sendMessage(rawText) {
    const question = rawText.trim();
    if (!question || isLoading) return;

    isLoading = true;
    sendBtn.disabled = true;
    inputEl.value = "";

    const priorHistory = [...history];
    appendMessage("user", question);
    suggestionsEl.innerHTML = "";
    showTypingIndicator();

    try {
      const resp = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          history: priorHistory,
        }),
      });

      const data = await resp.json().catch(() => ({}));
      removeTypingIndicator();

      if (!resp.ok) {
        const errDetail = data.detail || data.error || "Unable to reach the assistant.";
        appendMessage("assistant", `⚠️ ${errDetail}`);
        renderSuggestions();
      } else {
        history.push({ role: "user", content: question });
        history.push({ role: "assistant", content: data.answer });
        appendMessage("assistant", data.answer, data.sources || []);
      }
    } catch {
      removeTypingIndicator();
      const errMsg = "⚠️ Connection error. Please make sure the FastAPI backend is running.";
      appendMessage("assistant", errMsg);
      renderSuggestions();
    } finally {
      isLoading = false;
      sendBtn.disabled = false;
      inputEl.focus();
    }
  }

  // Event Listeners
  launcher.addEventListener("click", () => setOpen(!isOpen));
  closeBtn.addEventListener("click", () => setOpen(false));
  clearBtn.addEventListener("click", resetConversation);
  if (demoOpenBtn) {
    demoOpenBtn.addEventListener("click", () => setOpen(true));
  }

  formEl.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(inputEl.value);
  });

  // Initialize (kept closed by default)
  setOpen(false);
  resetConversation();
  checkHealth();
  loadSuggestedQuestions();
})();
