"use strict";

const state = {
  lectures: [],
  selectedLectureId: null,
  activeLecture: null,
  activeTab: "blocks",
  quizAnswers: {},
};

const els = {
  healthDot: document.getElementById("health-dot"),
  healthText: document.getElementById("health-text"),
  historyCount: document.getElementById("history-count"),
  historyList: document.getElementById("history-list"),
  historyEmpty: document.getElementById("history-empty"),
  welcomeView: document.getElementById("welcome-view"),
  lectureView: document.getElementById("lecture-view"),
  lectureSourcePills: document.getElementById("lecture-source-pills"),
  lectureTimestamp: document.getElementById("lecture-timestamp"),
  lectureTitle: document.getElementById("lecture-title"),
  lectureTldr: document.getElementById("lecture-tldr"),
  tabButtons: Array.from(document.querySelectorAll(".tab-btn")),
  tabCounts: {
    blocks: document.getElementById("tab-count-blocks"),
    glossary: document.getElementById("tab-count-glossary"),
    exam_traps: document.getElementById("tab-count-exam_traps"),
    quiz: document.getElementById("tab-count-quiz"),
  },
  tabPanels: {
    blocks: document.getElementById("tab-panel-blocks"),
    glossary: document.getElementById("tab-panel-glossary"),
    exam_traps: document.getElementById("tab-panel-exam_traps"),
    quiz: document.getElementById("tab-panel-quiz"),
  },
  easterBtn: document.getElementById("faint-easter-egg-btn"),
  easterPopover: document.getElementById("faint-easter-popover"),
  openImportBtn: document.getElementById("open-import-btn"),
  heroImportBtn: document.getElementById("hero-import-btn"),
  refreshHistoryBtn: document.getElementById("refresh-history-btn"),
  importModal: document.getElementById("import-modal"),
  closeImportBtn: document.getElementById("close-import-btn"),
  cancelImportBtn: document.getElementById("cancel-import-btn"),
  importForm: document.getElementById("import-form"),
  importJsonInput: document.getElementById("import-json-input"),
  importError: document.getElementById("import-error"),
};

function createEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) {
    el.className = className;
  }
  if (text !== undefined && text !== null) {
    el.textContent = String(text);
  }
  return el;
}

function formatDate(isoString) {
  if (!isoString) return "";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return isoString;
  return date.toLocaleString("en-US", {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}

async function fetchHealth() {
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    els.healthDot.className = "status-dot is-ok";
    els.healthText.textContent = `${data.service} v${data.version} · ${data.storage_backend} (${data.lectures_count})`;
  } catch (err) {
    els.healthDot.className = "status-dot is-error";
    els.healthText.textContent = "API unavailable";
  }
}

async function loadHistory() {
  try {
    const res = await fetch("/api/lectures");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.lectures = Array.isArray(data.items) ? data.items : [];
    els.historyCount.textContent = String(data.total ?? state.lectures.length);
    renderHistoryList();
  } catch (err) {
    els.historyList.replaceChildren();
    els.historyEmpty.hidden = false;
  }
}

function renderHistoryList() {
  els.historyList.replaceChildren();

  if (state.lectures.length === 0) {
    els.historyEmpty.hidden = false;
    return;
  }

  els.historyEmpty.hidden = true;

  for (const item of state.lectures) {
    const li = createEl(
      "li",
      `history-item${item.id === state.selectedLectureId ? " is-selected" : ""}`
    );

    const openBtn = createEl("button", "history-item-btn");
    openBtn.type = "button";
    openBtn.addEventListener("click", () => selectLecture(item.id));

    const title = createEl("span", "history-item-title", item.title);
    const meta = createEl("div", "history-item-meta");

    const lang = item.source && item.source.language ? item.source.language.toUpperCase() : "EN";
    meta.appendChild(createEl("span", "meta-chip", lang));
    meta.appendChild(createEl("span", "meta-chip", `${item.blocks_count} blocks`));
    meta.appendChild(createEl("span", "meta-chip", `${item.quiz_count} quiz`));
    meta.appendChild(createEl("span", null, formatDate(item.created_at)));

    openBtn.appendChild(title);
    openBtn.appendChild(meta);

    const deleteBtn = createEl("button", "history-delete-btn", "×");
    deleteBtn.type = "button";
    deleteBtn.title = "Delete lecture";
    deleteBtn.setAttribute("aria-label", `Delete ${item.title}`);
    deleteBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      deleteLecture(item.id);
    });

    li.appendChild(openBtn);
    li.appendChild(deleteBtn);
    els.historyList.appendChild(li);
  }
}

async function selectLecture(lectureId) {
  try {
    const res = await fetch(`/api/lectures/${encodeURIComponent(lectureId)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const record = await res.json();
    state.selectedLectureId = record.id;
    state.activeLecture = record;
    state.quizAnswers = {};
    renderHistoryList();
    renderLectureDetail();
  } catch (err) {
    console.error("Failed to load lecture", err);
  }
}

async function deleteLecture(lectureId) {
  try {
    const res = await fetch(`/api/lectures/${encodeURIComponent(lectureId)}`, {
      method: "DELETE",
    });
    if (!res.ok && res.status !== 404) throw new Error(`HTTP ${res.status}`);

    if (state.selectedLectureId === lectureId) {
      state.selectedLectureId = null;
      state.activeLecture = null;
      els.lectureView.hidden = true;
      els.welcomeView.hidden = false;
    }

    await Promise.all([loadHistory(), fetchHealth()]);
  } catch (err) {
    console.error("Failed to delete lecture", err);
  }
}

function renderLectureDetail() {
  const lecture = state.activeLecture;
  if (!lecture) {
    els.lectureView.hidden = true;
    els.welcomeView.hidden = false;
    return;
  }

  els.welcomeView.hidden = true;
  els.lectureView.hidden = false;

  els.lectureTitle.textContent = lecture.title;
  els.lectureTldr.textContent = lecture.tldr;
  els.lectureTimestamp.textContent = `Saved: ${formatDate(lecture.created_at)}`;

  renderSourcePills(lecture.source);

  els.tabCounts.blocks.textContent = String(lecture.blocks.length);
  els.tabCounts.glossary.textContent = String(lecture.glossary.length);
  els.tabCounts.exam_traps.textContent = String(lecture.exam_traps.length);
  els.tabCounts.quiz.textContent = String(lecture.quiz.length);

  renderBlocksPanel(lecture.blocks);
  renderGlossaryPanel(lecture.glossary);
  renderExamTrapsPanel(lecture.exam_traps);
  renderQuizPanel(lecture.quiz);

  switchTab(state.activeTab);
}

function renderSourcePills(source) {
  els.lectureSourcePills.replaceChildren();
  if (!source) return;

  if (source.language) {
    els.lectureSourcePills.appendChild(
      createEl("span", "source-pill is-accent", `Language: ${source.language.toUpperCase()}`)
    );
  }
  if (source.course_name) {
    els.lectureSourcePills.appendChild(createEl("span", "source-pill", source.course_name));
  }
  if (source.lecturer) {
    els.lectureSourcePills.appendChild(createEl("span", "source-pill", `Lecturer: ${source.lecturer}`));
  }
  if (source.slides_filename) {
    const countSuffix = source.slide_count ? ` (${source.slide_count} slides)` : "";
    els.lectureSourcePills.appendChild(
      createEl("span", "source-pill", `Slides: ${source.slides_filename}${countSuffix}`)
    );
  }
  if (source.audio_filename) {
    let durationSuffix = "";
    if (typeof source.audio_duration_seconds === "number") {
      durationSuffix =
        source.audio_duration_seconds >= 60
          ? ` (${Math.round(source.audio_duration_seconds / 60)}m)`
          : ` (${Math.round(source.audio_duration_seconds)}s)`;
    }
    els.lectureSourcePills.appendChild(
      createEl("span", "source-pill", `Audio: ${source.audio_filename}${durationSuffix}`)
    );
  }
}

function renderBlocksPanel(blocks) {
  const panel = els.tabPanels.blocks;
  panel.replaceChildren();

  if (!blocks || blocks.length === 0) {
    panel.appendChild(createEl("div", "panel-empty", "No note blocks available."));
    return;
  }

  for (const block of blocks) {
    const card = createEl("article", "content-card");
    const head = createEl("div", "content-card-head");
    head.appendChild(createEl("h3", "content-card-title", block.heading));

    const refs = createEl("div", "refs-row");
    for (const slideNum of block.slide_refs || []) {
      refs.appendChild(createEl("span", "ref-badge", `Slide ${slideNum}`));
    }
    for (const imgRef of block.image_refs || []) {
      refs.appendChild(createEl("span", "ref-badge", `Img: ${imgRef}`));
    }
    if (refs.childElementCount > 0) {
      head.appendChild(refs);
    }

    card.appendChild(head);
    card.appendChild(createEl("p", "card-summary", block.summary));

    if (Array.isArray(block.key_points) && block.key_points.length > 0) {
      const ul = createEl("ul", "key-points-list");
      for (const point of block.key_points) {
        ul.appendChild(createEl("li", null, point));
      }
      card.appendChild(ul);
    }

    if (Array.isArray(block.latex_formulas) && block.latex_formulas.length > 0) {
      const formulas = createEl("div", "formula-list");
      for (const formula of block.latex_formulas) {
        formulas.appendChild(createEl("div", "formula-box", formula));
      }
      card.appendChild(formulas);
    }

    panel.appendChild(card);
  }
}

function renderGlossaryPanel(glossary) {
  const panel = els.tabPanels.glossary;
  panel.replaceChildren();

  if (!glossary || glossary.length === 0) {
    panel.appendChild(createEl("div", "panel-empty", "No glossary terms added."));
    return;
  }

  for (const item of glossary) {
    const card = createEl("article", "content-card");
    const head = createEl("div", "content-card-head");
    head.appendChild(createEl("h3", "content-card-title", item.term));
    head.appendChild(createEl("span", "ref-badge", item.slide_or_context));
    card.appendChild(head);
    card.appendChild(createEl("p", "card-summary", item.definition));
    panel.appendChild(card);
  }
}

function renderExamTrapsPanel(traps) {
  const panel = els.tabPanels.exam_traps;
  panel.replaceChildren();

  if (!traps || traps.length === 0) {
    panel.appendChild(createEl("div", "panel-empty", "No exam traps added."));
    return;
  }

  for (const trap of traps) {
    const card = createEl("article", "content-card trap-card");
    const head = createEl("div", "content-card-head");
    head.appendChild(createEl("span", "trap-label", "EXAM TRAP"));

    if (Array.isArray(trap.slide_refs) && trap.slide_refs.length > 0) {
      const refs = createEl("div", "refs-row");
      for (const slideNum of trap.slide_refs) {
        refs.appendChild(createEl("span", "ref-badge", `Slide ${slideNum}`));
      }
      head.appendChild(refs);
    }

    card.appendChild(head);
    card.appendChild(createEl("h3", "content-card-title", trap.trap));
    card.appendChild(createEl("p", "card-summary", trap.why_it_matters));
    panel.appendChild(card);
  }
}

function renderQuizPanel(quiz) {
  const panel = els.tabPanels.quiz;
  panel.replaceChildren();

  if (!quiz || quiz.length === 0) {
    panel.appendChild(createEl("div", "panel-empty", "No mini-quiz questions added."));
    return;
  }

  const answeredCount = Object.keys(state.quizAnswers).length;
  let correctCount = 0;
  quiz.forEach((q, idx) => {
    if (state.quizAnswers[idx] === q.correct_index) {
      correctCount += 1;
    }
  });

  const bar = createEl("div", "quiz-header-bar");
  bar.appendChild(
    createEl(
      "span",
      "quiz-score",
      `Progress: ${answeredCount}/${quiz.length} · Correct: ${correctCount}`
    )
  );
  const resetBtn = createEl("button", "btn btn-ghost", "Reset answers");
  resetBtn.type = "button";
  resetBtn.addEventListener("click", () => {
    state.quizAnswers = {};
    renderQuizPanel(quiz);
  });
  bar.appendChild(resetBtn);
  panel.appendChild(bar);

  quiz.forEach((question, qIndex) => {
    const card = createEl("article", "content-card");
    card.appendChild(
      createEl("h3", "content-card-title", `${qIndex + 1}. ${question.question}`)
    );

    const optionsWrap = createEl("div", "quiz-options");
    const chosen = state.quizAnswers[qIndex];
    const hasAnswered = chosen !== undefined;

    question.options.forEach((optionText, optIndex) => {
      let cls = "quiz-option-btn";
      if (hasAnswered) {
        if (optIndex === question.correct_index) {
          cls += " is-correct";
        } else if (optIndex === chosen) {
          cls += " is-wrong";
        }
      }

      const optBtn = createEl("button", cls, optionText);
      optBtn.type = "button";
      optBtn.disabled = hasAnswered;
      optBtn.addEventListener("click", () => {
        state.quizAnswers[qIndex] = optIndex;
        renderQuizPanel(quiz);
      });
      optionsWrap.appendChild(optBtn);
    });

    card.appendChild(optionsWrap);

    if (hasAnswered) {
      card.appendChild(createEl("div", "quiz-explanation", question.explanation));
    }

    panel.appendChild(card);
  });
}

function switchTab(tabName) {
  state.activeTab = tabName;

  for (const btn of els.tabButtons) {
    const isActive = btn.dataset.tab === tabName;
    btn.classList.toggle("is-active", isActive);
    btn.setAttribute("aria-selected", String(isActive));
  }

  for (const [name, panel] of Object.entries(els.tabPanels)) {
    panel.hidden = name !== tabName;
  }
}

function openImportModal() {
  els.importError.hidden = true;
  els.importError.textContent = "";
  els.importModal.hidden = false;
  els.importJsonInput.focus();
}

function closeImportModal() {
  els.importModal.hidden = true;
}

async function handleImportSubmit(event) {
  event.preventDefault();
  els.importError.hidden = true;
  els.importError.textContent = "";

  let parsedPayload;
  try {
    parsedPayload = JSON.parse(els.importJsonInput.value);
  } catch (err) {
    els.importError.textContent = `Invalid JSON: ${err.message}`;
    els.importError.hidden = false;
    return;
  }

  try {
    const res = await fetch("/api/lectures", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(parsedPayload),
    });

    if (!res.ok) {
      const errorBody = await res.json().catch(() => ({}));
      const detail = errorBody.detail ? JSON.stringify(errorBody.detail, null, 2) : `HTTP ${res.status}`;
      els.importError.textContent = `Validation error (${res.status}):\n${detail}`;
      els.importError.hidden = false;
      return;
    }

    const created = await res.json();
    els.importJsonInput.value = "";
    closeImportModal();
    await Promise.all([loadHistory(), fetchHealth()]);
    await selectLecture(created.id);
  } catch (err) {
    els.importError.textContent = `Network error: ${err.message}`;
    els.importError.hidden = false;
  }
}

function initEvents() {
  els.tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  els.easterBtn.addEventListener("click", () => {
    const willOpen = els.easterPopover.hidden;
    els.easterPopover.hidden = !willOpen;
    els.easterBtn.setAttribute("aria-expanded", String(willOpen));
    document.body.classList.toggle("retro-faint-mode", willOpen);
  });

  els.openImportBtn.addEventListener("click", openImportModal);
  els.heroImportBtn.addEventListener("click", openImportModal);
  els.closeImportBtn.addEventListener("click", closeImportModal);
  els.cancelImportBtn.addEventListener("click", closeImportModal);
  els.importModal.addEventListener("click", (ev) => {
    if (ev.target === els.importModal) {
      closeImportModal();
    }
  });
  els.importForm.addEventListener("submit", handleImportSubmit);
  els.refreshHistoryBtn.addEventListener("click", () => {
    loadHistory();
    fetchHealth();
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initEvents();
  fetchHealth();
  loadHistory();
});
