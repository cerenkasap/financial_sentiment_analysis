const $ = (id) => document.getElementById(id);
const LABELS = ["negative", "neutral", "positive"];
const percent = (x) => `${Math.round(x * 100)}%`;
let prediction = null;
let request = 0;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function confidence(x) {
  if (x >= 0.995) return "Over 99% confident";
  return `${percent(x)} confident${x < 0.6 ? ", so a close call" : ""}`;
}

// Tint each word by how far it moved the chosen class, compared with the strongest word.
function showWords(label) {
  for (const bar of $("bars").children) bar.setAttribute("aria-pressed", bar.dataset.label === label);
  $("words-title").textContent = `What moved it toward or away from ${label}`;
  $("legend-for").textContent = `pushes toward ${label}`;
  $("dot").style.background = `var(--${label})`;

  const strongest = Math.max(...prediction.words.flatMap((w) => Object.values(w.push).map(Math.abs)), 1e-9);
  $("sentence").replaceChildren(...prediction.words.flatMap((word) => {
    const push = word.push[label];
    const strength = Math.abs(push) / strongest;
    const span = el("span", "", word.text);
    if (strength > 0.08) {
      const color = push > 0 ? `var(--${label})` : "var(--against)";
      span.style.background = `color-mix(in srgb, ${color} ${Math.round(15 + 85 * strength)}%, transparent)`;
      span.title = `${push > 0 ? "Toward" : "Away from"} ${label}: ${Math.abs(push).toFixed(2)}`;
    }
    return [span, " "];
  }));
}

function show(result) {
  prediction = result;
  $("answer").textContent = result.label[0].toUpperCase() + result.label.slice(1);
  $("sure").textContent = confidence(result.confidence);

  $("bars").replaceChildren(...LABELS.map((label) => {
    const bar = el("button", "bar");
    bar.type = "button";
    bar.dataset.label = label;
    const track = el("div", "track");
    const fill = el("div", "fill");
    fill.style.background = `var(--${label})`;
    track.append(fill);
    bar.append(el("span", "", label), track, el("span", "", percent(result.probabilities[label])));
    bar.addEventListener("click", () => showWords(label));
    requestAnimationFrame(() => requestAnimationFrame(() => {
      fill.style.width = `${result.probabilities[label] * 100}%`;
    }));
    return bar;
  }));
  showWords(result.label);

  let note = "";
  if ($("text").value.trim() === "Costs fell sharply") {
    note = "Fooled. Falling costs are good news, but the model learned that “fell” usually comes with bad news. It weighs words and does not understand the sentence.";
  } else if (result.unknown_word_share > 0.4) {
    note = "Many of these words never appeared in training, so take this answer with care. The model only learned from English financial text.";
  }
  $("note").textContent = note;
  $("note").hidden = !note;
  $("result").hidden = false;
}

async function read(text) {
  const mine = ++request;
  $("go").disabled = true;
  $("status").textContent = "";
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ texts: [text] }),
    });
    if (mine !== request) return;
    if (response.status === 422) throw new Error("Write at least one word first.");
    if (!response.ok) throw new Error("The model did not answer. Try again in a moment.");
    show((await response.json())[0]);
  } catch (error) {
    if (mine !== request) return;
    $("result").hidden = true;
    $("status").textContent = error instanceof TypeError
      ? "Could not reach the model. Check your connection and try again." : error.message;
  } finally {
    if (mine === request) $("go").disabled = false;
  }
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  read($("text").value.trim());
});
$("text").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("form").requestSubmit();
  }
});
$("examples").addEventListener("click", (event) => {
  const chip = event.target.closest(".chip");
  if (!chip) return;
  $("text").value = chip.dataset.text;
  read(chip.dataset.text);
});

async function showModel() {
  const response = await fetch("/model");
  if (!response.ok) return;
  const { version, rows, test, holdout_drift: drift } = await response.json();
  const scores = {
    baseline: test.majority_accuracy,
    model: test.accuracy,
    news: test.by_source.news.accuracy,
    tweet: test.by_source.tweet.accuracy,
  };
  for (const [name, score] of Object.entries(scores)) {
    $(`score-${name}`).textContent = percent(score);
    $(`bar-${name}`).style.width = `${score * 100}%`;
  }
  $("recall").textContent = percent(test.per_class.negative.recall);
  $("m-train").textContent = `${rows.train.toLocaleString("en")} sentences`;
  $("m-test").textContent = `${percent(test.accuracy)} of ${rows.test.toLocaleString("en")} right`;
  $("m-gate").textContent = version.startsWith("model-") ? "Passed" : "Not a released model";
  $("m-version").textContent = version;
  $("m-drift").textContent = `Test set: ${drift.status}`;
}

showModel().catch(() => {});
// Start with an answer on screen, so the page explains itself.
$("text").value = $("examples").firstElementChild.dataset.text;
read($("text").value);
