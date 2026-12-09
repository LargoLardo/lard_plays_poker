import { bestHand, blendSparseStrategy, buildPostflopBucket, compareScore, findPreflopStrategy, modelActionMask, modelRaiseTo, PostflopStrategy, v5ActionAmounts, v5ActionMask } from "./model-policy.js";

const RANKS = "23456789TJQKA";
const SUITS = "cdhs";
// U+FE0E keeps iOS from drawing hearts and diamonds as emoji.
const SUIT_GLYPH = { c: "♣︎", d: "♦︎", h: "♥︎", s: "♠︎" };
const SUIT_NAME = { c: "clubs", d: "diamonds", h: "hearts", s: "spades" };
const RANK_NAME = { T: "10", J: "Jack", Q: "Queen", K: "King", A: "Ace" };
const MOTION_MS = { deal: 420, flip: 560, turn: 520 };
const STREET_NAMES = ["Preflop", "Flop", "Turn", "River"];
const ACTIONS = ["fold", "check/call", "raise"];
const STORAGE_KEY = "lard-plays-poker-progress-v1";
const DISPLAY_RANKS = [...RANKS].reverse();
const AGENT_DELAY_MS = 2_000;
const NEXT_HAND_DELAY_MS = 8_000;
const SPARSE_NODE_THRESHOLD = 1_500;
const STUDY_MIN_VISITS = 1_000;

const $ = (id) => document.getElementById(id);
const ui = Object.fromEntries([
  "modelStatus", "nodesetSelect", "agentSeat", "userSeat", "agentStack", "userStack", "agentPosition", "userPosition", "agentCards", "userCards",
  "agentBet", "userBet", "pot", "board", "message", "street", "toCall", "lastAction", "actions",
  "foldButton", "callButton", "raiseButton", "raiseSlider", "raiseInput", "raiseOutput", "finishedActions", "newHandButton", "cancelNextHandButton",
  "newHandTop", "newGameTop", "nextHandCountdown", "pokerTable", "controlPanel", "agentTag", "userTag", "rangePosition", "rangeHistory", "rangeStack", "rangeSize", "rangeGrid", "rangeFold", "rangeCall", "rangeRaise",
  "foldBar", "callBar", "raiseBar", "rangeDetail", "spotCoverage", "advancedRaises", "raiseBreakdown", "studyModel",
  "rangeSmallRaise", "rangePotRaise", "rangeAllIn", "smallRaiseBar", "potRaiseBar", "allInBar",
  "arenaForm", "arenaA", "arenaB", "arenaHands", "arenaSeed", "arenaRun", "arenaStatus", "arenaResult",
].map((id) => [id, $(id)]));

let model = {};
let postflopStrategy = new PostflopStrategy();
let rangeMode = "all";
let rangeSpots = [];
const nodesets = [{ id:"bundled", label:"V1 · 10M", preflop:"/preflop-model.json", postflop:"/postflop-model.json" }];
const NODESET_STORAGE_KEY = "lard-plays-poker-nodeset";
let activeNodeset = null;
let modelRequest = null;
const savedProgress = loadProgress();
let handNumber = savedProgress.handNumber;
let bankroll = savedProgress.bankroll;
let game;
let nextHandTimeout = null;
let nextHandTicker = null;
let nextHandDeadline = 0;
let nextHandCancelled = false;
// The raise size. The slider and presets snap to its steps; a typed size is kept exactly.
let raiseTarget = 3;
let raiseTyped = false;
// Display-only memory of what the table last drew, so renders animate changes.
const drawn = { game: null, finished: false, street: 0, actions: 0, tags: {} };

function loadProgress() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
    if (Array.isArray(saved?.bankroll) && saved.bankroll.length === 2 && saved.bankroll.every((value) => Number.isFinite(value) && value >= 0)) {
      return { bankroll: saved.bankroll, handNumber: Number.isInteger(saved.handNumber) ? saved.handNumber : 0 };
    }
  } catch (_) { /* Storage can be unavailable in privacy-restricted browsers. */ }
  return { bankroll: [100, 100], handNumber: 0 };
}

function saveProgress() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify({ bankroll, handNumber })); } catch (_) { /* Continue without persistence. */ }
}

function deck() {
  const cards = [...RANKS].flatMap((rank) => [...SUITS].map((suit) => rank + suit));
  for (let i = cards.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [cards[i], cards[j]] = [cards[j], cards[i]];
  }
  return cards;
}

function pay(player, amount) {
  const paid = Math.min(amount, game.stacks[player]);
  game.stacks[player] -= paid;
  game.bets[player] += paid;
  game.committed[player] += paid;
  return paid;
}

function newHand() {
  clearNextHandTimer();
  nextHandCancelled = false;
  if (bankroll.some((stack) => stack < 1)) {
    if (game) { game.result = "Game over — start a new game to reset the stacks"; render(); }
    return;
  }
  handNumber++;
  saveProgress();
  const cards = deck();
  const user = handNumber % 2, agent = (handNumber + 1) % 2;
  const stacks = [];
  stacks[user] = bankroll[0];
  stacks[agent] = bankroll[1];
  game = {
    cards, hole: [[cards.pop(), cards.pop()], [cards.pop(), cards.pop()]], board: [],
    stacks, committed: [0, 0], bets: [0, 0], pot: 0,
    user, agent, actor: 1, street: 0,
    pending: new Set([0, 1]), histories: [[], [], [], []], lastRaise: 1,
    publicHistory: [],
    finished: false, reveal: false, lastAction: "Blinds posted", result: "", winner: null,
    nodeset: activeNodeset, preflopModel: model, postflopModel: postflopStrategy,
  };
  pay(0, 1); pay(1, 0.5);
  updateModelStatus();
  logNewHand();
  render();
  if (game.actor === game.agent) scheduleAgent();
}

function logNewHand() {
  const timestamp = new Date().toISOString();
  console.groupCollapsed(`[Lard] Hand #${handNumber} dealt — ${timestamp}`);
  console.log("Timestamp:", timestamp);
  console.log("Lard's cards:", game.hole[game.agent].join(" "));
  console.log("Lard's position:", game.agent === 1 ? "SB" : "BB");
  console.log("Nodeset:", game.nodeset?.label || "Heuristic strategy");
  console.log("Stacks:", { player: `${bankroll[0]} BB`, lard: `${bankroll[1]} BB` });
  console.groupEnd();
}

function startNewGame() {
  const hasProgress = handNumber > 0 || bankroll.some((stack) => stack !== 100);
  if (hasProgress && !window.confirm("Start a new game? This resets both stacks to 100 BB.")) return;
  bankroll = [100, 100];
  handNumber = 0;
  saveProgress();
  newHand();
}

function clearNextHandTimer() {
  if (nextHandTimeout !== null) window.clearTimeout(nextHandTimeout);
  if (nextHandTicker !== null) window.clearInterval(nextHandTicker);
  nextHandTimeout = null;
  nextHandTicker = null;
  nextHandDeadline = 0;
}

function updateNextHandCountdown() {
  if (nextHandDeadline === 0) return;
  const seconds = Math.max(0, Math.ceil((nextHandDeadline - Date.now()) / 1_000));
  ui.nextHandCountdown.textContent = `Next hand in ${seconds} second${seconds === 1 ? "" : "s"}.`;
}

function scheduleNextHand() {
  clearNextHandTimer();
  if (!game?.finished || bankroll.some((stack) => stack < 1)) return;
  const completedGame = game;
  nextHandCancelled = false;
  nextHandDeadline = Date.now() + NEXT_HAND_DELAY_MS;
  updateNextHandCountdown();
  ui.cancelNextHandButton.classList.remove("hidden");
  nextHandTicker = window.setInterval(updateNextHandCountdown, 250);
  nextHandTimeout = window.setTimeout(() => {
    clearNextHandTimer();
    if (game === completedGame && game.finished) newHand();
  }, NEXT_HAND_DELAY_MS);
}

function cancelNextHand() {
  if (nextHandTimeout === null) return;
  clearNextHandTimer();
  nextHandCancelled = true;
  ui.cancelNextHandButton.classList.add("hidden");
  ui.nextHandCountdown.textContent = "Auto-deal cancelled.";
}

function toCall(player = game.actor) { return Math.max(...game.bets) - game.bets[player]; }
function minRaiseTo() { return Math.min(...game.bets.map((bet, player) => bet + game.stacks[player]), Math.max(...game.bets) + game.lastRaise); }
function maxRaiseTo() { return game.bets[game.actor] + game.stacks[game.actor]; }
function fmt(amount) { return `${Number(amount.toFixed(2))} BB`; }

function act(kind, raiseTo = null) {
  if (game.finished || game.actor === null) return;
  const player = game.actor;
  const call = toCall(player);
  if (kind === "fold") {
    if (call <= 0) return;
    game.publicHistory.push([0, 0, 0]);
    game.histories[game.street].push("fold");
    game.lastAction = actionText(player, "fold");
    finishHand(1 - player, "won by fold");
    return;
  }
  if (kind === "raise") {
    const maximum = maxRaiseTo();
    const target = Math.max(minRaiseTo(), Math.min(Number(raiseTo), maximum));
    const oldHigh = Math.max(...game.bets);
    const potAfterCall = game.pot + game.bets[0] + game.bets[1] + call;
    game.publicHistory.push([2, (target - oldHigh) / potAfterCall, Number(target === maximum)]);
    pay(player, target - game.bets[player]);
    game.lastRaise = Math.max(game.lastRaise, target - oldHigh);
    game.pending = new Set([1 - player]);
    game.histories[game.street].push("raise");
    game.lastAction = `${actionText(player, "raise")} to ${fmt(target)}`;
  } else {
    game.publicHistory.push([1, 0, 0]);
    pay(player, call);
    game.pending.delete(player);
    game.histories[game.street].push("check/call");
    game.lastAction = call ? `${actionText(player, "call")} ${fmt(call)}` : actionText(player, "check");
  }

  if (game.stacks[1 - player] === 0) game.pending.delete(1 - player);
  if (game.pending.size === 0) closeRound();
  else game.actor = 1 - player;
  render();
  if (!game.finished && game.actor === game.agent) scheduleAgent();
}

function closeRound() {
  // Return an unmatched all-in overage before moving chips into the pot.
  if (game.stacks.some((stack) => stack === 0) && game.bets[0] !== game.bets[1]) {
    const high = game.bets[0] > game.bets[1] ? 0 : 1;
    const excess = Math.abs(game.bets[0] - game.bets[1]);
    game.bets[high] -= excess;
    game.stacks[high] += excess;
  }
  game.pot += game.bets[0] + game.bets[1];
  game.bets = [0, 0];
  if (game.street === 3) return showdown();
  game.street++;
  const dealCount = game.street === 1 ? 3 : 1;
  for (let i = 0; i < dealCount; i++) game.board.push(game.cards.pop());
  if (game.stacks.some((stack) => stack === 0)) {
    while (game.board.length < 5) game.board.push(game.cards.pop());
    game.street = 3;
    return showdown();
  }
  game.actor = 0; // Big blind acts first postflop heads-up.
  game.pending = new Set([0, 1]);
  game.lastRaise = 1;
}

function showdown() {
  const scores = game.hole.map((hole) => bestHand([...hole, ...game.board]));
  game.reveal = true;
  if (compareScore(scores[0], scores[1]) > 0) finishHand(0, scores[0].name, true);
  else if (compareScore(scores[1], scores[0]) > 0) finishHand(1, scores[1].name, true);
  else finishHand(null, `split pot · ${scores[0].name}`, true);
}

function finishHand(winner, reason, potAlreadyCollected = false) {
  if (!potAlreadyCollected) game.pot += game.bets[0] + game.bets[1];
  game.bets = [0, 0];
  if (winner === null) { game.stacks[0] += game.pot / 2; game.stacks[1] += game.pot / 2; }
  else game.stacks[winner] += game.pot;
  bankroll = [game.stacks[game.user], game.stacks[game.agent]];
  saveProgress();
  game.result = winner === null ? "The pot is split" : `${actionText(winner, "win")} ${fmt(game.pot)}`;
  game.lastAction = reason;
  game.finished = true; game.actor = null; game.reveal = true; game.winner = winner;
  render();
  scheduleNextHand();
}

function name(player) { return player === game.user ? "You" : "Lard"; }
function actionText(player, verb) { return `${name(player)} ${verb}${player === game.user ? "" : "s"}`; }

// A hidden card carries no rank or suit, so the DOM never reveals it early.
function cardElement(card, motion, delay) {
  const element = document.createElement("span");
  element.dataset.key = card || "back";
  element.setAttribute("role", "img");
  if (card) {
    const [rank, suit] = card;
    const glyph = SUIT_GLYPH[suit];
    element.className = `card${suit === "h" || suit === "d" ? " red" : ""}`;
    element.setAttribute("aria-label", `${RANK_NAME[rank] || rank} of ${SUIT_NAME[suit]}`);
    element.innerHTML = `<span class="card-face" aria-hidden="true"><b>${rank === "T" ? "10" : rank}</b><i>${glyph}</i><em>${glyph}</em></span><span class="card-back"></span>`;
  } else {
    element.className = "card back";
    element.setAttribute("aria-label", "Hidden card");
    element.innerHTML = '<span class="card-back"></span>';
  }
  if (motion) {
    element.classList.add(motion);
    element.style.setProperty("--delay", `${delay}ms`);
  }
  return element;
}

// Replace only the cards that changed so cards already on the felt stay put.
// Returns when the last new animation finishes, in milliseconds from now.
function syncCards(container, keys, motionFor) {
  const current = [...container.children];
  let settle = 0;
  keys.forEach((key, index) => {
    const previous = current[index];
    if (previous?.dataset.key === key) return;
    const [motion, delay] = motionFor(index, previous?.dataset.key);
    let element;
    if (key === "slot") {
      element = document.createElement("span");
      element.className = "board-slot";
      element.dataset.key = key;
    } else element = cardElement(key === "back" ? null : key, motion, delay);
    if (motion) settle = Math.max(settle, delay + MOTION_MS[motion]);
    if (previous) previous.replaceWith(element);
    else container.append(element);
  });
  current.slice(keys.length).forEach((element) => element.remove());
  return settle;
}

function replay(element, className) {
  element.classList.remove(className);
  void element.offsetWidth;
  element.classList.add(className);
}

function renderTable() {
  const { user, agent } = game;
  if (drawn.game !== game) {
    for (const container of [ui.userCards, ui.agentCards, ui.board]) container.replaceChildren();
    Object.assign(drawn, { game, finished: false, street: game.street, actions: game.publicHistory.length, tags: {} });
    ui.pokerTable.style.setProperty("--settle", "0ms");
  }
  const folded = game.finished && game.histories[game.street].at(-1) === "fold" ? 1 - game.winner : null;
  // As at a real table, a folded hand stays face down.
  const agentKeys = game.reveal && folded !== agent ? game.hole[agent] : ["back", "back"];
  let settle = syncCards(ui.agentCards, agentKeys, (index, previous) => previous === "back" ? ["flip", index * 140] : ["deal", index * 240]);
  settle = Math.max(settle, syncCards(ui.userCards, game.hole[user], (index) => ["deal", 120 + index * 240]));
  let dealt = 0;
  const boardKeys = Array.from({ length: 5 }, (_, index) => game.board[index] || "slot");
  settle = Math.max(settle, syncCards(ui.board, boardKeys, (index) => {
    if (index >= game.board.length) return [null, 0];
    // On an all-in runout, pause between the flop, turn, and river.
    const delay = dealt * 110 + (index >= 3 && dealt ? (index - 2) * 380 : 0);
    dealt++;
    return ["turn", delay];
  }));
  // Hold the winner's highlight until every card has landed.
  if (game.finished && !drawn.finished) ui.pokerTable.style.setProperty("--settle", `${settle}ms`);
  drawn.finished = game.finished;
  ui.agentSeat.classList.toggle("mucked", folded === agent);
  ui.userSeat.classList.toggle("mucked", folded === user);
  ui.agentSeat.classList.toggle("is-dealer", agent === 1);
  ui.userSeat.classList.toggle("is-dealer", user === 1);
  renderTags(folded);
}

// Each seat shows its latest action on the current street.
function renderTags(folded) {
  if (drawn.street !== game.street) {
    Object.assign(drawn, { street: game.street, actions: game.publicHistory.length, tags: {} });
  } else if (drawn.actions !== game.publicHistory.length) {
    drawn.actions = game.publicHistory.length;
    const [, who, verb, rest] = game.lastAction.match(/^(You|Lard) (\w+)(.*)$/) || [];
    if (who) {
      const kind = who === "Lard" ? verb.replace(/s$/, "") : verb;
      drawn.tags[who === "You" ? game.user : game.agent] = { kind, text: kind[0].toUpperCase() + kind.slice(1) + rest };
    }
  }
  let tags = drawn.tags;
  if (game.finished) {
    tags = {};
    if (game.winner === null) tags[game.user] = tags[game.agent] = { kind:"win", text:"Split pot" };
    else tags[game.winner] = { kind:"win", text:`Wins ${fmt(game.pot)}` };
    if (folded !== null) tags[folded] = { kind:"fold", text:"Fold" };
  }
  const thinking = !game.finished && game.actor === game.agent;
  setTag(ui.agentTag, thinking ? { kind:"thinking", text:"" } : tags[game.agent]);
  setTag(ui.userTag, tags[game.user]);
}

function setTag(element, tag) {
  const signature = tag ? `${tag.kind}:${tag.text}` : "";
  if (element.dataset.signature === signature) return;
  element.dataset.signature = signature;
  element.dataset.kind = tag?.kind || "";
  if (tag?.kind === "thinking") element.innerHTML = "<i></i><i></i><i></i>";
  else element.textContent = tag?.text || "";
  if (tag) replay(element, "pop");
}

function render() {
  const user = game.user, agent = game.agent;
  ui.userStack.textContent = fmt(game.stacks[user]); ui.agentStack.textContent = fmt(game.stacks[agent]);
  ui.userPosition.textContent = user === 1 ? "SB" : "BB"; ui.agentPosition.textContent = agent === 1 ? "SB" : "BB";
  ui.userPosition.classList.toggle("dealer", user === 1); ui.agentPosition.classList.toggle("dealer", agent === 1);
  ui.userSeat.classList.toggle("to-act", !game.finished && game.actor === user);
  ui.agentSeat.classList.toggle("to-act", !game.finished && game.actor === agent);
  ui.userSeat.classList.toggle("hand-winner", game.finished && game.winner === user);
  ui.agentSeat.classList.toggle("hand-winner", game.finished && game.winner === agent);
  renderTable();
  ui.pot.textContent = fmt(game.pot + game.bets[0] + game.bets[1]);
  renderBet(ui.userBet, game.bets[user]); renderBet(ui.agentBet, game.bets[agent]);
  ui.street.textContent = STREET_NAMES[game.street];
  $("handNumber").textContent = `Hand ${String(handNumber).padStart(2, "0")}`;
  ui.lastAction.textContent = game.lastAction;
  const userTurn = !game.finished && game.actor === user;
  const call = userTurn ? toCall(user) : 0;
  ui.toCall.textContent = fmt(call);
  ui.message.textContent = game.finished ? game.result : game.actor === user ? "Your move" : "Lard is thinking…";
  ui.controlPanel.dataset.state = game.finished ? "done" : userTurn ? "you" : "lard";
  ui.actions.classList.toggle("hidden", game.finished);
  ui.finishedActions.classList.toggle("hidden", !game.finished);
  const gameOver = game.finished && bankroll.some((stack) => stack < 1);
  ui.newHandButton.textContent = gameOver ? "Start a new game" : "Deal now";
  ui.cancelNextHandButton.classList.toggle("hidden", gameOver || nextHandTimeout === null);
  if (gameOver) ui.nextHandCountdown.textContent = "A player is out of chips.";
  else if (game.finished && nextHandCancelled) ui.nextHandCountdown.textContent = "Auto-deal cancelled.";
  for (const button of [ui.foldButton, ui.callButton, ui.raiseButton]) button.disabled = !userTurn;
  ui.foldButton.disabled = !userTurn || call === 0;
  ui.callButton.querySelector("span").textContent = call ? `Call ${fmt(call).replace(" BB", "")}` : "Check";
  ui.raiseSlider.disabled = !userTurn;
  ui.raiseInput.disabled = !userTurn;
  document.querySelectorAll("[data-size]").forEach((button) => { button.disabled = !userTurn; });
  if (userTurn) configureRaise();
}

function renderBet(element, amount) {
  const previous = Number(element.dataset.amount || 0);
  element.dataset.amount = amount;
  if (amount > 0) {
    element.querySelector("strong").textContent = fmt(amount);
    element.classList.remove("hidden", "collect");
    if (amount !== previous) replay(element, "bump");
  } else if (previous > 0) {
    // Slide the chips into the pot; the animationend handler hides them.
    element.classList.remove("bump");
    element.classList.add("collect");
  } else if (!element.classList.contains("collect")) element.classList.add("hidden");
}
for (const bet of [ui.userBet, ui.agentBet]) bet.addEventListener("animationend", (event) => {
  if (event.animationName !== "collect") return;
  bet.classList.remove("collect");
  bet.classList.add("hidden");
});

function configureRaise() {
  const min = minRaiseTo(), max = maxRaiseTo();
  ui.raiseSlider.min = min; ui.raiseSlider.max = max; ui.raiseSlider.step = 0.5;
  if (+ui.raiseSlider.value < min || +ui.raiseSlider.value > max) ui.raiseSlider.value = Math.min(max, Math.max(min, Math.max(...game.bets) + game.pot * 0.5));
  ui.raiseInput.min = min; ui.raiseInput.max = max;
  ui.raiseInput.closest("label").title = `Type a raise size from ${fmt(min)} to ${fmt(max)}`;
  if (raiseTyped) {
    raiseTarget = clampRaise(raiseTarget);
    ui.raiseSlider.value = raiseTarget;
  } else raiseTarget = +ui.raiseSlider.value;
  showRaise();
  ui.raiseButton.disabled = max <= Math.max(...game.bets) || game.stacks[game.user] <= toCall(game.user);
}

function clampRaise(amount) { return Math.min(maxRaiseTo(), Math.max(minRaiseTo(), Math.round(amount * 100) / 100)); }

function showRaise() {
  ui.raiseOutput.textContent = fmt(raiseTarget);
  if (document.activeElement !== ui.raiseInput) ui.raiseInput.value = Number(raiseTarget.toFixed(2));
  ui.raiseInput.closest("label").classList.remove("out-of-range");
}

function raiseFromSlider() {
  raiseTyped = false;
  raiseTarget = +ui.raiseSlider.value;
  showRaise();
}

function preflopHand(cards) {
  const ranks = [cards[0][0], cards[1][0]].sort().join("");
  return ranks + (cards[0][1] === cards[1][1] ? "s" : "o");
}

function historyBucket(history) {
  if (!history.length) return "root";
  if (history.length === 1) return history[0] === "check/call" ? "limped" : history[0] === "raise" ? "vs_open" : "root";
  if (history.length === 2) return history.every((a) => a === "raise") ? "vs_3bet" : "vs_open";
  if (history.length === 3) return history.every((a) => a === "raise") ? "vs_4bet" : "vs_3bet";
  return "vs_4bet";
}

function sizeBucket(history) {
  const historyName = historyBucket(history);
  const call = toCall(game.agent);
  if (historyName === "limped") return "Limp";
  if (call > 0 && call <= 2) return "~2.0bb raise";
  if (call <= 2.75) return "~2.75bb raise";
  if (call < 6) return "~6.0bb raise";
  if (call < 10) return "~10.0bb raise";
  if (call < 25) return "~25.0bb raise";
  if (call >= 25) return "Jam (>25.00bb) raise";
  return "Limp";
}

function handStrength(hand) {
  const values = [...hand.slice(0, 2)].map((rank) => RANKS.indexOf(rank) + 2).sort((a, b) => b - a);
  const pair = values[0] === values[1], suited = hand.endsWith("s");
  if ((pair && values[0] >= 11) || (values[0] === 14 && values[1] >= 13) || (suited && values[0] === 14 && values[1] >= 12)) return "premium";
  if (pair || (values[0] === 14 && values[1] >= 10) || (values[0] >= 12 && values[1] >= 10) || (suited && values[0] - values[1] <= 2)) return "playable";
  return "trash";
}

function heuristicPreflop(hand, history, facing) {
  if (!facing) return [0, 0.72, 0.28];
  const strength = handStrength(hand), fourBet = historyBucket(history) === "vs_4bet";
  if (fourBet) return { premium:[0, .25, .75], playable:[.72, .25, .03], trash:[.97, .03, 0] }[strength];
  return { premium:[0, .35, .65], playable:[.28, .55, .17], trash:[.78, .20, .02] }[strength];
}

function preflopDecisionContext() {
  const history = game.histories[0], hand = preflopHand(game.hole[game.agent]);
  const effective = Math.min(...game.stacks);
  const stack = effective < 20 ? "short" : effective < 50 ? "medium" : "deep";
  const bucket = [hand, game.agent === 1 ? "SB" : "BB", stack, historyBucket(history), sizeBucket(history)];
  const key = bucket.join("|");
  const match = findPreflopStrategy(game.preflopModel, bucket, modelActionMask(game));
  const fallback = heuristicPreflop(hand, history, toCall(game.agent) > 0);
  if (!match) return { weights:fallback, spot:key, source:"heuristic fallback (untrained node and no neighboring trained size)" };
  const blended = blendSparseStrategy(match.strategy, fallback, SPARSE_NODE_THRESHOLD);
  const fallbackResolution = [
    match.sizeFallback && `${match.sizeFallback}-size fallback ${match.requestedSize} → ${match.resolvedSize}`,
    match.stackFallback && `${match.stackFallback}-stack fallback ${match.requestedStack} → ${match.resolvedStack}`,
  ].filter(Boolean).join("; ") || "exact requested size and stack";
  return {
    weights:blended.weights,
    spot:match.sizeFallback || match.stackFallback ? `${key}|resolved-node:${match.key}` : key,
    source:blended.heuristicShare
      ? `trained node via ${fallbackResolution} (${match.strategy[3].toLocaleString()} visits; ${(blended.heuristicShare * 100).toFixed(0)}% sparse-node heuristic blend)`
      : `trained node via ${fallbackResolution} (${match.strategy[3].toLocaleString()} visits; no heuristic blend)`,
  };
}

// Fold, call, and raise; then small, pot, and all-in raises. Checked for color
// vision deficiency and contrast against the dark study surface.
const STUDY_COLORS = ["#4a8dc4", "#3ab880", "#cc5558"];
const RAISE_COLORS = ["#c3963d", "#cc5558", "#ac8cdb"];
const STUDY_SURFACE = "#0c1210";
const rangeInfo = new Map();
let selectedHand = null;
let detailPrompt = "Hover or tap a hand to see its exact action mix.";

const HISTORY_LABELS = { root:"Unopened — SB acts first", limped:"After SB limp", vs_open:"Facing open", vs_3bet:"Facing 3-bet", vs_4bet:"Facing 4-bet+" };

function rangeHand(row, column) {
  if (row === column) return { label:`${row}${column}`, key:[row, column].sort().join("") + "o", combos:6 };
  const rowIndex = DISPLAY_RANKS.indexOf(row), columnIndex = DISPLAY_RANKS.indexOf(column);
  const suited = columnIndex > rowIndex;
  const high = rowIndex < columnIndex ? row : column;
  const low = high === row ? column : row;
  return { label:`${high}${low}${suited ? "s" : "o"}`, key:[row, column].sort().join("") + (suited ? "s" : "o"), combos:suited ? 4 : 12 };
}

function initializeRangeExplorer() {
  ui.advancedRaises.disabled = !activeNodeset?.native || !Object.values(model).some((row) => row.length >= 7);
  if (ui.advancedRaises.disabled) ui.advancedRaises.checked = false;
  ui.advancedRaises.parentElement.title = ui.advancedRaises.disabled
    ? "Select a V3 checkpoint to view individual raise sizes."
    : "Show the saved small, pot, and all-in raise frequencies.";
  const spots = [...new Set(Object.keys(model).map((key) => key.split("|").slice(1).join("|")))];
  const historyOrder = { root:0, limped:1, vs_open:2, vs_3bet:3, vs_4bet:4 };
  spots.sort((a, b) => {
    const aa = a.split("|"), bb = b.split("|");
    return (historyOrder[aa[2]] ?? 9) - (historyOrder[bb[2]] ?? 9) || aa[0].localeCompare(bb[0]) || a.localeCompare(b);
  });
  rangeSpots = spots.map((spot) => {
    const [position, stack, history, size] = spot.split("|");
    const mask = spot.split("|")[4];
    return { position, stack, history, size, mask };
  });
  populateRangeFilters(0);
  detailPrompt = activeNodeset?.native
    ? "Hover or tap a hand to see its preflop action mix."
    : "Hover or tap a hand to see its exact action mix.";
  ui.studyModel.textContent = activeNodeset?.label || "Heuristic strategy";
  renderRange();
}

function populateRangeFilters(startIndex) {
  const filters = [
    { element:ui.rangePosition, key:"position", label:(value) => value },
    { element:ui.rangeStack, key:"stack", label:(value) => value.replace("_", " ") },
    { element:ui.rangeHistory, key:"history", label:(value) => HISTORY_LABELS[value] || value },
    { element:ui.rangeSize, key:"size", label:(value) => {
      if (ui.rangeHistory.value === "root") return "Blinds posted";
      if (ui.rangeHistory.value === "limped") return "Limp";
      return value;
    } },
  ];
  for (let index = startIndex; index < filters.length; index++) {
    const available = rangeSpots.filter((spot) => filters.slice(0, index).every((filter) => spot[filter.key] === filter.element.value));
    const values = [...new Set(available.map((spot) => spot[filters[index].key]))];
    const current = filters[index].element.value;
    filters[index].element.innerHTML = values.map((value) => `<option value="${value}">${filters[index].label(value)}</option>`).join("");
    if (values.includes(current)) filters[index].element.value = current;
    filters[index].element.disabled = values.length <= 1;
  }
  const sizingCount = ui.rangeSize.options.length;
  if (!activeNodeset?.native) ui.spotCoverage.textContent = !sizingCount ? "No averaged preflop nodes yet." : sizingCount === 1
    ? "One sizing was trained for this node; additional sizes require a wider training tree."
    : `${sizingCount} trained sizings are available for this node.`;
}

function renderRange() {
  const advanced = ui.advancedRaises.checked && !ui.advancedRaises.disabled;
  ui.raiseBreakdown.classList.toggle("hidden", !advanced);
  if (activeNodeset?.native) ui.spotCoverage.textContent = advanced
    ? "Raise colors show the split between sizes; Raise cell percentages show total raise frequency. Nodes under 1,000 visits are excluded."
    : "Raise combines small, pot, and all-in choices. Nodes under 1,000 visits are excluded.";
  const spot = [ui.rangePosition.value, ui.rangeStack.value, ui.rangeHistory.value, ui.rangeSize.value].join("|");
  const totals = [0, 0, 0, 0, 0, 0];
  let totalCombos = 0;
  const cells = [];
  const info = new Map();
  const colors = STUDY_COLORS;
  const raiseColors = RAISE_COLORS;
  const modeIndex = ACTIONS.indexOf(rangeMode);
  const availableMasks = [...new Set(rangeSpots.filter((s) => [s.position, s.stack, s.history, s.size].join("|") === spot).map((s) => s.mask).filter(Boolean))];

  for (const row of DISPLAY_RANKS) for (const column of DISPLAY_RANKS) {
    const hand = rangeHand(row, column);
    const baseKey = `${hand.key}|${spot}`;
    const rawRows = availableMasks.map((mask) => model[`${baseKey}|${mask}`]).filter(Boolean);
    const rows = rawRows.filter((row) => row[3] >= STUDY_MIN_VISITS);
    // Range display aggregates contexts; actual decisions always match one mask.
    const visits = rows.reduce((sum, row) => sum + row[3], 0);
    const legacy = model[baseKey];
    const average = (a) => rows.reduce((sum, row) => sum + row[a] * row[3], 0) / visits;
    const node = (legacy?.[3] >= STUDY_MIN_VISITS ? legacy : null) || (visits
      ? [0, 1, 2].map(average).concat(visits, ...(advanced ? [4, 5, 6].map(average) : [])) : null);
    if (!node) {
      const sparse = legacy || rawRows.length;
      const title = sparse ? `${hand.label} — Sparse: fewer than 1,000 visits per node` : `${hand.label} — Untrained`;
      cells.push(`<button class="range-cell missing${sparse ? " sparse" : ""}" disabled title="${title}" aria-label="${title}"><strong>${hand.label}</strong><small>—</small></button>`);
      continue;
    }
    const overall = node.slice(0, 3);
    const raiseSizes = advanced ? node.slice(4, 7) : [0, 0, 0];
    const frequencies = advanced ? overall.slice(0, 2).concat(raiseSizes) : overall;
    overall.concat(raiseSizes).forEach((frequency, index) => { totals[index] += frequency * hand.combos; });
    totalCombos += hand.combos;
    let background;
    let shownFrequency;
    if (rangeMode === "all" || (advanced && rangeMode === "raise")) {
      const distribution = rangeMode === "all" ? frequencies : raiseSizes.map((weight) => overall[2] > 0 ? weight / overall[2] : 0);
      const palette = rangeMode === "all" ? (advanced ? colors.slice(0, 2).concat(raiseColors) : colors) : raiseColors;
      background = rangeMode === "raise" && overall[2] === 0 ? "#101c18" : stackedGradient(distribution, palette);
      shownFrequency = rangeMode === "all" ? Math.max(...frequencies) : overall[2];
    } else {
      shownFrequency = overall[modeIndex];
      const alpha = .08 + shownFrequency * .92;
      background = `color-mix(in srgb, ${colors[modeIndex]} ${alpha * 100}%, #101c18)`;
    }
    const split = advanced ? overall[2] > 0
      ? ` · Among raises: ${["Small", "Pot", "All-in"].map((label, a) => `${label} ${(raiseSizes[a] / overall[2] * 100).toFixed(1)}%`).join(", ")}`
      : " · No raises" : "";
    const title = `${hand.label} — Fold ${(overall[0] * 100).toFixed(1)}%, Call ${(overall[1] * 100).toFixed(1)}%, Raise ${(overall[2] * 100).toFixed(1)}%${split} · ${node[3].toLocaleString()} visits`;
    info.set(hand.label, { hand, overall, raiseSizes:advanced ? raiseSizes : null, visits:node[3] });
    const selected = hand.label === selectedHand ? " selected" : "";
    cells.push(`<button class="range-cell${selected}" data-hand="${hand.label}" style="background:${background}" aria-label="${title}"><strong>${hand.label}</strong><small>${Math.round(shownFrequency * 100)}%</small></button>`);
  }
  ui.rangeGrid.innerHTML = cells.join("");
  rangeInfo.clear();
  info.forEach((value, key) => rangeInfo.set(key, value));
  if (!rangeInfo.has(selectedHand)) selectedHand = null;
  renderHandDetail(rangeInfo.get(selectedHand));
  const averages = totals.map((total) => totalCombos ? total / totalCombos : 0);
  [ui.rangeFold, ui.rangeCall, ui.rangeRaise].forEach((element, index) => { element.textContent = `${(averages[index] * 100).toFixed(1)}%`; });
  [ui.foldBar, ui.callBar, ui.raiseBar].forEach((element, index) => { element.style.width = `${averages[index] * 100}%`; });
  [ui.rangeSmallRaise, ui.rangePotRaise, ui.rangeAllIn].forEach((element, index) => {
    element.textContent = totals[2] > 0 ? `${(totals[index + 3] / totals[2] * 100).toFixed(1)}%` : "—";
  });
  [ui.smallRaiseBar, ui.potRaiseBar, ui.allInBar].forEach((element, index) => {
    element.style.width = `${totals[2] > 0 ? totals[index + 3] / totals[2] * 100 : 0}%`;
  });
}

// Stacked action shares, with a thin surface-colored gap between segments.
function stackedGradient(distribution, palette) {
  const stops = [];
  let edge = 0;
  distribution.forEach((frequency, index) => {
    if (frequency <= 0) return;
    const start = edge;
    edge += frequency * 100;
    if (stops.length) stops.push(`${STUDY_SURFACE} ${start}% calc(${start}% + 1px)`);
    stops.push(`${palette[index]} ${stops.length ? `calc(${start}% + 1px)` : `${start}%`} ${edge}%`);
  });
  return `linear-gradient(90deg,${stops.join(",")})`;
}

const percent = (share) => `${(share * 100).toFixed(1)}%`;

function frequencyBlock(rows) {
  const bar = rows.map(([, share, color]) => `<i style="width:${share * 100}%;background:${color}"></i>`).join("");
  const lines = rows.map(([label, share, color]) => `<div class="frequency-row"><span><i style="background:${color}"></i>${label}</span><strong>${percent(share)}</strong></div>`).join("");
  return `<div class="frequency-bar">${bar}</div>${lines}`;
}

function renderHandDetail(detail) {
  ui.rangeDetail.classList.toggle("empty", !detail);
  if (!detail) {
    ui.rangeDetail.textContent = detailPrompt;
    return;
  }
  const { hand, overall, raiseSizes, visits } = detail;
  const kind = hand.combos === 6 ? "Pair" : hand.combos === 4 ? "Suited" : "Offsuit";
  const actions = [["Fold", overall[0], STUDY_COLORS[0]], ["Call", overall[1], STUDY_COLORS[1]], ["Raise", overall[2], STUDY_COLORS[2]]];
  let raises = "";
  if (raiseSizes) raises = overall[2] > 0
    ? `<span class="eyebrow">Among raises</span>${frequencyBlock(["Small", "Pot", "All-in"].map((label, index) => [label, raiseSizes[index] / overall[2], RAISE_COLORS[index]]))}`
    : '<p class="detail-note">No raises</p>';
  ui.rangeDetail.innerHTML = `<div class="detail-head"><strong>${hand.label}</strong><span>${kind} · ${hand.combos} combos</span></div>`
    + frequencyBlock(actions) + raises + `<p class="detail-note">${visits.toLocaleString()} visits</p>`;
}

function postflopDecisionContext() {
  const features = buildPostflopBucket(game, 100);
  const equity = features.equity;
  const facing = toCall(game.agent) > 0;
  const potOdds = facing ? toCall(game.agent) / (game.pot + game.bets[0] + game.bets[1] + toCall(game.agent)) : 0;
  let heuristic;
  if (!facing) heuristic = [0, Math.max(.32, .82 - equity * .55), Math.min(.68, .18 + equity * .55)];
  else if (equity > .72) heuristic = [0, .38, .62];
  else if (equity + .06 >= potOdds) heuristic = [.12, .76, .12];
  else heuristic = [.78, .21, .01];

  const match = game.postflopModel.find(features.bucket, modelActionMask(game));
  const diagnostic = `${STREET_NAMES[game.street]}|bucket:${features.key}|equity:${(equity * 100).toFixed(1)}%|ppot:${(features.ppot * 100).toFixed(1)}%|npot:${(features.npot * 100).toFixed(1)}%`;
  if (!match) return { weights:heuristic, spot:diagnostic, source:"heuristic fallback (no trained node in this context)" };

  const blended = blendSparseStrategy(match.strategy, heuristic);
  const fallbackResolution = [
    match.sizeFallback && `${match.sizeFallback}-size fallback ${match.requestedSize} → ${match.resolvedSize}`,
    match.stackFallback && `${match.stackFallback}-stack fallback ${match.requestedStack} → ${match.resolvedStack}`,
  ].filter(Boolean);
  const handResolution = match.distance === 0 ? "trained postflop node" : `nearest trained postflop hand bucket (distance ${match.distance})`;
  const matchType = match.exact ? `exact ${handResolution}` : `${handResolution}${fallbackResolution.length ? `; ${fallbackResolution.join("; ")}` : ""}`;
  return {
    weights:blended.weights,
    spot:diagnostic,
    source:blended.heuristicShare
      ? `${matchType}; ${match.strategy[3].toLocaleString()} visits; ${(blended.heuristicShare * 100).toFixed(0)}% sparse-node heuristic blend`
      : `${matchType}; ${match.strategy[3].toLocaleString()} visits; no heuristic blend`,
  };
}

function normalizeWeights(weights) {
  const total = weights.reduce((sum, weight) => sum + Math.max(0, weight), 0);
  if (total <= 0) return [0, 1, 0];
  return weights.map((weight) => Math.max(0, weight) / total);
}

function logAgentDecision(context, frequencies, decision) {
  const timestamp = new Date().toISOString();
  console.group(`[Lard decision] ${timestamp}`);
  console.log("Timestamp:", timestamp);
  console.log("Cards:", game.hole[game.agent].join(" "));
  console.log("Spot:", context.spot);
  console.log("Strategy source:", context.source);
  console.log(
    `Action frequencies: Fold ${(frequencies[0] * 100).toFixed(2)}% | `
    + `Call ${(frequencies[1] * 100).toFixed(2)}% | Raise ${(frequencies.slice(2).reduce((sum, value) => sum + value, 0) * 100).toFixed(2)}%`,
  );
  console.table({
    Fold: { frequency:`${(frequencies[0] * 100).toFixed(2)}%` },
    Call: { frequency:`${(frequencies[1] * 100).toFixed(2)}%` },
    Raise: { frequency:`${(frequencies.slice(2).reduce((sum, value) => sum + value, 0) * 100).toFixed(2)}%` },
  });
  console.log("Ultimate decision:", decision);
  console.groupEnd();
}

function scheduleAgent() {
  render();
  const scheduledGame = game;
  window.setTimeout(async () => {
    if (game !== scheduledGame || game.finished || game.actor !== game.agent) return;
    if (game.nodeset?.native) {
      let report;
      try {
        const response = await fetch("/api/decision", {
          method:"POST", headers:{ "Content-Type":"application/json" },
          body:JSON.stringify({ nodeset:game.nodeset.id, hero:game.hole[game.agent], board:game.board, history:game.publicHistory, actor:game.agent, street:game.street }),
        });
        report = await response.json();
        if (!response.ok) throw new Error(report.error || "Native inference failed");
      } catch (error) {
        console.warn("V3 native inference unavailable:", error);
        report = { weights:[0, 1, 0, 0, 0], trained:false, unavailable:true };
      }
      if (game !== scheduledGame || game.finished || game.actor !== game.agent) return;
      const mask = v5ActionMask(game);
      const frequencies = normalizeWeights(report.weights.map((weight, action) => mask & (1 << action) ? weight : 0));
      const choice = weightedChoice(frequencies);
      const target = v5ActionAmounts(game)[choice];
      logAgentDecision({ spot:`${STREET_NAMES[game.street]}|history:${report.history || "off-tree"}|cluster:${report.bucket ?? "none"}`,
        source:report.trained ? `V3 averaged strategy; ${report.visits} visits${report.translated ? "; translated opposing size" : ""}` : report.unavailable ? "V3 off-tree check/call fallback" : "V3 uniform legal fallback" }, frequencies,
        choice >= 2 ? `Raise to ${fmt(target)}` : choice === 1 ? "Check/call" : "Fold");
      if (choice >= 2) act("raise", target);
      else act(ACTIONS[choice]);
      return;
    }
    const context = game.street === 0 ? preflopDecisionContext() : postflopDecisionContext();
    const weights = [...context.weights];
    const mask = modelActionMask(game);
    if (!(mask & 1)) weights[0] = 0;
    if (!(mask & 4)) weights[2] = 0;
    const frequencies = normalizeWeights(weights);
    const choice = weightedChoice(frequencies);
    if (choice === 2) {
      const target = modelRaiseTo(game);
      logAgentDecision(context, frequencies, `Raise to ${fmt(Math.min(target, maxRaiseTo()))}`);
      act("raise", Math.min(target, maxRaiseTo()));
    } else {
      const decision = choice === 1 ? (toCall(game.agent) > 0 ? `Call ${fmt(toCall(game.agent))}` : "Check") : "Fold";
      logAgentDecision(context, frequencies, decision);
      act(ACTIONS[choice]);
    }
  }, AGENT_DELAY_MS);
}

function weightedChoice(weights) {
  const total = weights.reduce((a, b) => a + Math.max(0, b), 0);
  let value = Math.random() * total;
  for (let i = 0; i < weights.length; i++) if ((value -= Math.max(0, weights[i])) <= 0) return i;
  return 1;
}

ui.foldButton.addEventListener("click", () => act("fold"));
ui.callButton.addEventListener("click", () => act("check/call"));
ui.raiseButton.addEventListener("click", () => act("raise", raiseTarget));
ui.raiseSlider.addEventListener("input", raiseFromSlider);
document.querySelectorAll("[data-size]").forEach((button) => button.addEventListener("click", () => {
  const size = button.dataset.size;
  const target = size === "allin" ? maxRaiseTo() : Math.max(...game.bets) + (game.pot + game.bets[0] + game.bets[1]) * Number(size);
  ui.raiseSlider.value = Math.min(maxRaiseTo(), Math.max(minRaiseTo(), target));
  raiseFromSlider();
}));
// A typed size takes effect as you type; the box shows the legal size once you leave it.
ui.raiseInput.addEventListener("input", () => {
  const typed = Number(ui.raiseInput.value);
  if (ui.raiseInput.value === "" || !Number.isFinite(typed) || game.actor !== game.user) return;
  raiseTyped = true;
  raiseTarget = clampRaise(typed);
  ui.raiseSlider.value = raiseTarget;
  ui.raiseOutput.textContent = fmt(raiseTarget);
  ui.raiseInput.closest("label").classList.toggle("out-of-range", raiseTarget !== Math.round(typed * 100) / 100);
});
ui.raiseInput.addEventListener("change", () => {
  ui.raiseInput.value = Number(raiseTarget.toFixed(2));
  ui.raiseInput.closest("label").classList.remove("out-of-range");
});
ui.raiseInput.addEventListener("keydown", (event) => {
  if (event.key !== "Enter") return;
  event.preventDefault();
  ui.raiseInput.dispatchEvent(new Event("change"));
  if (!ui.raiseButton.disabled) ui.raiseButton.click();
});
ui.newHandButton.addEventListener("click", () => bankroll.some((stack) => stack < 1) ? startNewGame() : newHand());
ui.cancelNextHandButton.addEventListener("click", cancelNextHand);
ui.newHandTop.addEventListener("click", newHand);
ui.newGameTop.addEventListener("click", startNewGame);
ui.nodesetSelect.addEventListener("change", () => loadNodeset(ui.nodesetSelect.value));
ui.arenaForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (ui.arenaRun.disabled) return;
  const selected = [ui.arenaA, ui.arenaB].map((select) => ({ id:select.value, label:select.selectedOptions[0].textContent }));
  ui.arenaRun.disabled = true;
  ui.arenaRun.textContent = "Running…";
  ui.arenaForm.classList.add("running");
  ui.arenaResult.innerHTML = '<div class="arena-skeleton" aria-hidden="true"><i></i><i></i><i></i></div>';
  ui.arenaStatus.dataset.state = "running";
  ui.arenaStatus.textContent = "Running duplicate deals…";
  try {
    const response = await fetch("/api/arena", {
      method:"POST", headers:{ "Content-Type":"application/json" },
      body:JSON.stringify({ a:selected[0].id, b:selected[1].id, hands:Number(ui.arenaHands.value), seed:Number(ui.arenaSeed.value) }),
    });
    const report = await response.json();
    if (!response.ok) throw new Error(report.error || "Match failed");
    renderArenaReport(report, selected);
    const interval = report.a.ci95_bb_per_100;
    const conclusion = !interval ? "Run more pairs for an interval." : interval[0] > 0 ? "A leads in this match." : interval[1] < 0 ? "B leads in this match." : "No clear winner at 95% confidence.";
    ui.arenaStatus.dataset.state = "done";
    ui.arenaStatus.textContent = `${report.hands.toLocaleString()} hands · ${report.duplicate_pairs.toLocaleString()} duplicate deals · ${report.samples} equity samples · ${report.elapsed_seconds.toFixed(2)}s. ${conclusion}`;
  } catch (error) {
    ui.arenaResult.replaceChildren();
    ui.arenaStatus.dataset.state = "error";
    ui.arenaStatus.textContent = error.message;
  } finally {
    ui.arenaRun.disabled = false;
    ui.arenaRun.textContent = "Run match";
    ui.arenaForm.classList.remove("running");
  }
});

const escapeHtml = (text) => String(text).replace(/[&<>"']/g, (char) => `&#${char.charCodeAt(0)};`);
const signed = (number) => `${number > 0 ? "+" : ""}${number.toFixed(2)}`;

// A verdict, A's win rate with its 95% interval around zero, and the full numbers.
function renderArenaReport(report, selected) {
  const interval = report.a.ci95_bb_per_100;
  const rate = report.a.bb_per_100;
  const leader = !interval ? "none" : interval[0] > 0 ? "a" : interval[1] < 0 ? "b" : "none";
  const names = selected.map((item) => escapeHtml(item.label));
  const headline = leader === "a" ? `${names[0]} leads` : leader === "b" ? `${names[1]} leads` : interval ? "No clear winner" : "Too few deals to call";
  const span = Math.max(1, Math.abs(rate), ...(interval || []).map(Math.abs)) * 1.15;
  const x = (value) => 50 + value / span * 50;
  const intervalText = interval ? `${signed(interval[0])} to ${signed(interval[1])}` : "not enough pairs";
  const pointShift = x(rate) > 82 ? "-100%" : x(rate) < 18 ? "0%" : "-50%";
  const range = interval
    ? `<span class="ci-range" style="left:${x(interval[0])}%;width:${x(interval[1]) - x(interval[0])}%" title="95% interval ${intervalText} BB/100"></span>` : "";
  const coverage = (c) => `${(c.decisions ? c.trained / c.decisions * 100 : 0).toFixed(1)}%<small>${c.trained.toLocaleString()} / ${c.decisions.toLocaleString()}`
    + `${c.translated_actions ? ` · ${c.translated_actions.toLocaleString()} translated` : ""}${c.off_tree_decisions ? ` · ${c.off_tree_decisions.toLocaleString()} off-tree` : ""}</small>`;
  const rows = [report.a, report.b].map((agent, index) => {
    const cells = [
      ["Checkpoint", `<b class="side-badge">${"AB"[index]}</b>${names[index]}`],
      ["Net BB", signed(agent.net_bb)],
      ["BB/100", signed(agent.bb_per_100)],
      ["95% interval", agent.ci95_bb_per_100 ? `${signed(agent.ci95_bb_per_100[0])} to ${signed(agent.ci95_bb_per_100[1])}` : "not enough pairs"],
      ["Wins / losses / ties", `${agent.wins.toLocaleString()} / ${agent.losses.toLocaleString()} / ${agent.ties.toLocaleString()}`],
      ["Trained decisions", coverage(agent.coverage)],
    ];
    return `<tr class="side-${"ab"[index]}">${cells.map(([label, value]) => `<td data-label="${label}">${value}</td>`).join("")}</tr>`;
  }).join("");
  ui.arenaResult.innerHTML = `
    <div class="arena-verdict panel-card" data-leader="${leader}">
      <div class="verdict-copy">
        <span class="eyebrow">Result</span>
        <strong>${headline}</strong>
        <span>A ${signed(rate)} BB/100 · 95% interval ${intervalText}</span>
      </div>
      <div class="ci-chart" role="img" aria-label="Checkpoint A wins ${rate.toFixed(2)} BB per 100 hands; 95% interval ${intervalText}">
        <div class="ci-track">
          <span class="ci-zero"></span>${range}
          <span class="ci-point" style="left:${x(rate)}%" title="${signed(rate)} BB/100"><em style="translate:${pointShift} 0">${signed(rate)}</em></span>
        </div>
        <div class="ci-axis"><span>B ahead</span><span>0</span><span>A ahead</span></div>
      </div>
    </div>
    <table>
      <thead><tr><th>Checkpoint</th><th>Net BB</th><th>BB/100</th><th>95% interval</th><th>Wins / losses / ties</th><th>Trained decisions</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}
[ui.rangePosition, ui.rangeStack, ui.rangeHistory, ui.rangeSize].forEach((filter, index) => filter.addEventListener("change", () => {
  populateRangeFilters(index + 1);
  renderRange();
}));
document.querySelectorAll("[data-range-action]").forEach((button) => button.addEventListener("click", () => {
  rangeMode = button.dataset.rangeAction;
  document.querySelectorAll("[data-range-action]").forEach((item) => item.classList.toggle("active", item === button));
  renderRange();
}));
ui.advancedRaises.addEventListener("change", renderRange);
const handCell = (event) => event.target.closest?.(".range-cell:not(.missing)");
ui.rangeGrid.addEventListener("mouseover", (event) => { const cell = handCell(event); if (cell) renderHandDetail(rangeInfo.get(cell.dataset.hand)); });
ui.rangeGrid.addEventListener("focusin", (event) => { const cell = handCell(event); if (cell) renderHandDetail(rangeInfo.get(cell.dataset.hand)); });
ui.rangeGrid.addEventListener("mouseleave", () => renderHandDetail(rangeInfo.get(selectedHand)));
ui.rangeGrid.addEventListener("click", (event) => {
  const cell = handCell(event);
  if (!cell) return;
  selectedHand = cell.dataset.hand;
  ui.rangeGrid.querySelectorAll(".range-cell.selected").forEach((item) => item.classList.remove("selected"));
  cell.classList.add("selected");
  renderHandDetail(rangeInfo.get(selectedHand));
});
document.querySelectorAll(".session-popover button").forEach((button) => button.addEventListener("click", () => { $("sessionMenu").open = false; }));
document.addEventListener("click", (event) => {
  if (!$("sessionMenu").contains(event.target)) $("sessionMenu").open = false;
});
function activateTab(button) {
  document.querySelectorAll("[data-tab]").forEach((tab) => {
    const selected = tab === button;
    tab.classList.toggle("active", selected);
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => panel.classList.toggle("hidden", panel.id !== button.dataset.tab));
  history.replaceState(null, "", `#${button.dataset.tab}`);
}
document.querySelectorAll("[data-tab]").forEach((button) => button.addEventListener("click", () => activateTab(button)));
document.querySelector(".view-tabs").addEventListener("keydown", (event) => {
  if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
  event.preventDefault();
  const tabs = [...document.querySelectorAll("[data-tab]")];
  const index = tabs.indexOf(document.activeElement);
  const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : (index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
  activateTab(tabs[next]);
  tabs[next].focus();
});
const linkedTab = document.querySelector(`[data-tab="${location.hash.slice(1)}"]`);
if (linkedTab) activateTab(linkedTab);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") $("sessionMenu").open = false;
  if (event.target.matches("input, select, textarea") || $("gameplayPanel").classList.contains("hidden") || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.key.toLowerCase() === "f" && !ui.foldButton.disabled) ui.foldButton.click();
  if (event.key.toLowerCase() === "c" && !ui.callButton.disabled) ui.callButton.click();
  if (event.key.toLowerCase() === "r" && !ui.raiseButton.disabled) ui.raiseButton.click();
});

function updateModelStatus() {
  if (modelRequest) return;
  // Counts come from the loaded export; the current hand retains its own policy.
  ui.modelStatus.lastChild.textContent = activeNodeset
    ? ` ${activeNodeset.label} · ${activeNodeset.nodeCount.toLocaleString()} nodes${game && game.nodeset?.id !== activeNodeset.id ? " · applies next hand" : ""}`
    : " Heuristic strategy";
}

async function loadNodeset(id) {
  const selected = nodesets.find((item) => item.id === id);
  if (!selected) return;
  modelRequest?.abort();
  const request = new AbortController();
  modelRequest = request;
  ui.nodesetSelect.setAttribute("aria-busy", "true");
  ui.modelStatus.lastChild.textContent = ` Loading ${selected.label}…`;
  try {
    const [preflopNodes, postflopNodes] = await Promise.all([selected.preflop, selected.postflop].map(async (path) => {
      const response = await fetch(path, { signal:request.signal });
      if (!response.ok) throw new Error("Strategy unavailable");
      return response.json();
    }));
    const nextPostflop = new PostflopStrategy(postflopNodes);
    if (modelRequest !== request) return;
    model = preflopNodes;
    postflopStrategy = nextPostflop;
    activeNodeset = { ...selected, nodeCount:selected.totalNodes ?? Object.keys(preflopNodes).length + Object.keys(postflopNodes).length };
    ui.nodesetSelect.value = id;
    ui.modelStatus.classList.add("ready");
    initializeRangeExplorer();
    try { localStorage.setItem(NODESET_STORAGE_KEY, id); } catch (_) { /* Selection still works without storage. */ }
  } catch (error) {
    if (modelRequest !== request) return;
    ui.nodesetSelect.value = activeNodeset?.id || "bundled";
    ui.modelStatus.lastChild.textContent = ` Could not load ${selected.label}.${activeNodeset ? ` Still using ${activeNodeset.label}.` : " Using heuristics."}`;
    if (!activeNodeset) ui.rangeGrid.innerHTML = '<p class="range-error">The trained strategy could not be loaded.</p>';
    console.warn("Nodeset could not be loaded:", error);
  } finally {
    if (modelRequest === request) {
      modelRequest = null;
      ui.nodesetSelect.removeAttribute("aria-busy");
      if (activeNodeset?.id === id) updateModelStatus();
    }
  }
}

let localCatalog = false;
try {
  const response = await fetch("/api/nodesets", { cache:"no-store" });
  if (response.ok) {
    nodesets.push(...await response.json());
    localCatalog = true;
    ui.arenaRun.disabled = false;
    ui.arenaStatus.textContent = "Choose two checkpoints to compare.";
  }
} catch (_) { /* Hosted builds provide a static checkpoint catalog below. */ }
if (!localCatalog) {
  try {
    const response = await fetch("/nodesets.json");
    if (response.ok) {
      nodesets.push(...await response.json());
      ui.arenaRun.disabled = false;
      ui.arenaHands.max = "100000";
      ui.arenaStatus.textContent = "Choose two checkpoints to compare. Up to 100,000 hands per match.";
    }
  } catch (_) { /* Older static builds still offer V1. */ }
}
ui.nodesetSelect.replaceChildren(...nodesets.map((item) => new Option(item.label, item.id)));
const arenaChoices = [...nodesets, { id:"baseline:random", label:"Random legal bet sizes" }, { id:"baseline:call", label:"Always check/call" }, { id:"baseline:pot", label:"Random actions with pot bets" }];
for (const select of [ui.arenaA, ui.arenaB]) select.replaceChildren(...arenaChoices.map((item) => new Option(item.label, item.id)));
const latest = nodesets.reduce((best, item) => (item.iterations || 0) > (best?.iterations || 0) ? item : best, null);
if (latest) {
  ui.arenaA.value = latest.id;
  ui.arenaB.value = nodesets.find((item) => item.id !== latest.id && item.iterations && item.iterations !== latest.iterations)?.id || "bundled";
}
ui.nodesetSelect.disabled = nodesets.length < 2;
let selectedId = "bundled";
try { selectedId = localStorage.getItem(NODESET_STORAGE_KEY) || selectedId; } catch (_) { /* Use the bundled default. */ }
await loadNodeset(nodesets.some((item) => item.id === selectedId) ? selectedId : "bundled");
if (!activeNodeset && selectedId !== "bundled") await loadNodeset("bundled");
newHand();
