import assert from "node:assert/strict";
import { mkdir, readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { resolve, extname } from "node:path";
import { chromium } from "playwright";

const root = resolve("public");
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json" };
const server = createServer(async (req, res) => {
  const pathname = new URL(req.url, "http://localhost").pathname;
  const path = resolve(root, `.${pathname === "/" ? "/index.html" : pathname}`);
  try {
    if (!path.startsWith(`${root}/`)) throw new Error("Invalid path");
    const contents = await readFile(path);
    res.writeHead(200, { "Content-Type": types[extname(path)] || "application/octet-stream" });
    res.end(contents);
  } catch {
    res.writeHead(404); res.end();
  }
});
const browser = await chromium.launch();
await new Promise((done) => server.listen(0, "127.0.0.1", done));
const url = `http://127.0.0.1:${server.address().port}`;
await mkdir("artifacts", { recursive: true });
const errors = [];

async function pageFor(options = {}) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 960 }, ...options });
  page.on("pageerror", (error) => errors.push(error.message));
  return page;
}
async function waitForMove(page) {
  await page.waitForFunction(() => !document.getElementById("callButton").disabled);
}
// Wait for every card, chip, and tag animation that ends on its own.
async function settle(page) {
  await page.waitForFunction(() => document.getAnimations().every((animation) => animation.playState !== "running" || animation.effect.getComputedTiming().endTime === Infinity));
}
async function assertFits(page) {
  await settle(page);
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "The page must not scroll horizontally");
  for (const button of await page.locator('.view-tab, #sessionMenu summary, .actions button').all()) {
    const box = await button.boundingBox();
    assert.ok(box.width >= 44 && box.height >= 44, "Action and sizing buttons have comfortable touch targets");
  }
  for (const id of ["agentSeat", "userSeat", "potLabel"]) {
    const box = await page.locator(`#${id}`).boundingBox();
    assert.ok(box.x >= 0 && box.x + box.width <= page.viewportSize().width, `${id} must stay inside the viewport`);
  }
  // Top to bottom, nothing on the felt may overlap.
  const rows = await page.evaluate(() => ["agentCards", "agentBet", "potLabel", "board", "userBet", "userCards"].map((id) => {
    const { top, bottom } = document.getElementById(id).getBoundingClientRect();
    return { id, top, bottom };
  }));
  rows.slice(1).forEach((row, index) => assert.ok(rows[index].bottom <= row.top + 1, `${rows[index].id} must not overlap ${row.id}`));
}
async function screenshot(page, name) {
  await page.screenshot({ path: `artifacts/${name}.png`, fullPage: true });
}
async function forceCalls(page, weights = [0, 1, 0, 50_000]) {
  for (const file of ["preflop-model.json", "postflop-model.json"]) {
    const nodes = JSON.parse(await readFile(`public/${file}`, "utf8"));
    for (const key of Object.keys(nodes)) nodes[key] = weights;
    await page.route(`**/${file}`, (route) => route.fulfill({ json: nodes }));
  }
}

try {
  // Load the real model first, to catch import and initialization regressions.
  const smoke = await pageFor();
  await smoke.goto(url);
  await smoke.waitForFunction(() => document.querySelectorAll("#userCards .card:not(.back)").length === 2);
  assert.equal(await smoke.locator("#gameplayPanel h1, #gameplayPanel h2").count(), 0);
  assert.equal(await smoke.locator("#agentCards .back").count(), 2);
  assert.equal(await smoke.locator("#agentCards .card-face").count(), 0, "Hidden cards carry no rank or suit");
  assert.equal(await smoke.locator("#board .board-slot").count(), 5);
  assert.equal(await smoke.locator("#modelStatus.ready").count(), 1);
  assert.equal(await smoke.locator("#advancedRaises").isDisabled(), true, "Legacy models do not invent a raise split");
  assert.equal(await smoke.locator("#pokerTable #potLabel").count(), 1, "The pot sits on the felt");
  assert.equal(await smoke.locator(".brand strong").textContent(), "Lard Plays Poker");
  await assertFits(smoke);
  await screenshot(smoke, "table-desktop");
  await smoke.close();

  // Switching updates Study now and Play next hand, and a failed load is atomic.
  const switching = await pageFor();
  await switching.clock.install({ time: new Date("2026-10-04T12:00:00Z") });
  await switching.clock.pauseAt(new Date("2026-10-04T12:00:01Z"));
  await switching.addInitScript(() => { Math.random = () => .5; });
  await forceCalls(switching);
  const raisedPreflop = JSON.parse(await readFile("public/preflop-model.json", "utf8"));
  const raisedPostflop = JSON.parse(await readFile("public/postflop-model.json", "utf8"));
  for (const nodes of [raisedPreflop, raisedPostflop]) for (const key of Object.keys(nodes)) nodes[key] = [0, 0, 1, 50_000];
  await switching.route("**/api/nodesets", (route) => route.fulfill({ json:[
    { id:"raising", label:"Test raising", preflop:"/raising-pre.json", postflop:"/raising-post.json" },
    { id:"sparse", label:"Test sparse", preflop:"/sparse-pre.json", postflop:"/raising-post.json" },
    { id:"broken", label:"Unavailable", preflop:"/raising-pre.json", postflop:"/missing-post.json" },
  ] }));
  await switching.route("**/raising-pre.json", (route) => route.fulfill({ json:raisedPreflop }));
  await switching.route("**/raising-post.json", (route) => route.fulfill({ json:raisedPostflop }));
  await switching.route("**/missing-post.json", (route) => route.fulfill({ status:500 }));
  await switching.route("**/sparse-pre.json", (route) => route.fulfill({ json:{
    "AKo|SB|deep|root|~2.0bb raise|7":[0, 0, 1, 999],
    "AAo|SB|deep|root|~2.0bb raise|7":[0, 0, 1, 1000],
    "KKo|SB|deep|root|~2.0bb raise|3":[1, 0, 0, 600],
    "KKo|SB|deep|root|~2.0bb raise|7":[0, 0, 1, 600],
    "QQo|SB|deep|root|~2.0bb raise|3":[1, 0, 0, 999],
    "QQo|SB|deep|root|~2.0bb raise|7":[0, 0, 1, 1000],
    "22o|SB|deep|root|~2.0bb raise":[0, 1, 0, 999],
    "33o|SB|deep|root|~2.0bb raise":[0, 1, 0, 1000],
  } }));
  let arenaRequest;
  await switching.route("**/api/arena", (route) => {
    arenaRequest = JSON.parse(route.request().postData());
    const agent = { net_bb:0, bb_per_100:0, ci95_bb_per_100:[-1, 1], wins:10, losses:10, ties:0, coverage:{ decisions:100, trained:90 } };
    return route.fulfill({ json:{ hands:20, duplicate_pairs:10, samples:3, elapsed_seconds:.01, a:agent, b:agent } });
  });
  await switching.goto(url);
  await switching.waitForSelector("#modelStatus.ready", { state:"attached" });
  await switching.locator("#sessionMenu summary").click();
  await switching.selectOption("#nodesetSelect", "raising");
  await switching.waitForFunction(() => !document.getElementById("nodesetSelect").hasAttribute("aria-busy"));
  assert.match(await switching.locator("#modelStatus").textContent(), /applies next hand/);
  await switching.locator("#studyTab").click();
  assert.equal(await switching.locator("#rangeRaise").textContent(), "100.0%");
  await switching.locator("#sessionMenu summary").click();
  await switching.selectOption("#nodesetSelect", "broken");
  await switching.waitForFunction(() => !document.getElementById("nodesetSelect").hasAttribute("aria-busy"));
  assert.equal(await switching.locator("#nodesetSelect").inputValue(), "raising");
  assert.equal(await switching.locator("#rangeRaise").textContent(), "100.0%");
  assert.match(await switching.locator("#modelStatus").textContent(), /Still using Test raising/);
  await switching.selectOption("#nodesetSelect", "sparse");
  await switching.waitForFunction(() => !document.getElementById("nodesetSelect").hasAttribute("aria-busy"));
  for (const hand of ["AKo", "KK", "22"]) {
    const cell = switching.locator(`#rangeGrid [aria-label^="${hand} "]`);
    assert.equal(await cell.isDisabled(), true, `${hand} is below 1,000 visits per node`);
    assert.match(await cell.getAttribute("class"), /sparse/);
    assert.equal(await cell.locator("small").textContent(), "—");
  }
  for (const hand of ["AA", "QQ", "33"]) {
    assert.equal(await switching.locator(`#rangeGrid [aria-label^="${hand} "]`).isDisabled(), false, "Exactly 1,000 visits is visible");
  }
  assert.match(await switching.locator('#rangeGrid [aria-label^="QQ "]').getAttribute("aria-label"), /Raise 100.0%/, "Sparse masks are excluded before aggregation");
  await switching.selectOption("#nodesetSelect", "raising");
  await switching.waitForFunction(() => !document.getElementById("nodesetSelect").hasAttribute("aria-busy"));
  await switching.locator("#playTab").click();
  await switching.locator("#callButton").click();
  await switching.clock.runFor(4100);
  assert.equal(await switching.locator("#street").textContent(), "Flop", "The existing hand keeps its call policy");
  assert.match(await switching.locator("#lastAction").textContent(), /checks/, "Postflop also keeps the previous model");
  await switching.locator("#sessionMenu summary").click();
  await switching.locator("#newHandTop").click();
  await switching.clock.runFor(2100);
  assert.match(await switching.locator("#lastAction").textContent(), /raises/, "The next hand uses the selected model");
  await switching.reload();
  await switching.waitForSelector("#modelStatus.ready", { state:"attached" });
  assert.equal(await switching.locator("#nodesetSelect").inputValue(), "raising", "Selection survives reload");
  await switching.setViewportSize({ width:320, height:568 });
  await switching.locator("#sessionMenu summary").click();
  const picker = await switching.locator("#nodesetSelect").boundingBox();
  assert.ok(picker.x >= 0 && picker.x + picker.width <= 320, "The selector fits on a phone");
  await switching.locator("#arenaTab").click();
  await switching.selectOption("#arenaA", "raising");
  await switching.selectOption("#arenaB", "sparse");
  await switching.locator("#arenaHands").fill("20");
  await switching.locator("#arenaSeed").fill("9");
  await switching.locator("#arenaRun").click();
  await switching.waitForSelector("#arenaResult tbody tr");
  assert.deepEqual(arenaRequest, { a:"raising", b:"sparse", hands:20, seed:9 });
  assert.equal(await switching.locator("#arenaResult tbody tr").count(), 2);
  assert.match(await switching.locator("#arenaStatus").textContent(), /No clear winner/);
  assert.equal(await switching.locator("#arenaRun").isDisabled(), false);
  assert.ok(await switching.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Arena fits on a phone");
  await switching.close();

  // Native V5 uses five actions, sends visible cards/history, and ignores stale replies.
  const native = await pageFor();
  await native.clock.install({ time: new Date("2026-10-04T12:00:00Z") });
  await native.clock.pauseAt(new Date("2026-10-04T12:00:01Z"));
  await native.addInitScript(() => {
    Math.random = () => .5;
    localStorage.setItem("lard-plays-poker-nodeset", "v5");
  });
  await native.route("**/api/nodesets", (route) => route.fulfill({ json:[
    { id:"v5", label:"Native V5", native:true, totalNodes:12345, preflop:"/v5-pre.json", postflop:"/v5-post.json" },
    { id:"call-only-v5", label:"Native without raises", native:true, preflop:"/v5-call-only.json", postflop:"/v5-post.json" },
  ] }));
  await native.route("**/v5-call-only.json", (route) => route.fulfill({ json:{
    "AAo|SB|deep|root|~2.0bb raise|7":[0, 1, 0, 1000, 0, 0, 0],
  } }));
  await native.route("**/v5-pre.json", (route) => route.fulfill({ json:{
    "AKo|SB|deep|root|~2.0bb raise|7":[.1, .2, .7, 1000, .14, .21, .35],
    "AAo|SB|deep|root|~2.0bb raise|7":[0, 1, 0, 1000, 0, 0, 0],
    "KKo|SB|deep|root|~2.0bb raise|7":[0, 0, 1, 999, 1, 0, 0],
  } }));
  await native.route("**/v5-post.json", (route) => route.fulfill({ json:{} }));
  const nativeRequests = [];
  let delayedRoute;
  await native.route("**/api/decision", (route) => {
    nativeRequests.push(JSON.parse(route.request().postData()));
    if (nativeRequests.length === 2) { delayedRoute = route; return; }
    if (nativeRequests.length === 3) return route.fulfill({ status:500, json:{ error:"Test unavailable model" } });
    return route.fulfill({ json:{ weights:[0, 0, 1, 0, 0], trained:true, visits:4000, bucket:1, history:"42" } });
  });
  await native.goto(url);
  await native.waitForSelector("#modelStatus.ready", { state:"attached" });
  assert.match(await native.locator("#modelStatus").textContent(), /12,345 nodes/);
  assert.match(await native.locator("#spotCoverage").textContent(), /Raise combines small, pot, and all-in/);
  await native.locator("#studyTab").click();
  await native.locator("#advancedRaises").check();
  await native.locator('[data-range-action="raise"]').click();
  assert.equal(await native.locator("#raiseBreakdown").isVisible(), true);
  assert.equal(await native.locator("#rangeSmallRaise").textContent(), "20.0%");
  assert.equal(await native.locator("#rangePotRaise").textContent(), "30.0%");
  assert.equal(await native.locator("#rangeAllIn").textContent(), "50.0%");
  assert.equal(await native.locator("#rangeRaise").textContent(), "46.7%", "Conditional raise shares preserve overall frequency");
  const advancedHand = native.locator('#rangeGrid [aria-label^="AKo "]');
  assert.match(await advancedHand.getAttribute("aria-label"), /Small 20.0%, Pot 30.0%, All-in 50.0%/);
  assert.match(await advancedHand.getAttribute("style"), /#c3963d.*#cc5558.*#ac8cdb/);
  assert.equal(await advancedHand.locator("small").textContent(), "70%", "The Raise view labels total raise frequency");
  assert.match(await native.locator('#rangeGrid [aria-label^="AA "]').getAttribute("aria-label"), /No raises/);
  assert.equal(await native.locator('#rangeGrid [aria-label^="KK "]').isDisabled(), true, "Sparse raise splits remain excluded");
  await advancedHand.click();
  assert.match(await native.locator("#rangeDetail").textContent(), /Among raises/);
  await native.setViewportSize({ width:390, height:844 });
  assert.ok(await native.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  const raiseToggle = await native.locator(".advanced-raise-option").boundingBox();
  assert.ok(raiseToggle.x >= 0 && raiseToggle.x + raiseToggle.width <= 390, "The advanced toggle stays visible on a phone");
  await screenshot(native, "study-advanced-raises-phone");
  await native.setViewportSize({ width:1440, height:960 });
  await screenshot(native, "study-advanced-raises");
  await native.locator("#sessionMenu summary").click();
  await native.selectOption("#nodesetSelect", "call-only-v5");
  await native.waitForFunction(() => !document.getElementById("nodesetSelect").hasAttribute("aria-busy"));
  for (const id of ["rangeSmallRaise", "rangePotRaise", "rangeAllIn"]) {
    assert.equal(await native.locator(`#${id}`).textContent(), "—", "No raises has no conditional distribution");
  }
  await native.locator("#advancedRaises").uncheck();
  assert.equal(await native.locator("#raiseBreakdown").isVisible(), false);
  await native.locator("#advancedRaises").check();
  await native.locator("#sessionMenu summary").click();
  await native.selectOption("#nodesetSelect", "bundled");
  await native.waitForFunction(() => !document.getElementById("nodesetSelect").hasAttribute("aria-busy"));
  assert.equal(await native.locator("#advancedRaises").isDisabled(), true);
  assert.equal(await native.locator("#advancedRaises").isChecked(), false);
  assert.equal(await native.locator("#raiseBreakdown").isVisible(), false);
  await native.selectOption("#nodesetSelect", "v5");
  await native.waitForFunction(() => !document.getElementById("nodesetSelect").hasAttribute("aria-busy"));
  await native.locator("#sessionMenu summary").click();
  assert.doesNotMatch(await advancedHand.getAttribute("aria-label"), /Among raises/);
  await native.locator("#playTab").click();
  await native.locator("#raiseSlider").fill("3.5");
  assert.equal(await native.locator("#raiseInput").inputValue(), "3.5", "The typed size follows the slider");
  await native.locator("#raiseButton").click();
  assert.equal(await native.locator("#raiseInput").isDisabled(), true, "Sizes can't be typed on Lard's turn");
  await native.clock.runFor(2100);
  await native.waitForFunction(() => document.getElementById("lastAction").textContent.includes("Lard raises"));
  assert.match(await native.locator("#lastAction").textContent(), /10.5 BB/);
  assert.deepEqual(nativeRequests[0].history, [[2, 1.25, 0]], "Human sizes translate using pot after call");
  assert.equal(nativeRequests[0].hero.length, 2);
  assert.deepEqual(nativeRequests[0].board, []);
  assert.deepEqual(Object.keys(nativeRequests[0]).sort(), ["actor", "board", "hero", "history", "nodeset", "street"]);
  await native.locator("#callButton").click();
  await native.clock.runFor(2100);
  assert.ok(delayedRoute);
  assert.equal(nativeRequests[1].board.length, 3);
  assert.equal(nativeRequests[1].history.length, 3, "History includes both raises and the call");
  await native.locator("#sessionMenu summary").click();
  await native.locator("#newHandTop").click();
  await delayedRoute.fulfill({ json:{ weights:[0, 0, 0, 0, 1], trained:true, visits:4000 } });
  await native.waitForTimeout(20);
  assert.equal(await native.locator("#lastAction").textContent(), "Blinds posted", "An old reply cannot act in a new hand");
  await native.clock.runFor(2100);
  await native.waitForFunction(() => document.getElementById("lastAction").textContent.includes("Lard calls"));
  assert.match(await native.locator("#lastAction").textContent(), /0.5 BB/, "Native failure uses check/call");
  assert.equal(await native.locator("#callButton").isDisabled(), false);
  await native.close();

  // Force the trained action mix to check/call so every street is repeatable.
  const page = await pageFor();
  await page.addInitScript(() => { Math.random = () => .5; });
  await forceCalls(page);
  await page.goto(url);
  await waitForMove(page);
  assert.equal(await page.locator("#pot").textContent(), "1.5 BB");
  await page.locator("#callButton").click();
  assert.equal(await page.locator("#lastAction").textContent(), "You call 0.5 BB");
  assert.equal(await page.locator("#raiseSlider").isDisabled(), true, "Sizing must pause on the opponent's turn");
  assert.equal(await page.locator("#userTag").textContent(), "Call 0.5 BB");
  await page.waitForTimeout(140);
  await screenshot(page, "table-call-motion");
  await waitForMove(page);
  let playingTableHeight;
  for (const [street, count] of [["Flop", 3], ["Turn", 4], ["River", 5]]) {
    assert.equal(await page.locator("#street").textContent(), street);
    assert.equal(await page.locator("#board .card").count(), count);
    assert.equal(await page.locator("#board .board-slot").count(), 5 - count);
    assert.equal(await page.locator("#agentCards .back").count(), 2);
    if (street === "Flop") {
      await page.waitForTimeout(700);
      await screenshot(page, "table-flop");
      await page.setViewportSize({ width: 390, height: 844 });
      await page.waitForTimeout(300);
      await assertFits(page);
      await screenshot(page, "table-mobile");
      await page.setViewportSize({ width: 320, height: 568 });
      await page.waitForTimeout(300);
      await assertFits(page);
      assert.ok(await page.evaluate(() => document.documentElement.scrollHeight <= innerHeight), "Phone actions fit without scrolling");
      await screenshot(page, "table-small-phone");
      await page.setViewportSize({ width: 1440, height: 960 });
    }
    if (street === "River") {
      await page.setViewportSize({ width: 320, height: 568 });
      await page.waitForTimeout(700);
      await assertFits(page);
      await screenshot(page, "table-phone-river");
      await page.setViewportSize({ width: 1440, height: 960 });
    }
    playingTableHeight = (await page.locator("#tableScene").boundingBox()).height;
    await page.locator("#callButton").click();
    if (street !== "River") await waitForMove(page);
  }
  await page.waitForSelector("#finishedActions:not(.hidden)");
  assert.equal((await page.locator("#tableScene").boundingBox()).height, playingTableHeight, "Showdown must not resize the table mid-reveal");
  assert.equal(await page.locator("#agentCards .back").count(), 0);
  assert.equal(await page.locator("#agentCards .card-face").count(), 2, "Showdown turns Lard's cards over");
  const stacks = await page.locator("#userStack, #agentStack").allTextContents();
  assert.equal(stacks.reduce((sum, text) => sum + parseFloat(text), 0), 200, "Showdown conserves chips");
  await page.locator("#cancelNextHandButton").click();
  assert.equal(await page.locator("#nextHandCountdown").textContent(), "Auto-deal cancelled.");
  await settle(page);
  assert.ok(await page.locator('.seat-tag[data-kind="win"]').count() >= 1, "The winner is tagged at showdown");
  await screenshot(page, "table-showdown");

  // A new hand clears the table and moves the dealer button; raising moves chips.
  await page.locator("#newHandButton").click();
  await waitForMove(page);
  assert.equal(await page.locator("#handNumber").textContent(), "Hand 02");
  assert.equal(await page.locator("#userPosition").textContent(), "BB");
  assert.equal(await page.locator("#board .card").count(), 0);
  assert.equal(await page.locator("#agentSeat.is-dealer").count(), 1);
  await page.locator('[data-size="1"]').click();
  const target = await page.locator("#raiseOutput").textContent();
  await page.locator("#raiseButton").click();
  assert.equal(await page.locator("#userBet strong").textContent(), target);
  assert.equal(await page.locator("#lastAction").textContent(), `You raise to ${target}`);
  assert.equal(await page.locator("#userTag").textContent(), `Raise to ${target}`);
  await page.waitForTimeout(140);
  await screenshot(page, "table-raise-motion");
  await waitForMove(page);

  // Study still loads its full matrix and supports keyboard tab navigation.
  await page.locator("#studyTab").click();
  assert.equal(await page.locator("#rangeGrid .range-cell").count(), 169);
  await page.locator('[data-range-action="raise"]').click();
  await page.locator("#rangeGrid .range-cell:not(.missing)").first().click();
  assert.match(await page.locator("#rangeDetail").textContent(), /visits/);
  await screenshot(page, "table-study");
  await page.locator("#studyTab").focus();
  await page.keyboard.press("ArrowLeft");
  assert.equal(await page.locator("#playTab").getAttribute("aria-selected"), "true");

  // Test a fold with real controls and stop the automatic next deal.
  await page.locator("#sessionMenu summary").click();
  await page.locator("#newHandTop").click();
  await waitForMove(page);
  await page.keyboard.press("f");
  await page.waitForSelector("#finishedActions:not(.hidden)");
  assert.equal(await page.locator("#lastAction").textContent(), "won by fold");
  assert.equal(await page.locator("#userTag").textContent(), "Fold");
  assert.match(await page.locator("#agentTag").textContent(), /^Wins /);
  assert.equal(await page.locator("#userSeat.mucked").count(), 1);
  await page.locator("#cancelNextHandButton").click();
  // Interrupt the fold/payout; the next hand must clear every old motion.
  await page.locator("#newHandButton").click();
  await waitForMove(page);
  await settle(page);
  assert.equal(await page.locator("#board .card").count(), 0);
  assert.equal(await page.locator("#agentCards .back").count(), 2);
  assert.equal(await page.locator(".seat.mucked, .seat.hand-winner").count(), 0);
  assert.equal(await page.locator("#userTag").textContent(), "");
  await screenshot(page, "table-after-interrupted-fold");
  // Full-stack transfers and the automatic runout must conserve the bankroll.
  await page.setViewportSize({ width: 320, height: 568 });
  const phoneTableHeight = (await page.locator("#tableScene").boundingBox()).height;
  await page.locator('[data-size="allin"]').click();
  await page.locator("#raiseButton").click();
  await page.waitForSelector("#finishedActions:not(.hidden)");
  await page.locator("#cancelNextHandButton").click();
  await settle(page);
  assert.equal((await page.locator("#tableScene").boundingBox()).height, phoneTableHeight, "Phone controls must keep the scene stable through showdown");
  const allInStacks = await page.locator("#userStack, #agentStack").allTextContents();
  assert.equal(allInStacks.reduce((sum, text) => sum + parseFloat(text), 0), 200);
  assert.equal(await page.locator("#board .card").count(), 5);
  await screenshot(page, "table-all-in");
  await page.close();

  // A quick check must not redeal cards already on the felt; a new hand must clear an old reveal.
  const motion = await pageFor();
  await motion.clock.install({ time: new Date("2026-10-03T12:00:00Z") });
  await motion.clock.pauseAt(new Date("2026-10-03T12:00:01Z"));
  await motion.addInitScript(() => {
    Math.random = () => .5;
    localStorage.setItem("lard-plays-poker-progress-v1", JSON.stringify({ handNumber: 1, bankroll: [100, 100] }));
  });
  await forceCalls(motion);
  await motion.goto(url);
  await motion.clock.runFor(2100);
  await motion.locator("#callButton").click(); // Check the big blind and deal the flop.
  await motion.clock.runFor(60);
  await motion.locator("#board .card").evaluateAll((cards) => cards.forEach((card) => { card.dataset.probe = "flop"; }));
  await motion.locator("#callButton").click(); // Check again while those cards are moving.
  await motion.clock.runFor(2100);
  assert.equal(await motion.locator("#board .card").count(), 4);
  assert.equal(await motion.locator('#board .card[data-probe="flop"]').count(), 3, "The flop stays put while the turn is dealt");
  await screenshot(motion, "table-turn-deal");
  await motion.locator("#callButton").click(); // Check the turn.
  await motion.clock.runFor(2100);
  await motion.locator("#callButton").click(); // Check the river; Lard checks behind.
  await motion.clock.runFor(2100);
  await motion.waitForSelector("#finishedActions:not(.hidden)");
  assert.equal(await motion.locator("#agentCards .card-face").count(), 2);
  await screenshot(motion, "table-reveal-motion");
  await motion.locator("#cancelNextHandButton").click();
  await motion.locator("#newHandButton").click();
  assert.equal(await motion.locator("#board .card").count(), 0);
  assert.equal(await motion.locator("#agentCards .back").count(), 2);
  assert.equal(await motion.locator(".seat.hand-winner, .seat-tag[data-kind=\"win\"]").count(), 0);
  assert.equal(await motion.locator("#pokerTable").evaluate((table) => table.style.getPropertyValue("--settle")), "0ms");
  await motion.close();

  // Reduced motion still ends every animation, so bets clear. A folded Lard hand stays face down.
  const reduced = await pageFor({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" });
  await forceCalls(reduced, [1, 0, 0, 50_000]);
  await reduced.goto(url);
  await waitForMove(reduced);
  // A typed raise is clamped to the legal range and Enter submits it.
  await reduced.locator("#raiseInput").fill("500");
  assert.equal(await reduced.locator("#raiseOutput").textContent(), "100 BB");
  assert.equal(await reduced.locator(".raise-amount.out-of-range").count(), 1);
  await reduced.locator("#raiseInput").fill("1");
  assert.equal(await reduced.locator("#raiseOutput").textContent(), "2 BB");
  await reduced.locator("#raiseInput").fill("7.3");
  assert.equal(await reduced.locator("#raiseOutput").textContent(), "7.3 BB");
  assert.equal(await reduced.locator(".raise-amount.out-of-range").count(), 0);
  await reduced.locator("#raiseInput").press("Enter");
  await reduced.waitForSelector("#finishedActions:not(.hidden)");
  await reduced.locator("#cancelNextHandButton").click();
  await settle(reduced);
  assert.equal(await reduced.locator("#userBet.hidden, #agentBet.hidden").count(), 2, "Collected bets leave the felt");
  assert.equal(await reduced.locator("#agentCards .back").count(), 2, "A folded hand stays face down");
  assert.equal(await reduced.locator("#agentCards .card-face").count(), 0);
  assert.equal(await reduced.locator("#agentSeat.mucked").count(), 1);
  assert.equal(await reduced.locator("#agentTag").textContent(), "Fold");
  assert.match(await reduced.locator("#userTag").textContent(), /^Wins 8.3 BB/);
  await assertFits(reduced);
  await screenshot(reduced, "table-reduced-motion-fold");
  await reduced.close();
  assert.deepEqual(errors, [], "No uncaught browser errors");
  console.log("Browser checks passed: all streets, bets, showdown, folds, study, mobile, motion, and reduced motion.");
} finally {
  await browser.close();
  server.close();
}
