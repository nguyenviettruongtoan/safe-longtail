const $ = (selector) => document.querySelector(selector);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
const number = (value, digits = 0) => value.toLocaleString("vi-VN", {minimumFractionDigits: digits, maximumFractionDigits: digits});
const picked = new Map();
let limit = "0.01";
let policy;
let latest = 0;

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error("Máy chủ không xử lý được yêu cầu");
  return response.json();
}

function bookRow(book) {
  const cover = el("div", {className: "cover", textContent: book.title.replace(/^(the|a|an) /i, "").slice(0, 2)});
  cover.style.background = `hsl(${(book.id * 47) % 360} 38% 36%)`;
  cover.setAttribute("aria-hidden", "true");
  const link = el("a", {textContent: book.title, target: "_blank", rel: "noopener",
    href: `https://www.goodreads.com/book/show/${book.goodreads}`});
  const body = el("div", {}, link);
  if (book.new) body.append(el("span", {className: "tag", textContent: "Mới thêm"}));
  body.append(el("div", {className: "meta", textContent: `${book.authors.split(",")[0]} · ${number(book.likes)} lượt thích`}));
  if (book.because.length) body.append(el("div", {className: "meta", textContent: `Vì bạn thích ${book.because.join("; ")}`}));
  return el("li", {className: "book"}, cover, body);
}

function column(title, count, books) {
  return el("div", {}, el("h2", {textContent: title}),
    el("p", {className: "sub", textContent: `${count}/10 cuốn thuộc nhóm ít phổ biến`}), el("ol", {}, ...books.map(bookRow)));
}

async function refresh() {
  $("#picked").replaceChildren(...[...picked.values()].map((book) => {
    const remove = el("button", {textContent: "×", ariaLabel: `Bỏ ${book.title}`, onclick: () => { picked.delete(book.id); refresh(); }});
    return el("span", {className: "chip"}, book.title, remove);
  }));
  const request = ++latest;
  if (picked.size < 3) {
    $("#note").textContent = "";
    $("#lists").replaceChildren(el("p", {className: "empty", textContent: `Chọn thêm ${3 - picked.size} cuốn để xem gợi ý.`}));
    return;
  }
  try {
    const result = await api("/api/recommend", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({liked: [...picked.keys()], limit})});
    if (request !== latest) return;
    $("#note").textContent = `Nhóm của bạn: ${result.group}. Mức đẩy: ${number(result.strength, 2)}. Giới hạn áp dụng cho trung bình của nhóm, không phải cho riêng từng người.`;
    $("#lists").replaceChildren(column("Danh sách gốc", result.tail_before, result.original),
      column("Sau khi thêm sách ít phổ biến", result.tail_after, result.adjusted));
  } catch (error) {
    $("#lists").replaceChildren(el("p", {className: "empty", textContent: error.message}));
  }
}

let timer;
$("#search").addEventListener("input", (event) => {
  clearTimeout(timer);
  timer = setTimeout(async () => {
    const query = event.target.value;
    const books = await api(`/api/search?q=${encodeURIComponent(query)}`);
    if (query !== $("#search").value) return;
    const rows = books.map((book) => el("li", {}, el("button", {textContent: `${book.title}, ${book.authors.split(",")[0]}`,
      onclick: () => { picked.set(book.id, book); $("#search").value = ""; $("#found").replaceChildren(); refresh(); }})));
    $("#found").replaceChildren(...(rows.length || !query.trim() ? rows : [el("li", {textContent: "Không tìm thấy sách"})]));
  }, 200);
});

const NS = "http://www.w3.org/2000/svg";
function shape(svg, tag, attributes, text) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  svg.append(node);
}
function canvas(target, width, height) {
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  target.replaceChildren(svg);
  return svg;
}

function drawLoss(metrics) {
  const curve = metrics.curves.penalty;
  const last = curve.strength.findIndex((s) => s > 0.8);
  const x = (s) => 50 + s / 0.8 * 400, y = (v) => 270 - (v + 0.01) / 0.08 * 240;
  const svg = canvas($("#loss"), 660, 310);
  for (const tick of [0, 0.02, 0.04, 0.06]) {
    shape(svg, "line", {x1: 50, x2: 450, y1: y(tick), y2: y(tick), stroke: tick ? "#e2dcd3" : "#6b645e"});
    shape(svg, "text", {x: 42, y: y(tick) + 4, "text-anchor": "end"}, number(tick, 2));
  }
  for (const tick of [0, 0.2, 0.4, 0.6, 0.8]) shape(svg, "text", {x: x(tick), y: 288, "text-anchor": "middle"}, number(tick, 1));
  shape(svg, "text", {x: 250, y: 306, "text-anchor": "middle"}, "Mức đẩy sách ít phổ biến");
  const lines = [...curve.group_loss.map((values, i) => [policy.groups[i], values, ["#9a3412", "#0f766e", "#4338ca"][i], ""]),
    ["Trung bình tất cả", curve.loss, "#1c1917", "5 4"]];
  for (const [name, values, color, dash] of lines) {
    const points = values.slice(0, last).map((v, i) => `${x(curve.strength[i])},${y(v)}`).join(" ");
    shape(svg, "polyline", {points, fill: "none", stroke: color, "stroke-width": 2.5, "stroke-dasharray": dash});
    const shift = name === "Trung bình tất cả" ? 12 : name === policy.groups[1] ? -4 : 4;
    shape(svg, "text", {x: 458, y: y(values[last - 1]) + shift, style: `fill:${color}`}, name);
  }
}

function drawViolation(metrics) {
  const result = metrics.simulation.penalty["0.01"]["3000"];
  const names = {naive_global: "Chọn theo trung bình, chung một mức", certified_global: "Kiểm định, chung một mức",
    naive_group: "Chọn theo trung bình, từng nhóm", certified_group: "Kiểm định từng nhóm (đề xuất)"};
  const svg = canvas($("#violation"), 420, 270);
  Object.entries(names).forEach(([key, label], i) => {
    const value = result[key].violates_a_group, top = 12 + i * 64;
    shape(svg, "text", {x: 0, y: top + 10}, label);
    shape(svg, "rect", {x: 0, y: top + 18, width: Math.max(2, 330 * value), height: 20, rx: 3, fill: key === "certified_group" ? "#0f766e" : "#c2b8ab"});
    shape(svg, "text", {x: 330 * value + 8, y: top + 33}, `${number(100 * value, 1)}%`);
  });
}

for (const button of document.querySelectorAll("nav button")) {
  button.onclick = () => document.querySelectorAll("nav button").forEach((other) => {
    other.setAttribute("aria-selected", String(other === button));
    $("#" + other.dataset.view).hidden = other !== button;
  });
}

async function start() {
  const data = await api("/api/metrics");
  policy = data.policy;
  $("#limits").replaceChildren(...Object.keys(policy.limits).map((value) => el("label", {},
    el("input", {type: "radio", name: "limit", value, checked: value === limit, onchange: () => { limit = value; refresh(); }}), Number(value).toLocaleString("vi-VN"))));
  const chosen = policy.limits["0.01"];
  $("#cards").replaceChildren(...[
    [number(data.metrics.likes), "lượt thích sách"], [number(data.metrics.users), "người đọc"],
    [`${number(100 * chosen.test_tail_before, 1)}% → ${number(100 * chosen.test_tail_after, 1)}%`, "sách ít phổ biến trong gợi ý, giới hạn 0,01"],
    [number(Math.max(...chosen.test_loss), 4), "mức giảm NDCG@10 của nhóm chịu thiệt nhất trên tập kiểm tra"],
  ].map(([value, label]) => el("div", {}, el("b", {textContent: value}), el("span", {textContent: label}))));
  drawLoss(data.metrics);
  drawViolation(data.metrics);
  refresh();
}
start().catch((error) => { $("#lists").textContent = error.message; });
