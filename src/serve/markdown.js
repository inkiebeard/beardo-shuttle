// Markdown to DOM nodes. Text only ever becomes text nodes, never HTML, and
// pictures are shown as links: loading one would tell its server something.
"use strict";

const Markdown = (() => {
  const FENCE = /^\s*(`{3,}|~{3,})\s*(\S*)/;
  const HEADING = /^(#{1,6})\s+(.*?)\s*#*$/;
  const RULE = /^\s*([-*_])(\s*\1){2,}\s*$/;
  const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
  const DIVIDER = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
  // Code first, so nothing inside it is read as anything else.
  const INLINE = new RegExp([
    "(`+)(.+?)\\1(?!`)",
    "!?\\[([^\\]]*)\\]\\(\\s*<?([^\\s)>]+)>?[^)]*\\)",
    "\\*\\*(.+?)\\*\\*",
    "__(.+?)__",
    "~~(.+?)~~",
    "\\*(?!\\s)(.+?)(?<!\\s)\\*",
    "(?<!\\w)_(?!\\s)(.+?)(?<!\\s)_(?!\\w)",
    "(https?://[^\\s<>]*[^\\s<>.,;:!?)\\]'\"])",
  ].join("|"), "gs");

  function make(tag, text) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function link(text, url) {
    if (!/^https?:\/\//i.test(url)) return document.createTextNode(text === url ? text : `${text} (${url})`);
    const a = make("a", text || url);
    a.href = url;
    a.title = url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    return a;
  }

  function inline(node, text) {
    let at = 0;
    for (const m of text.matchAll(INLINE)) {
      node.append(text.slice(at, m.index));
      at = m.index + m[0].length;
      const styled = [[m[5] ?? m[6], "strong"], [m[7], "del"], [m[8] ?? m[9], "em"]].find(([inner]) => inner !== undefined);
      if (m[2] !== undefined) node.append(make("code", m[2].trim() || m[2]));
      else if (m[4] !== undefined) node.append(link(m[3], m[4]));
      else if (styled) node.append(inline(make(styled[1]), styled[0]));
      else node.append(link(m[10], m[10]));
    }
    node.append(text.slice(at));
    return node;
  }

  function cells(line) {
    const inner = line.trim().replace(/^\|/, "").replace(/(?<!\\)\|$/, "");
    return inner.split(/(?<!\\)\|/).map((cell) => cell.trim().replaceAll("\\|", "|"));
  }

  function table(head, divider, rows) {
    const aligns = cells(divider).map((c) => (c.endsWith(":") ? (c.startsWith(":") ? "center" : "right") : ""));
    const row = (tag, line) => {
      const tr = make("tr"), found = cells(line);
      cells(head).forEach((_, i) => {
        const cell = inline(make(tag), found[i] ?? "");
        cell.style.textAlign = aligns[i] || "";
        tr.append(cell);
      });
      return tr;
    };
    const node = make("table"), top = make("thead"), body = make("tbody");
    top.append(row("th", head));
    body.append(...rows.map((line) => row("td", line)));
    node.append(top, body);
    const scroll = make("div");
    scroll.className = "scroll";
    scroll.append(node);
    return scroll;
  }

  // Items of one list, nested by how far each is indented.
  function list(items) {
    const root = { indent: -1, node: make("div") }, open = [root];
    for (const { indent, mark, text } of items) {
      while (open.length > 1 && open.at(-1).indent > indent) open.pop();
      const ordered = /\d/.test(mark);
      let top = open.at(-1);
      if (top.indent < indent || top.ordered !== ordered) {
        if (top.indent === indent) open.pop();
        const node = make(ordered ? "ol" : "ul");
        if (ordered) node.start = parseInt(mark, 10);
        const parent = open.at(-1);
        (parent.node.lastElementChild?.tagName === "LI" ? parent.node.lastElementChild : parent.node).append(node);
        top = { indent, node, ordered };
        open.push(top);
      }
      const li = make("li"), task = text.match(/^\[([ xX])\]\s+(.*)$/s);
      top.node.append(inline(li, task ? `${task[1] === " " ? "☐" : "☑"} ${task[2]}` : text));
    }
    return [...root.node.childNodes];
  }

  function blocks(text) {
    const lines = text.replaceAll("\r", "").split("\n"), out = [];
    let para = [];
    const flush = () => {
      if (para.length) out.push(inline(make("p"), para.join("\n")));
      para = [];
    };
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      let m;
      if ((m = line.match(FENCE))) {
        flush();
        const body = [];
        // One still being written runs to the end.
        while (++i < lines.length && !lines[i].trim().startsWith(m[1])) body.push(lines[i]);
        out.push(code(body.join("\n"), m[2]));
      } else if ((m = line.match(HEADING))) {
        flush();
        out.push(inline(make(`h${Math.min(6, m[1].length + 1)}`), m[2]));
      } else if (RULE.test(line)) {
        flush();
        out.push(make("hr"));
      } else if (line.includes("|") && lines[i + 1]?.includes("-") && DIVIDER.test(lines[i + 1])
          && cells(line).length === cells(lines[i + 1]).length) {
        flush();
        const divider = lines[++i], rows = [];
        while (lines[i + 1]?.includes("|")) rows.push(lines[++i]);
        out.push(table(line, divider, rows));
      } else if (/^\s*>/.test(line)) {
        flush();
        const quoted = [line];
        while (/^\s*>/.test(lines[i + 1] ?? "")) quoted.push(lines[++i]);
        const quote = make("blockquote");
        quote.append(...blocks(quoted.map((l) => l.replace(/^\s*> ?/, "")).join("\n")));
        out.push(quote);
      } else if (ITEM.test(line)) {
        flush();
        const items = [];
        for (; i < lines.length; i++) {
          if ((m = lines[i].match(ITEM)) && !RULE.test(lines[i])) {
            items.push({ indent: m[1].replaceAll("\t", "    ").length, mark: m[2], text: m[3] });
          } else if (lines[i].trim() && /^\s{2,}/.test(lines[i]) && !FENCE.test(lines[i])) {
            items.at(-1).text += "\n" + lines[i].trim();
          } else if (lines[i].trim() || !ITEM.test(lines[i + 1] ?? "")) break;
        }
        i--;
        out.push(...list(items));
      } else if (line.trim()) {
        para.push(line.trimEnd());
      } else flush();
    }
    flush();
    return out;
  }

  function code(text, lang) {
    const block = make("div"), bar = make("div"), copy = make("button", "Copy");
    block.className = "code";
    bar.className = "bar";
    copy.type = "button";
    copy.className = "small";
    copy.onclick = () => copyText(text, copy);
    bar.append(make("span", lang), copy);
    block.append(bar, make("pre", text));
    return block;
  }

  // What to say when reading aloud: no code, addresses or table rules.
  function spoken(text) {
    return text
      .replace(/^\s*(`{3,}|~{3,})[\s\S]*?(^\s*\1.*$|$(?![\s\S]))/gm, "\n")
      .split("\n")
      .filter((l) => !RULE.test(l) && !(l.includes("-") && DIVIDER.test(l)))
      .map((l) => l
        .replace(/^\s*(#{1,6}|>|[-*+])\s+/, "")
        .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
        .replace(/https?:\/\/\S+/g, "link")
        .replace(/[*`~]|(?<!\w)_|_(?!\w)/g, "")
        .replace(/\s*\|\s*/g, ", ").replace(/^, |, $/g, "").trim())
      .filter(Boolean);
  }

  return { blocks, spoken };
})();
