(() => {
  "use strict";

  const { escapeHtml } = window.TomeApp;

  const LATEX_SYMBOLS = {
    "\\times": "×",
    "\\cdot": "·",
    "\\div": "÷",
    "\\pm": "±",
    "\\mp": "∓",
    "\\le": "≤",
    "\\leq": "≤",
    "\\ge": "≥",
    "\\geq": "≥",
    "\\ne": "≠",
    "\\neq": "≠",
    "\\approx": "≈",
    "\\equiv": "≡",
    "\\sim": "∼",
    "\\in": "∈",
    "\\notin": "∉",
    "\\cup": "∪",
    "\\cap": "∩",
    "\\subset": "⊂",
    "\\subseteq": "⊆",
    "\\supset": "⊃",
    "\\supseteq": "⊇",
    "\\emptyset": "∅",
    "\\varnothing": "∅",
    "\\to": "→",
    "\\rightarrow": "→",
    "\\leftarrow": "←",
    "\\leftrightarrow": "↔",
    "\\Rightarrow": "⇒",
    "\\Leftarrow": "⇐",
    "\\Leftrightarrow": "⇔",
    "\\iff": "⇔",
    "\\implies": "⇒",
    "\\mapsto": "↦",
    "\\sum": "∑",
    "\\prod": "∏",
    "\\int": "∫",
    "\\infty": "∞",
    "\\partial": "∂",
    "\\nabla": "∇",
    "\\forall": "∀",
    "\\exists": "∃",
    "\\neg": "¬",
    "\\land": "∧",
    "\\lor": "∨",
    "\\oplus": "⊕",
    "\\otimes": "⊗",
    "\\lceil": "⌈",
    "\\rceil": "⌉",
    "\\lfloor": "⌊",
    "\\rfloor": "⌋",
    "\\langle": "⟨",
    "\\rangle": "⟩",
    "\\dots": "…",
    "\\ldots": "…",
    "\\cdots": "⋯",
    "\\vdots": "⋮",
    "\\alpha": "α",
    "\\beta": "β",
    "\\gamma": "γ",
    "\\delta": "δ",
    "\\epsilon": "ε",
    "\\varepsilon": "ε",
    "\\zeta": "ζ",
    "\\eta": "η",
    "\\theta": "θ",
    "\\lambda": "λ",
    "\\mu": "μ",
    "\\nu": "ν",
    "\\xi": "ξ",
    "\\pi": "π",
    "\\rho": "ρ",
    "\\sigma": "σ",
    "\\tau": "τ",
    "\\phi": "φ",
    "\\varphi": "φ",
    "\\chi": "χ",
    "\\psi": "ψ",
    "\\omega": "ω",
    "\\Gamma": "Γ",
    "\\Delta": "Δ",
    "\\Theta": "Θ",
    "\\Lambda": "Λ",
    "\\Pi": "Π",
    "\\Sigma": "Σ",
    "\\Phi": "Φ",
    "\\Psi": "Ψ",
    "\\Omega": "Ω",
    "\\{": "{",
    "\\}": "}",
    "\\%": "%",
    "\\&": "&",
    "\\_": "_",
    "\\,": " ",
    "\\;": " ",
    "\\:": " ",
    "\\!": "",
    "\\quad": "  ",
    "\\qquad": "    ",
    "\\ ": " ",
  };

  function readBraceGroup(str, startIdx) {
    let i = startIdx;
    while (i < str.length && (str[i] === " " || str[i] === "\t")) i += 1;
    if (i >= str.length) return null;
    if (str[i] !== "{") {
      // Single token (e.g. \alpha or a single char)
      if (str[i] === "\\") {
        let j = i + 1;
        while (j < str.length && /[A-Za-z]/.test(str[j])) j += 1;
        if (j === i + 1 && j < str.length) j += 1;
        return { content: str.slice(i, j), next: j };
      }
      return { content: str[i], next: i + 1 };
    }
    let depth = 0;
    const innerStart = i + 1;
    for (let j = i; j < str.length; j += 1) {
      if (str[j] === "\\" && j + 1 < str.length) {
        j += 1;
        continue;
      }
      if (str[j] === "{") depth += 1;
      else if (str[j] === "}") {
        depth -= 1;
        if (depth === 0) {
          return { content: str.slice(innerStart, j), next: j + 1 };
        }
      }
    }
    return null;
  }

  function renderLatexExpr(rawTex) {
    const src = String(rawTex || "").trim();
    if (!src) return "";
    let out = "";
    let i = 0;

    while (i < src.length) {
      const ch = src[i];
      if (ch === "\\") {
        let j = i + 1;
        if (j < src.length && /[A-Za-z]/.test(src[j])) {
          while (j < src.length && /[A-Za-z]/.test(src[j])) j += 1;
        } else if (j < src.length) {
          j += 1;
        }
        const cmd = src.slice(i, j);

        if (cmd === "\\left" || cmd === "\\right" || cmd === "\\displaystyle" || cmd === "\\limits") {
          i = j;
          continue;
        }
        if (cmd === "\\frac" || cmd === "\\dfrac" || cmd === "\\tfrac") {
          const num = readBraceGroup(src, j);
          const den = num ? readBraceGroup(src, num.next) : null;
          if (num && den) {
            out += `<span class="math-frac"><span class="math-num">${renderLatexExpr(num.content)}</span><span class="math-den">${renderLatexExpr(den.content)}</span></span>`;
            i = den.next;
            continue;
          }
        }
        if (cmd === "\\sqrt") {
          const arg = readBraceGroup(src, j);
          if (arg) {
            out += `<span class="math-sqrt">√<span class="math-radicand">${renderLatexExpr(arg.content)}</span></span>`;
            i = arg.next;
            continue;
          }
        }
        if (
          cmd === "\\text" ||
          cmd === "\\mathrm" ||
          cmd === "\\mathbf" ||
          cmd === "\\textbf" ||
          cmd === "\\operatorname" ||
          cmd === "\\mathtt" ||
          cmd === "\\mathsf"
        ) {
          const arg = readBraceGroup(src, j);
          if (arg) {
            const cls = cmd === "\\mathbf" || cmd === "\\textbf" ? "math-bf" : "math-text";
            out += `<span class="${cls}">${escapeHtml(arg.content)}</span>`;
            i = arg.next;
            continue;
          }
        }
        if (cmd === "\\bmod" || cmd === "\\mod") {
          out += " mod ";
          i = j;
          continue;
        }
        if (
          cmd === "\\max" ||
          cmd === "\\min" ||
          cmd === "\\log" ||
          cmd === "\\ln" ||
          cmd === "\\exp" ||
          cmd === "\\sin" ||
          cmd === "\\cos" ||
          cmd === "\\tan" ||
          cmd === "\\gcd" ||
          cmd === "\\lim"
        ) {
          out += `<span class="math-op">${escapeHtml(cmd.slice(1))}</span>`;
          i = j;
          continue;
        }
        if (cmd === "\\\\") {
          out += "<br />";
          i = j;
          continue;
        }
        if (Object.prototype.hasOwnProperty.call(LATEX_SYMBOLS, cmd)) {
          out += escapeHtml(LATEX_SYMBOLS[cmd]);
          i = j;
          continue;
        }
        out += escapeHtml(cmd);
        i = j;
        continue;
      }

      if (ch === "^" || ch === "_") {
        const tag = ch === "^" ? "sup" : "sub";
        const arg = readBraceGroup(src, i + 1);
        if (arg) {
          out += `<${tag}>${renderLatexExpr(arg.content)}</${tag}>`;
          i = arg.next;
          continue;
        }
      }

      if (ch === "{" || ch === "}") {
        i += 1;
        continue;
      }

      out += escapeHtml(ch);
      i += 1;
    }

    return out;
  }

  function splitInlineThink(text) {
    const raw = String(text || "");
    if (!raw || !/<think>/i.test(raw)) {
      return { reasoning: "", content: raw };
    }
    const reasoningParts = [];
    let rest = raw.replace(/<think>([\s\S]*?)<\/think>/gi, (_m, inner) => {
      const cleaned = String(inner || "").trim();
      if (cleaned) reasoningParts.push(cleaned);
      return "";
    });
    const unclosed = rest.match(/<think>([\s\S]*)$/i);
    if (unclosed) {
      const tail = String(unclosed[1] || "").trim();
      if (tail) reasoningParts.push(tail);
      rest = rest.slice(0, unclosed.index);
    }
    return {
      reasoning: reasoningParts.join("\n\n"),
      content: rest.trimStart(),
    };
  }

  function stripTrailingChoiceJson(text, isStreaming) {
    const raw = String(text || "");
    if (!raw) return { body: "", jsonPending: false };

    // Complete trailing fenced JSON block containing choice keys.
    const completeFence = raw.match(
      /(?:\n|^)[ \t]*```(?:json)?[ \t]*\n?(\{[\s\S]*?\})[ \t]*\n?[ \t]*```[ \t]*$/i
    );
    if (completeFence && /"(?:judgments|verdicts|answer|pick|selected)"/i.test(completeFence[1])) {
      return {
        body: raw.slice(0, completeFence.index).trimEnd(),
        jsonPending: Boolean(isStreaming),
      };
    }

    if (isStreaming) {
      // Unclosed trailing ```json fence while streaming the choice verdict object.
      const openFence = raw.match(/(?:\n|^)[ \t]*```json[ \t]*(?:\n[\s\S]*)?$/i);
      if (openFence) {
        const after = openFence[0].replace(/^[ \t\n]*```json[ \t]*/i, "").trim();
        if (!after || after.startsWith("{")) {
          return {
            body: raw.slice(0, openFence.index).trimEnd(),
            jsonPending: true,
          };
        }
      }
    }

    return { body: raw, jsonPending: false };
  }

  function renderInlineMarkdown(text) {
    const tokens = [];
    const stash = (html) => {
      const idx = tokens.length;
      tokens.push(html);
      return `\u0000T${idx}\u0000`;
    };

    // 1. Protect inline code spans first so math/markdown inside code isn't interpreted.
    let s = String(text || "").replace(/`([^`\n]+?)`/g, (_m, code) =>
      stash(`<code class="md-inline-code">${escapeHtml(code)}</code>`)
    );

    // 2. Protect inline math: \(...\) and $...$ (avoid currency like $100).
    s = s.replace(/\\\((.+?)\\\)/g, (_m, expr) =>
      stash(`<span class="md-math-inline">${renderLatexExpr(expr)}</span>`)
    );
    s = s.replace(/\$(?!\s)([^$\n]+?)(?<!\s)\$/g, (m, expr, offset, full) => {
      if (offset > 0 && full[offset - 1] === "\\") return m;
      // Avoid matching pure currency ranges like "$10 to $20"
      if (/^\d+(?:[.,]\d+)?$/.test(expr.trim())) return m;
      return stash(`<span class="md-math-inline">${renderLatexExpr(expr)}</span>`);
    });

    // 3. Escape remaining HTML.
    s = escapeHtml(s);

    // 4. Bold, italic, strikethrough.
    s = s.replace(/\*\*([^*\n]+?)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/__([^_\n]+?)__/g, "<strong>$1</strong>");
    s = s.replace(/~~([^~\n]+?)~~/g, "<del>$1</del>");
    s = s.replace(/(^|[^\w*])\*([^*\n]+?)\*(?!\*)/g, "$1<em>$2</em>");

    // 5. Restore stashed inline HTML.
    return s.replace(/\u0000T(\d+)\u0000/g, (_m, idx) => tokens[Number(idx)] || "");
  }

  function splitTableRow(line) {
    let trimmed = line.trim();
    if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
    if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
    return trimmed.split("|").map((cell) => cell.trim());
  }

  function isTableSeparator(line) {
    const t = line.trim();
    if (!t.includes("|") && !t.includes("-")) return false;
    const cells = splitTableRow(t);
    return cells.length >= 2 && cells.every((c) => /^:?-{3,}:?$/.test(c));
  }

  function parseTableAlignments(line) {
    return splitTableRow(line).map((c) => {
      if (c.startsWith(":") && c.endsWith(":")) return "center";
      if (c.endsWith(":")) return "right";
      return "left";
    });
  }

  function isBlockStart(lines, idx) {
    const ln = lines[idx];
    if (!ln || !ln.trim()) return true;
    const t = ln.trim();
    if (/^```/.test(t)) return true;
    if (/^\$\$/.test(t)) return true;
    if (/^#{1,6}\s+/.test(t)) return true;
    if (/^(?:-{3,}|\*{3,}|_{3,})$/.test(t)) return true;
    if (/^>\s?/.test(t)) return true;
    if (/^[ \t]*(?:[-*+]|\d+[.)])\s+/.test(ln)) return true;
    if (t.includes("|") && idx + 1 < lines.length && isTableSeparator(lines[idx + 1])) return true;
    return false;
  }

  function renderMarkdownBlocks(markdownText) {
    const normalized = String(markdownText || "").replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    const lines = normalized.split("\n");
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();

      if (!trimmed) {
        i += 1;
        continue;
      }

      // Fenced code block (handles unclosed fence during streaming)
      const fenceMatch = trimmed.match(/^```([A-Za-z0-9_+-]*)\s*$/);
      if (fenceMatch) {
        const lang = fenceMatch[1] || "";
        const codeLines = [];
        i += 1;
        while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) {
          codeLines.push(lines[i]);
          i += 1;
        }
        if (i < lines.length) i += 1; // consume closing fence
        const langBadge = lang ? `<div class="md-code-lang">${escapeHtml(lang)}</div>` : "";
        out.push(
          `<div class="md-code-wrap">${langBadge}<pre class="md-code"><code>${escapeHtml(codeLines.join("\n"))}</code></pre></div>`
        );
        continue;
      }

      // Display math block: $$...$$ (single line or multi-line)
      if (trimmed.startsWith("$$")) {
        const singleLine = trimmed.match(/^\$\$(.+?)\$\$$/);
        if (singleLine) {
          out.push(`<div class="md-math-block">${renderLatexExpr(singleLine[1])}</div>`);
          i += 1;
          continue;
        }
        const mathLines = [];
        const firstRest = trimmed.slice(2).trim();
        if (firstRest) mathLines.push(firstRest);
        i += 1;
        while (i < lines.length) {
          const cur = lines[i].trim();
          if (cur.endsWith("$$")) {
            const tail = cur.slice(0, -2).trim();
            if (tail) mathLines.push(tail);
            i += 1;
            break;
          }
          mathLines.push(lines[i]);
          i += 1;
        }
        out.push(`<div class="md-math-block">${renderLatexExpr(mathLines.join("\n"))}</div>`);
        continue;
      }

      // Standalone \[ ... \] math block
      if (trimmed.startsWith("\\[")) {
        const singleBracket = trimmed.match(/^\\\[(.+?)\\\]$/);
        if (singleBracket) {
          out.push(`<div class="md-math-block">${renderLatexExpr(singleBracket[1])}</div>`);
          i += 1;
          continue;
        }
        const mathLines = [];
        const firstRest = trimmed.slice(2).trim();
        if (firstRest) mathLines.push(firstRest);
        i += 1;
        while (i < lines.length) {
          const cur = lines[i].trim();
          if (cur.endsWith("\\]")) {
            const tail = cur.slice(0, -2).trim();
            if (tail) mathLines.push(tail);
            i += 1;
            break;
          }
          mathLines.push(lines[i]);
          i += 1;
        }
        out.push(`<div class="md-math-block">${renderLatexExpr(mathLines.join("\n"))}</div>`);
        continue;
      }

      // Heading
      const headingMatch = trimmed.match(/^(#{1,6})\s+(.+)$/);
      if (headingMatch) {
        const level = Math.min(6, headingMatch[1].length);
        out.push(`<h${level} class="md-h md-h${level}">${renderInlineMarkdown(headingMatch[2])}</h${level}>`);
        i += 1;
        continue;
      }

      // Horizontal rule
      if (/^(?:-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
        out.push('<hr class="md-hr" />');
        i += 1;
        continue;
      }

      // GFM Table
      if (trimmed.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
        const headers = splitTableRow(lines[i]);
        const aligns = parseTableAlignments(lines[i + 1]);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
          rows.push(splitTableRow(lines[i]));
          i += 1;
        }
        const thHtml = headers
          .map((h, idx) => `<th style="text-align:${aligns[idx] || "left"}">${renderInlineMarkdown(h)}</th>`)
          .join("");
        const bodyHtml = rows
          .map(
            (r) =>
              `<tr>${headers
                .map(
                  (_h, idx) =>
                    `<td style="text-align:${aligns[idx] || "left"}">${renderInlineMarkdown(r[idx] || "")}</td>`
                )
                .join("")}</tr>`
          )
          .join("");
        out.push(
          `<div class="md-table-wrap"><table class="md-table"><thead><tr>${thHtml}</tr></thead><tbody>${bodyHtml}</tbody></table></div>`
        );
        continue;
      }

      // Blockquote
      if (/^>\s?/.test(trimmed)) {
        const quoteLines = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
          quoteLines.push(lines[i].replace(/^\s*>\s?/, ""));
          i += 1;
        }
        out.push(`<blockquote class="md-quote">${renderMarkdownBlocks(quoteLines.join("\n"))}</blockquote>`);
        continue;
      }

      // Unordered or ordered list
      const listMatch = line.match(/^([ \t]*)(?:([-*+])|(\d+)[.)])\s+(.+)$/);
      if (listMatch) {
        const ordered = Boolean(listMatch[3]);
        const tag = ordered ? "ol" : "ul";
        const startAttr = ordered && listMatch[3] !== "1" ? ` start="${escapeHtml(listMatch[3])}"` : "";
        const items = [];
        while (i < lines.length) {
          const cur = lines[i];
          const itemM = ordered
            ? cur.match(/^[ \t]*\d+[.)]\s+(.+)$/)
            : cur.match(/^[ \t]*[-*+]\s+(.+)$/);
          if (itemM) {
            items.push([itemM[1]]);
            i += 1;
            continue;
          }
          // Continuation lines indented or plain wrapped lines belonging to last item
          if (
            items.length > 0 &&
            cur.trim() &&
            !isBlockStart(lines, i) &&
            (/^[ \t]{2,}/.test(cur) || !/^[ \t]*(?:[-*+]|\d+[.)])\s+/.test(cur))
          ) {
            items[items.length - 1].push(cur.trim());
            i += 1;
            continue;
          }
          break;
        }
        const liHtml = items
          .map((parts) => `<li>${parts.map((p) => renderInlineMarkdown(p)).join("<br />")}</li>`)
          .join("");
        out.push(`<${tag} class="md-list"${startAttr}>${liHtml}</${tag}>`);
        continue;
      }

      // Paragraph (accumulate until blank line or next block construct)
      const paraLines = [];
      while (i < lines.length && lines[i].trim() && (paraLines.length === 0 || !isBlockStart(lines, i))) {
        paraLines.push(lines[i]);
        i += 1;
      }
      out.push(`<p class="md-p">${paraLines.map((p) => renderInlineMarkdown(p)).join("<br />")}</p>`);
    }

    return out.join("");
  }

  function renderAnswerMarkdown(rawText, opts) {
    const options = opts || {};
    const isStreaming = Boolean(options.streaming);
    const { body: withoutJson, jsonPending } = stripTrailingChoiceJson(rawText, isStreaming);

    let mainBody = withoutJson;
    let finalLinePick = "";
    if (!isStreaming) {
      const m = mainBody.match(/(?:^|\n)最终答案[ \t:：]+([A-H]+)[ \t]*$/);
      if (m) {
        finalLinePick = m[1];
        mainBody = mainBody.slice(0, m.index).trimEnd();
      }
    }

    const htmlParts = [];
    if (mainBody.trim()) {
      htmlParts.push(renderMarkdownBlocks(mainBody));
    }
    if (jsonPending) {
      htmlParts.push('<div class="md-json-pending">正在整理结构化选项结果…</div>');
    } else if (finalLinePick) {
      htmlParts.push(
        `<div class="md-final-answer"><span>最终答案</span><strong>${escapeHtml(finalLinePick)}</strong></div>`
      );
    }
    return htmlParts.join("");
  }

  window.TomeMarkdown = {
    renderMarkdown: renderMarkdownBlocks,
    renderAnswerMarkdown,
    splitInlineThink,
    stripTrailingChoiceJson,
  };
})();
