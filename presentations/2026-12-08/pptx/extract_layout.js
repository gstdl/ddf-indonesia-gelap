// Extract the rendered layout of the active slide of 20261208_DDF.html as JSON, in deck pixels (1280x720).
// Evaluated in the page as an expression; returns {background, items, probes}. Items are in paint order:
//   box   an element's background and borders (rect, radius, fill or gradient, per-side borders, corner clip)
//   img   an <img>: drawn rect, visible clip rect, clip radius, source data URI
//   svg   an SVG shape in deck pixels: rect/ellipse/path, fill, stroke, corner clip
//   text  one rendered line: baseline and every visible character with its x, right edge and font
// Pseudo-elements are computed from their resolved styles. The only page change is a hidden baseline probe, added
// and removed per font; extraction fails if any element box moved meanwhile.
(() => {
  const deck = document.querySelector(".deck");
  const origin = deck.getBoundingClientRect();
  const slide = document.querySelector(".slide.active");
  const items = [];
  const probes = {};
  let blockCounter = 0;
  let nodeCounter = 0;
  const blockIds = new WeakMap();
  const blockEls = new Map();  // block id -> HTML element that lays out the text (for text-box geometry)
  const lastChar = new Map();  // block id -> last visible character emitted, to mark spaces collapsed at a wrap

  const px = (v) => (v === "auto" || v === "" ? null : parseFloat(v));
  const rect = (r) => ({ x: r.left - origin.left, y: r.top - origin.top, w: r.width, h: r.height });
  const visible = (cs) => cs.display !== "none" && cs.visibility !== "hidden";
  const transparent = (c) => !c || c === "transparent" || /rgba\(.*,\s*0\)$/.test(c);

  function blockOf(el) {
    while (el && el !== deck) {
      if (el instanceof SVGElement) { if (el.tagName === "text") break; el = el.parentNode; continue; }
      if (getComputedStyle(el).display !== "inline") break;
      el = el.parentNode;
    }
    if (!blockIds.has(el)) {
      blockIds.set(el, ++blockCounter);
      if (!(el instanceof SVGElement)) blockEls.set(blockCounter, el);
    }
    return blockIds.get(el);
  }

  function radiusOf(cs, w, h) {
    const corners = ["borderTopLeftRadius", "borderTopRightRadius", "borderBottomRightRadius", "borderBottomLeftRadius"].map((k) => cs[k]);
    if (new Set(corners).size !== 1) throw new Error("non-uniform border-radius " + corners);
    const v = corners[0].split(" ")[0];
    if (v.endsWith("%")) return { pct: parseFloat(v) };
    return { px: parseFloat(v) || 0 };
  }

  function bordersOf(cs) {
    const out = {};
    for (const side of ["Top", "Right", "Bottom", "Left"]) {
      const w = parseFloat(cs[`border${side}Width`]);
      if (w > 0 && cs[`border${side}Style`] !== "none") {
        if (cs[`border${side}Style`] !== "solid") throw new Error("border style " + cs[`border${side}Style`]);
        out[side[0].toLowerCase()] = [w, cs[`border${side}Color`]];
      }
    }
    return out;
  }

  // Nearest ancestor that clips with overflow hidden and rounded corners, as its padding box and inner radius.
  function clipOf(el) {
    for (let a = el.parentElement; a && a !== slide && a !== deck; a = a.parentElement) {
      const cs = getComputedStyle(a);
      if (cs.overflow === "hidden" || cs.overflowX === "hidden") {
        const r = radiusOf(cs);
        const b = a.getBoundingClientRect();
        const bl = parseFloat(cs.borderLeftWidth), bt = parseFloat(cs.borderTopWidth);
        const br = parseFloat(cs.borderRightWidth), bb = parseFloat(cs.borderBottomWidth);
        const box = rect({ left: b.left + bl, top: b.top + bt, width: b.width - bl - br, height: b.height - bt - bb });
        const radius = r.pct ? (r.pct / 100) * Math.min(b.width, b.height) : r.px;
        return radius > 0 ? { ...box, r: Math.max(0, radius - bl) } : null;
      }
    }
    return null;
  }

  function probe(cs) {
    const key = [cs.fontFamily, cs.fontWeight, cs.fontStyle, cs.fontSize].join("|");
    if (key in probes) return key;
    const host = document.createElement("div");
    host.style.cssText = "position:absolute;left:0;top:0;visibility:hidden;white-space:pre;line-height:normal";
    host.style.fontFamily = cs.fontFamily; host.style.fontWeight = cs.fontWeight;
    host.style.fontStyle = cs.fontStyle; host.style.fontSize = cs.fontSize;
    const t = document.createTextNode("H");
    const mark = document.createElement("span");
    mark.style.cssText = "display:inline-block;width:0;height:0;vertical-align:baseline";
    host.append(t, mark);
    deck.appendChild(host);
    const range = document.createRange(); range.setStart(t, 0); range.setEnd(t, 1);
    probes[key] = mark.getBoundingClientRect().bottom - range.getBoundingClientRect().top;
    host.remove();
    return key;
  }

  function fontOf(cs) {
    return { families: cs.fontFamily, weight: parseInt(cs.fontWeight, 10), style: cs.fontStyle, size: parseFloat(cs.fontSize),
             letterSpacing: cs.letterSpacing === "normal" ? 0 : parseFloat(cs.letterSpacing),
             ligatures: cs.fontVariantLigatures, transform: cs.textTransform };
  }

  function emitText(node) {
    const el = node.parentElement;
    const cs = getComputedStyle(el);
    if (!visible(cs)) return;
    if (cs.textDecorationLine && cs.textDecorationLine !== "none") throw new Error("text decoration " + cs.textDecorationLine);
    const text = node.data;
    const range = document.createRange();
    const block = blockOf(el);
    const key = probe(cs);
    const font = fontOf(cs);
    const color = cs.color;
    const nodeId = "n" + ++nodeCounter;
    const chars = [];
    for (let i = 0; i < text.length; i++) {
      range.setStart(node, i); range.setEnd(node, i + 1);
      const rects = [...range.getClientRects()].filter((r) => r.width > 0.01);
      if (!rects.length) {
        // Whitespace collapsed away, as at a line wrap: the text box needs a space there.
        if (/\s/.test(text[i])) {
          const prev = chars.length ? chars[chars.length - 1] : lastChar.get(block);
          if (prev) prev.trail = true;
        }
        continue;
      }
      const r = rects[0];
      let c = text[i];
      if (/\s/.test(c)) c = " ";
      if (font.transform === "uppercase") c = c.toUpperCase();
      const ch = { c, x: r.left - origin.left, x2: r.right - origin.left, top: r.top - origin.top, baseline: r.top - origin.top + probes[key] };
      chars.push(ch);
    }
    // Split into lines (same block, same baseline) and emit each line as a text item.
    let line = null;
    for (const ch of chars) {
      if (!line || Math.abs(ch.baseline - line.baseline) > 0.5 || ch.x < line.chars[line.chars.length - 1].x - 0.5) {
        line = { k: "text", block, baseline: ch.baseline, chars: [] };
        items.push(line);
      }
      const out = { c: ch.c, x: ch.x, x2: ch.x2, node: nodeId, font, color, ...(ch.trail ? { trail: true } : {}) };
      line.chars.push(out);
      lastChar.set(block, out);
    }
  }

  function emitBox(el, cs, extra = {}) {
    const r = rect(el.getBoundingClientRect());
    if (r.w <= 0 || r.h <= 0) return;
    const fill = transparent(cs.backgroundColor) ? null : cs.backgroundColor;
    const grad = cs.backgroundImage.startsWith("linear-gradient") ? cs.backgroundImage : null;
    const borders = bordersOf(cs);
    if (!fill && !grad && !Object.keys(borders).length) return;
    const radius = radiusOf(cs);
    items.push({ k: "box", ...r, fill, grad, borders, radius, clip: clipOf(el), ...extra });
  }

  function emitImg(el, cs) {
    const b = el.getBoundingClientRect();
    const bl = parseFloat(cs.borderLeftWidth) + parseFloat(cs.paddingLeft), bt = parseFloat(cs.borderTopWidth) + parseFloat(cs.paddingTop);
    const br = parseFloat(cs.borderRightWidth) + parseFloat(cs.paddingRight), bb = parseFloat(cs.borderBottomWidth) + parseFloat(cs.paddingBottom);
    const content = rect({ left: b.left + bl, top: b.top + bt, width: b.width - bl - br, height: b.height - bt - bb });
    if (cs.objectPosition !== "50% 50%") throw new Error("object-position " + cs.objectPosition);
    const nw = el.naturalWidth, nh = el.naturalHeight;
    let drawn = { ...content };
    if (cs.objectFit === "contain" || cs.objectFit === "cover") {
      const s = (cs.objectFit === "contain" ? Math.min : Math.max)(content.w / nw, content.h / nh);
      drawn = { x: content.x + (content.w - nw * s) / 2, y: content.y + (content.h - nh * s) / 2, w: nw * s, h: nh * s };
    } else if (cs.objectFit !== "fill") throw new Error("object-fit " + cs.objectFit);
    const radius = radiusOf(cs);
    const r = radius.pct ? { pct: radius.pct } : { px: Math.max(0, radius.px - parseFloat(cs.borderLeftWidth)) };
    items.push({ k: "img", src: el.currentSrc || el.src, alt: el.alt, nw, nh, drawn, clip: content, radius: r, outer: clipOf(el) });
  }

  // ---- SVG ----
  const mul = (m, x, y) => [m.a * x + m.c * y + m.e - origin.left, m.b * x + m.d * y + m.f - origin.top];
  // SVG elliptical arc to cubic Béziers (SVG 1.1 implementation notes F.6), at most 90 degrees per curve.
  function arcToCubics(x1, y1, rx, ry, rotation, large, sweep, x2, y2) {
    if (x1 === x2 && y1 === y2) return [];
    if (!rx || !ry) return [["L", x2, y2]];
    rx = Math.abs(rx); ry = Math.abs(ry);
    const phi = (rotation * Math.PI) / 180, cos = Math.cos(phi), sin = Math.sin(phi);
    const dx = (x1 - x2) / 2, dy = (y1 - y2) / 2;
    const xp = cos * dx + sin * dy, yp = -sin * dx + cos * dy;
    const lambda = (xp * xp) / (rx * rx) + (yp * yp) / (ry * ry);
    if (lambda > 1) { rx *= Math.sqrt(lambda); ry *= Math.sqrt(lambda); }
    const sign = large !== sweep ? 1 : -1;
    const num = rx * rx * ry * ry - rx * rx * yp * yp - ry * ry * xp * xp;
    const coef = sign * Math.sqrt(Math.max(0, num / (rx * rx * yp * yp + ry * ry * xp * xp)));
    const cxp = (coef * rx * yp) / ry, cyp = (-coef * ry * xp) / rx;
    const cx = cos * cxp - sin * cyp + (x1 + x2) / 2, cy = sin * cxp + cos * cyp + (y1 + y2) / 2;
    const angle = (ux, uy, vx, vy) => { const a = Math.atan2(ux * vy - uy * vx, ux * vx + uy * vy); return a; };
    const t1 = angle(1, 0, (xp - cxp) / rx, (yp - cyp) / ry);
    let dt = angle((xp - cxp) / rx, (yp - cyp) / ry, (-xp - cxp) / rx, (-yp - cyp) / ry);
    if (!sweep && dt > 0) dt -= 2 * Math.PI; else if (sweep && dt < 0) dt += 2 * Math.PI;
    const n = Math.ceil(Math.abs(dt) / (Math.PI / 2) - 1e-9);
    const step = dt / n, k = (4 / 3) * Math.tan(step / 4);
    const point = (t) => [cx + rx * Math.cos(t) * cos - ry * Math.sin(t) * sin, cy + rx * Math.cos(t) * sin + ry * Math.sin(t) * cos];
    const deriv = (t) => [-rx * Math.sin(t) * cos - ry * Math.cos(t) * sin, -rx * Math.sin(t) * sin + ry * Math.cos(t) * cos];
    const out = [];
    for (let j = 0; j < n; j++) {
      const a = t1 + j * step, b = a + step;
      const [ax, ay] = point(a), [bx, by] = point(b), [dax, day] = deriv(a), [dbx, dby] = deriv(b);
      out.push(["C", ax + k * dax, ay + k * day, bx - k * dbx, by - k * dby, bx, by]);
    }
    out[out.length - 1][5] = x2; out[out.length - 1][6] = y2;
    return out;
  }

  function pathSegments(d) {
    // Cursor scanner: numbers may run together ("0-.7", ".5.5"), and arc flags are single digits ("01.5" = 0, 1.5).
    let pos = 0, cmd = null, cx = 0, cy = 0, sx = 0, sy = 0;
    const segs = [];
    const skip = () => { while (pos < d.length && /[\s,]/.test(d[pos])) pos++; };
    const num = () => {
      skip();
      const m = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/.exec(d.slice(pos));
      if (!m) throw new Error("path number expected at " + pos + " in " + d);
      pos += m[0].length;
      return parseFloat(m[0]);
    };
    const flag = () => { skip(); const f = d[pos++]; if (f !== "0" && f !== "1") throw new Error("arc flag " + f); return f === "1" ? 1 : 0; };
    const more = () => { skip(); return pos < d.length; };
    while (more()) {
      if (/[a-zA-Z]/.test(d[pos])) cmd = d[pos++];
      const rel = cmd === cmd.toLowerCase();
      const C = cmd.toUpperCase();
      if (C === "M" || C === "L") { let x = num(), y = num(); if (rel) { x += cx; y += cy; } segs.push([segs.length && C === "L" ? "L" : (C === "M" ? "M" : "L"), x, y]); cx = x; cy = y; if (C === "M") { sx = x; sy = y; cmd = rel ? "l" : "L"; } }
      else if (C === "H") { let x = num(); if (rel) x += cx; segs.push(["L", x, cy]); cx = x; }
      else if (C === "V") { let y = num(); if (rel) y += cy; segs.push(["L", cx, y]); cy = y; }
      else if (C === "C") { const v = [num(), num(), num(), num(), num(), num()]; if (rel) for (let k = 0; k < 6; k += 2) { v[k] += cx; v[k + 1] += cy; } segs.push(["C", ...v]); cx = v[4]; cy = v[5]; }
      else if (C === "S") {
        const prev = segs[segs.length - 1];
        const [x1, y1] = prev && prev[0] === "C" ? [2 * cx - prev[3], 2 * cy - prev[4]] : [cx, cy];
        const v = [num(), num(), num(), num()]; if (rel) for (let k = 0; k < 4; k += 2) { v[k] += cx; v[k + 1] += cy; }
        segs.push(["C", x1, y1, ...v]); cx = v[2]; cy = v[3];
      }
      else if (C === "Q") {
        const v = [num(), num(), num(), num()]; if (rel) for (let k = 0; k < 4; k += 2) { v[k] += cx; v[k + 1] += cy; }
        segs.push(["C", cx + (2 / 3) * (v[0] - cx), cy + (2 / 3) * (v[1] - cy), v[2] + (2 / 3) * (v[0] - v[2]), v[3] + (2 / 3) * (v[1] - v[3]), v[2], v[3]]);
        cx = v[2]; cy = v[3];
      }
      else if (C === "A") {
        const [rx, ry, rot, large, sweep] = [num(), num(), num(), flag(), flag()];
        let x = num(), y = num(); if (rel) { x += cx; y += cy; }
        segs.push(...arcToCubics(cx, cy, rx, ry, rot, large, sweep, x, y)); cx = x; cy = y;
      }
      else if (C === "Z") { segs.push(["Z"]); cx = sx; cy = sy; }
      else throw new Error("path command " + cmd);
    }
    return segs;
  }
  function transformSegs(segs, m) {
    return segs.map((s) => {
      if (s[0] === "Z") return s;
      const out = [s[0]];
      for (let k = 1; k < s.length; k += 2) out.push(...mul(m, s[k], s[k + 1]));
      return out;
    });
  }
  function markerAt(el, segs, m, cs) {
    const ref = cs.markerEnd;
    if (!ref || ref === "none") return null;
    const id = ref.match(/#([^"')]+)/)[1];
    const marker = document.getElementById(id);
    const vb = marker.viewBox.baseVal;
    const sw = parseFloat(cs.strokeWidth);
    const scale = (parseFloat(marker.getAttribute("markerWidth")) * sw) / vb.width;
    const refX = parseFloat(marker.getAttribute("refX")), refY = parseFloat(marker.getAttribute("refY"));
    const last = segs[segs.length - 1];
    const end = [last[last.length - 2], last[last.length - 1]];
    const prev = last[0] === "C" ? [last[3], last[4]] : (() => { const p = segs[segs.length - 2]; return [p[p.length - 2], p[p.length - 1]]; })();
    const angle = Math.atan2(end[1] - prev[1], end[0] - prev[0]);
    const shape = marker.querySelector("path");
    const local = pathSegments(shape.getAttribute("d"));
    const cos = Math.cos(angle), sin = Math.sin(angle);
    const placed = local.map((s) => {
      if (s[0] === "Z") return s;
      const out = [s[0]];
      for (let k = 1; k < s.length; k += 2) {
        const lx = (s[k] - refX) * scale, ly = (s[k + 1] - refY) * scale;
        out.push(end[0] + lx * cos - ly * sin, end[1] + lx * sin + ly * cos);
      }
      return out;
    });
    // The marker's paint comes from CSS (which overrides its attributes), and its viewport clips it (overflow hidden).
    const scs = getComputedStyle(shape);
    if (getComputedStyle(marker).overflow !== "hidden") throw new Error("marker overflow " + getComputedStyle(marker).overflow);
    const corners = [[vb.x, vb.y], [vb.x + vb.width, vb.y], [vb.x + vb.width, vb.y + vb.height], [vb.x, vb.y + vb.height]];
    const viewport = corners.map(([vx, vy]) => {
      const lx = (vx - refX) * scale, ly = (vy - refY) * scale;
      return mul(m, end[0] + lx * cos - ly * sin, end[1] + lx * sin + ly * cos);
    });
    const ctmScale = Math.sqrt(Math.abs(m.a * m.d - m.b * m.c));
    return { k: "svg", shape: "path", segs: transformSegs(placed, m), fill: scs.fill, fillOpacity: parseFloat(scs.fillOpacity),
             stroke: scs.stroke, sw: parseFloat(scs.strokeWidth) * scale * ctmScale, cap: scs.strokeLinecap, join: scs.strokeLinejoin,
             miter: parseFloat(scs.strokeMiterlimit), viewport };
  }
  function svgPaint(cs, m) {
    const scale = Math.sqrt(Math.abs(m.a * m.d - m.b * m.c));
    return { fill: cs.fill, fillOpacity: parseFloat(cs.fillOpacity), stroke: cs.stroke, sw: parseFloat(cs.strokeWidth) * scale,
             cap: cs.strokeLinecap, join: cs.strokeLinejoin };
  }
  function emitSvgShape(el, m, clip) {
    const cs = getComputedStyle(el);
    if (!visible(cs)) return;
    const tag = el.tagName;
    const paint = svgPaint(cs, m);
    const scale = Math.sqrt(Math.abs(m.a * m.d - m.b * m.c));
    if (Math.abs(m.b) > 1e-9 || Math.abs(m.c) > 1e-9) {
      if (tag === "rect" || tag === "circle") throw new Error("rotated " + tag);
    }
    if (tag === "rect") {
      const x = el.x.baseVal.value, y = el.y.baseVal.value, w = el.width.baseVal.value, h = el.height.baseVal.value;
      const [X, Y] = mul(m, x, y);
      items.push({ k: "svg", shape: "rect", x: X, y: Y, w: w * m.a, h: h * m.d, rx: (el.rx.baseVal.value || 0) * scale, clip, ...paint });
    } else if (tag === "circle") {
      const cx = el.cx.baseVal.value, cy = el.cy.baseVal.value, r = el.r.baseVal.value;
      const [X, Y] = mul(m, cx - r, cy - r);
      items.push({ k: "svg", shape: "ellipse", x: X, y: Y, w: 2 * r * m.a, h: 2 * r * m.d, clip, ...paint });
    } else {
      let segs;
      if (tag === "line") segs = [["M", el.x1.baseVal.value, el.y1.baseVal.value], ["L", el.x2.baseVal.value, el.y2.baseVal.value]];
      else if (tag === "polyline" || tag === "polygon") {
        const pts = [...el.points].map((p) => [p.x, p.y]);
        segs = pts.map((p, k) => [k ? "L" : "M", p[0], p[1]]);
        if (tag === "polygon") segs.push(["Z"]);
      } else if (tag === "path") segs = pathSegments(el.getAttribute("d"));
      else throw new Error("svg element " + tag);
      const marker = markerAt(el, segs, m, cs);
      items.push({ k: "svg", shape: "path", segs: transformSegs(segs, m), clip, ...paint });
      if (marker) items.push(marker);
    }
  }
  function emitSvgText(el) {
    const cs = getComputedStyle(el);
    const m = el.getScreenCTM();
    const scale = m.a;
    const n = el.getNumberOfChars();
    const font = { ...fontOf(cs), size: parseFloat(cs.fontSize) * scale };
    const text = el.textContent;
    const line = { k: "text", block: blockOf(el), baseline: null, chars: [] };
    ++nodeCounter;
    for (let i = 0; i < n; i++) {
      const s = el.getStartPositionOfChar(i), e = el.getEndPositionOfChar(i);
      const [x, y] = mul(m, s.x, s.y);
      const [x2] = mul(m, e.x, e.y);
      if (line.baseline === null) line.baseline = y;
      line.chars.push({ c: /\s/.test(text[i]) ? " " : text[i], x, x2, node: "svg" + nodeCounter, font, color: cs.fill });
    }
    items.push(line);
  }
  function walkSvg(svg) {
    const cs = getComputedStyle(svg);
    const r = radiusOf(cs);
    const b = svg.getBoundingClientRect();
    const bw = parseFloat(cs.borderLeftWidth);
    const radius = r.pct ? (r.pct / 100) * Math.min(b.width, b.height) : r.px;
    const clip = radius > 0 ? { ...rect({ left: b.left + bw, top: b.top + bw, width: b.width - 2 * bw, height: b.height - 2 * bw }), r: radius - bw } : null;
    const visit = (node) => {
      for (const el of node.children) {
        const tag = el.tagName;
        if (tag === "defs" || tag === "marker") continue;
        if (tag === "g") { visit(el); continue; }
        if (tag === "text") { emitSvgText(el); continue; }
        if (tag === "use") {
          const ref = document.getElementById(el.getAttribute("href").slice(1));
          const own = ref.transform.baseVal.consolidate();
          const m = own ? el.getScreenCTM().multiply(own.matrix) : el.getScreenCTM();
          const cs2 = getComputedStyle(el);
          const pts = [...ref.points].map((p) => [p.x, p.y]);
          const segs = pts.map((p, k) => [k ? "L" : "M", p[0], p[1]]); segs.push(["Z"]);
          items.push({ k: "svg", shape: "path", segs: transformSegs(segs, m), clip, ...svgPaint(cs2, m) });
          continue;
        }
        emitSvgShape(el, el.getScreenCTM(), clip);
      }
    };
    visit(svg);
  }

  // ---- pseudo-elements ----
  // Computed from the pseudo-element's resolved style (WebKit reports used px for offsets and sizes of absolutely
  // positioned boxes), never by inserting copies: DOM changes inside a grid item can trigger a WebKit relayout bug.
  function emitPseudo(el, which) {
    const pcs = getComputedStyle(el, which);
    if (!pcs.content || pcs.content === "none" || pcs.content === "normal") return;
    if (pcs.position !== "absolute") throw new Error("pseudo not absolute on " + el.className);
    if (getComputedStyle(el).position === "static") throw new Error("pseudo containing block is not its element on " + el.className);
    const content = pcs.content.match(/^"(.*)"$/);
    if (!content) throw new Error("pseudo content " + pcs.content);
    const ecs = getComputedStyle(el);
    const b = el.getBoundingClientRect();
    const cbLeft = b.left + parseFloat(ecs.borderLeftWidth), cbTop = b.top + parseFloat(ecs.borderTopWidth);
    const n = (k) => { const v = parseFloat(pcs[k]); if (Number.isNaN(v)) throw new Error(`pseudo ${k} ${pcs[k]} on ${el.className}`); return v; };
    const edge = (side) => n(`padding${side}`) + (pcs[`border${side}Style`] === "none" ? 0 : n(`border${side}Width`));
    const boxSizing = pcs.boxSizing;
    const w = n("width") + (boxSizing === "border-box" ? 0 : edge("Left") + edge("Right"));
    const h = n("height") + (boxSizing === "border-box" ? 0 : edge("Top") + edge("Bottom"));
    const left = cbLeft + n("left"), top = cbTop + n("top");
    const r = rect({ left, top, width: w, height: h });
    const fill = transparent(pcs.backgroundColor) ? null : pcs.backgroundColor;
    const borders = bordersOf(pcs);
    const radius = radiusOf(pcs);
    if (fill || Object.keys(borders).length) items.push({ k: "box", ...r, fill, grad: null, borders, radius, clip: null });
    if (content[1]) {
      const key = probe(pcs);
      const x = left + edge("Left") - origin.left;
      const baseline = top + edge("Top") - origin.top + probes[key];
      const font = fontOf(pcs);
      const chars = [...content[1]];
      if (chars.length !== 1) throw new Error("multi-character pseudo text needs per-character positions");
      items.push({ k: "text", block: blockOf(el) + which, baseline, chars: [{ c: chars[0], x, x2: x + n("width"), node: "p" + ++nodeCounter, font, color: pcs.color }] });
    }
  }

  // ---- walk ----
  function walk(el) {
    const cs = getComputedStyle(el);
    if (!visible(cs) || el.tagName === "SCRIPT" || el.tagName === "ASIDE") return;
    if (el instanceof SVGSVGElement) { emitBox(el, cs); walkSvg(el); return; }
    if (el.tagName === "IMG") { emitBox(el, cs); emitImg(el, cs); return; }
    if (el.tagName === "BR") { items.push({ k: "br", block: blockOf(el) }); return; }
    if (el !== slide) emitBox(el, cs);
    emitPseudo(el, "::before");
    for (const child of [...el.childNodes]) {
      if (child.nodeType === Node.TEXT_NODE) emitText(child);
      else if (child.nodeType === Node.ELEMENT_NODE) walk(child);
    }
    emitPseudo(el, "::after");
  }

  const boxesBefore = [...deck.querySelectorAll("*")].map((el) => [el, el.getBoundingClientRect()]);

  // Layout must not move while measuring (the baseline probes add and remove a hidden element), so compare every
  // element's box with its box before extraction started.
  const scs = getComputedStyle(slide);
  const bgUrl = scs.backgroundImage.match(/url\("?(.*?)"?\)$/)[1];
  walk(slide);
  // Positioned elements with z-index > 0 (the section nav) paint above the slide.
  for (const el of deck.children) {
    if (el.classList.contains("slide") || el === slide) continue;
    const cs = getComputedStyle(el);
    if (visible(cs) && !el.hidden) walk(el);
  }
  for (const [el, before] of boxesBefore) {
    const after = el.getBoundingClientRect();
    for (const k of ["left", "top", "width", "height"]) {
      if (Math.abs(after[k] - before[k]) > 0.01) throw new Error(`layout moved during extraction: ${el.tagName}.${el.className} ${k} ${before[k]} -> ${after[k]}`);
    }
  }
  // Text-box geometry of each HTML text block: its content box, alignment and line height.
  const blocks = {};
  for (const [id, el] of blockEls) {
    const cs = getComputedStyle(el);
    const b = el.getBoundingClientRect();
    const l = parseFloat(cs.borderLeftWidth) + parseFloat(cs.paddingLeft), t = parseFloat(cs.borderTopWidth) + parseFloat(cs.paddingTop);
    const r = parseFloat(cs.borderRightWidth) + parseFloat(cs.paddingRight), btm = parseFloat(cs.borderBottomWidth) + parseFloat(cs.paddingBottom);
    blocks[id] = { ...rect({ left: b.left + l, top: b.top + t, width: b.width - l - r, height: b.height - t - btm }), align: cs.textAlign, whiteSpace: cs.whiteSpace };
  }
  return { background: { src: bgUrl, size: scs.backgroundSize, position: scs.backgroundPosition, color: scs.backgroundColor }, items, probes, blocks,
           backup: slide.classList.contains("backup") };
})()
