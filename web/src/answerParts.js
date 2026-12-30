// Splits an answer into plain text, bold text and [S#] citations, so Answer.jsx only draws them.
// Bold is the only markdown handled: it is what the models write (281 of the 400 answers of r130e).
// They sometimes write 【S#】 instead of [S#]. A citation inside bold text stays a citation.
// Stars right after a letter, digit or ")" are a power (10**6), not bold;
// with a number right after them too, they do not close bold text either.
const PART_RE = /(?<![\w)])\*\*(?=\S)(.+?)(?<=\S)\*\*(?!(?<=[\w)]\*\*)-?\d)|\[(S\d+)\]|【(S\d+)】/g;

export function answerParts(text) {
  const parts = [];
  let last = 0;
  for (const m of text.matchAll(PART_RE)) {
    if (m.index > last) parts.push({ text: text.slice(last, m.index) });
    parts.push(m[1] ? { bold: answerParts(m[1]) } : { sid: m[2] || m[3] });
    last = m.index + m[0].length;
  }
  if (last < text.length) parts.push({ text: text.slice(last) });
  return parts;
}
