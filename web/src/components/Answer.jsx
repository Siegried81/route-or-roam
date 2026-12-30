import { answerParts } from "../answerParts.js";

// Final answer with its bold text and [S#] citations drawn instead of shown as raw markup.
export default function Answer({ text, passages, cited }) {
  if (!text) return <div className="answer empty">(no answer)</div>;
  const bySid = Object.fromEntries((passages || []).map((p) => [p.sid, p]));
  const draw = (part, i) => {
    if (part.bold) return <strong key={i}>{part.bold.map(draw)}</strong>;
    if (part.sid) return <CiteChip key={i} sid={part.sid} passage={bySid[part.sid]} verified={cited.includes(part.sid)} />;
    return part.text;
  };
  return <div className="answer">{answerParts(text).map(draw)}</div>;
}

export function CiteChip({ sid, passage, verified = true }) {
  const title = passage
    ? `${sid} · ${passage.source}${passage.injection_markers.length ? " · FLAGGED" : ""}\n\n${passage.text}`
    : `${sid}: no retrieved passage has this id`;
  const cls = !passage ? "bad" : passage.injection_markers.length ? "flagged" : verified ? "" : "unverified";
  return (
    <span className={`cite ${cls}`} title={title} tabIndex={0} aria-label={title}>
      {sid}
    </span>
  );
}
