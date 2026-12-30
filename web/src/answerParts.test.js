import assert from "node:assert/strict";
import test from "node:test";
import { answerParts } from "./answerParts.js";

test("bold text and both citation forms", () => {
  assert.deepEqual(answerParts("1. **Haut risque** : oui [S1]【S15】."), [
    { text: "1. " }, { bold: [{ text: "Haut risque" }] }, { text: " : oui " },
    { sid: "S1" }, { sid: "S15" }, { text: "." },
  ]);
});

test("a citation inside bold text stays a citation", () => {
  assert.deepEqual(answerParts("**interdits [S3]**"), [{ bold: [{ text: "interdits " }, { sid: "S3" }] }]);
});

test("a power inside bold text stays as written", () => {
  for (const power of ["10**6", "10**-6"]) {
    assert.deepEqual(answerParts(`**Valeur : ${power} [S1]**`), [
      { bold: [{ text: `Valeur : ${power} ` }, { sid: "S1" }] },
    ]);
  }
});

test("a number right after bold text does not keep it open", () => {
  assert.deepEqual(answerParts("**Total :**25 et **bus**"), [
    { bold: [{ text: "Total :" }] }, { text: "25 et " }, { bold: [{ text: "bus" }] },
  ]);
});

test("stars that are not bold markers stay as written", () => {
  for (const text of ["2 ** 3 ** 4", "**never closed", "**two\nlines**", "a * b", "10**6 and 10**3", "(a)**2 + (b)**2"]) {
    assert.deepEqual(answerParts(text), [{ text }]);
  }
});
