// The two readers of the page, without libraries: the linear model as a whole and the text preparation of DistilBERT.
// test_demo.py compares both with Python.

const TAGS = /<[^>]*>/g

/** Words as the linear model sees them, with their places in the text. "Don't" stays one word. */
export function linearWords(text) {
  // Same length as the text, so that the places stay right. toLowerCase() makes two characters of one only in "İ".
  const plain = text.replace(TAGS, tag => ' '.repeat(tag.length)).replace(/İ/g, 'i').toLowerCase().replace(/[‘’]/g, "'")
  return Array.from(plain.matchAll(/[a-z0-9à-ÿ]+(?:'[a-z]+)*/g), m => ({ word: m[0], start: m.index, end: m.index + m[0].length }))
}

export const sigmoid = x => 1 / (1 + Math.exp(-x))

/** Every known word and pair of words counts once and adds its weight. The weight of a pair is split between its two words. */
export class LinearModel {
  constructor({ bias, words, weights }) {
    this.bias = bias
    this.weights = new Map(words.split('|').map((word, i) => [word, weights[i] / 1000]))
    this.vocabulary = new Set(words.split(/[| ]/))      // alone or in a pair
  }

  read(text) {
    const words = linearWords(text), where = new Map()
    const add = (name, ...places) => { if (this.weights.has(name)) (where.get(name) ?? where.set(name, []).get(name)).push(places) }
    words.forEach(({ word }, i) => { add(word, i); if (i) add(`${words[i - 1].word} ${word}`, i - 1, i) })
    let logit = this.bias
    const effect = words.map(() => 0)
    for (const [name, all] of where) {      // a repeated word shares its one weight between the repeats
      const weight = this.weights.get(name)
      logit += weight
      for (const places of all) for (const i of places) effect[i] += weight / all.length / places.length
    }
    return { probability: sigmoid(logit), logit, words: words.map((w, i) => ({ ...w, effect: effect[i] })), known: where.size }
  }
}

const isSpace = c => /\s/u.test(c)
const isPunctuation = c => /[!-/:-@[-`{-~\p{P}]/u.test(c)
const isChinese = c => /[一-鿿㐀-䶿豈-﫿\u{20000}-\u{2FA1F}]/u.test(c)

/** Pieces of words for DistilBERT, as in the BERT tokenizer: small letters without accents, the longest known piece first. */
export class WordPiece {
  static CLS = 101
  static SEP = 102
  static UNKNOWN = 100

  constructor(vocabulary) {
    this.ids = new Map(vocabulary.split(/\r?\n/).filter(Boolean).map((piece, i) => [piece, i]))
  }

  encode(text) {
    const ids = []
    for (const word of this.split(text)) this.pieces(word, ids)
    return ids
  }

  split(text) {
    const words = []
    let word = ''
    const close = () => { if (word) words.push(word); word = '' }
    const clean = Array.from(text.replace(TAGS, ' '), c => c === '\0' || c === '�' || (/\p{C}/u.test(c) && !/[\t\n\r]/.test(c)) ? '' : isChinese(c) ? ` ${c} ` : c).join('')
    for (const c of clean.normalize('NFD').replace(/\p{Mn}/gu, '').toLowerCase()) {
      if (isSpace(c)) close()
      else if (isPunctuation(c)) { close(); words.push(c) } else word += c
    }
    close()
    return words
  }

  pieces(word, ids) {
    const letters = Array.from(word), found = []
    if (letters.length > 100) return ids.push(WordPiece.UNKNOWN)
    for (let start = 0; start < letters.length;) {
      let end = letters.length, id
      for (; end > start; end--) {
        id = this.ids.get((start ? '##' : '') + letters.slice(start, end).join(''))
        if (id !== undefined) break
      }
      if (id === undefined) return ids.push(WordPiece.UNKNOWN)
      found.push(id)
      start = end
    }
    ids.push(...found)
  }

  /** The numbers the network gets. A long text keeps its first quarter and its end. */
  input(text, maxLength = 512) {
    let ids = this.encode(text)
    const room = maxLength - 2, cut = ids.length > room
    if (cut) ids = [...ids.slice(0, maxLength / 4), ...ids.slice(ids.length - (room - maxLength / 4))]
    return { ids: [WordPiece.CLS, ...ids, WordPiece.SEP], cut }
  }
}

/** Several texts of a similar length through DistilBERT at once. Returns the probability of a positive answer for each. */
export async function positive(ort, session, inputs, temperature) {
  const shape = [inputs.length, Math.max(...inputs.map(input => input.ids.length))], ids = new BigInt64Array(shape[0] * shape[1]), mask = ids.slice()
  inputs.forEach((input, row) => input.ids.forEach((id, i) => { ids[row * shape[1] + i] = BigInt(id); mask[row * shape[1] + i] = 1n }))
  const { logit } = await session.run({ ids: new ort.Tensor('int64', ids, shape), mask: new ort.Tensor('int64', mask, shape) })
  return Array.from(logit.data, value => sigmoid(value / temperature))
}

// A full stop after these does not end a sentence. The second list counts only before a small letter: "etc. The end" has two sentences.
const TITLE = /(?:^|[\s("“‘\[])(?:Mr|Mrs|Ms|Dr|St|vs|[A-Z])\.$/
const SHORT = /(?:^|[\s("“‘\[])(?:mr|mrs|ms|dr|st|jr|sr|prof|inc|ltd|co|bros|vs|etc|ex|esp|approx|feat|incl|min|mins|hrs|yrs|lbs|vol|pt|ep|\p{L}|\p{L}(?:\.\p{L})+)\.$/iu
// "Airplane! is funny": a name with a mark of its own, and the sentence goes on.
const NAME = /\p{Lu}\p{Ll}+[!?]+$/u, GOES_ON = /^\s*(?:is|was|isn't|wasn't|are|were|has|had|does|did|will|would|and|or|as|in|on|at|for|from|with|which|that)\s/
// A stop without a space after it needs a whole word on both sides: "great movie!great cast", but not "P!nk", "don?t", "3.5" or "watch?v=".
const WORD_BEFORE = /(?=\p{L}*[aeiouy])\p{L}{2,}[.!?]+$/iu, WORD_AFTER = /^(?!(?:re|ve|ll)\b)(?:[ia]|\p{L}{2,})(?:['’]\p{L}+)?(?![\p{L}\p{N}_=&/@])/iu
const ADDRESS = /:\/\/|www\.|@|\.(?:com?|net|org|uk|tv|edu|gov|info|html?)\b/i

/** Does the stop between these two parts of a line end a sentence? Text typed without capital letters or spaces counts too. */
function ends(stop, before, after) {
  if (!after.trim()) return true
  if (/^\s*\(?\p{N}{1,2}\.\)?$/u.test(before)) return false                                     // "1. The plot" in a list
  if (/^\s+["'“‘(\[]*[\p{Lu}\p{N}]/u.test(after)) return !TITLE.test(before)
  if (/^\p{L}/u.test(after)) {
    const number = /\p{N}[.!?]+$/u.test(before)
    if (!WORD_AFTER.test(after) || !(number || WORD_BEFORE.test(before)) || SHORT.test(before) || ADDRESS.test(before.match(/\S*$/)[0] + after.match(/^\S*/)[0])) return false
    if (/^\p{Lu}/u.test(after)) return true                                                     // "in 2019.It was"
    if (number && stop.includes('.')) return false
  } else if (!/^\s+["'“‘(\[]*\p{Ll}/u.test(after)) return false
  if (stop === '.') return !SHORT.test(before)
  return /^[!?]+$/.test(stop) && !(NAME.test(before) && GOES_ON.test(after))                 // not after "Wait..." and not after '"Why?"'
}

/** Sentences with their places: up to . ! ? with the quotes that follow, or up to a line break. */
export function sentences(text) {
  const found = []
  for (const m of text.matchAll(/[^\n]+/g)) {
    let start = 0
    const line = m[0]
    for (const stop of line.matchAll(/[.!?…]+["'”’)\]]*/g)) {
      const end = stop.index + stop[0].length
      if (!ends(stop[0], line.slice(start, end), line.slice(end))) continue
      found.push([m.index + start, m.index + end])
      start = end
    }
    if (line.slice(start).trim()) found.push([m.index + start, m.index + line.length])
  }
  return found.map(([start, end]) => {
    const piece = text.slice(start, end), lead = piece.length - piece.trimStart().length
    return { start: start + lead, end: start + piece.trimEnd().length }
  }).filter(s => /[\p{L}\p{N}]/u.test(text.slice(s.start, s.end)))
}

// Words that English needs all the time and its neighbours do not have.
const COMMON = new Set(('the and of to it this that these with for but you your they them their she his her is had have not are from were which would could should can '
  + 'does did what who when how why there here than then been because about into out more most some only just very its my our by as if all one like even never ever much well too really').split(' '))

// Words of short reviews in the neighbouring languages that English does not have.
const THEIRS = new Set(('un una el las es que pero muy por está película pelicula buena buen mala mucho mejor peor maravillosa aburrida le les est cette très je mais qui c\'est j\'ai nul génial magnifique ennuyeux '
  + 'der das ein eine einen und ist nicht sehr aber auch für mir mich ich toller tolle schlecht langweilig wunderbar il di è ho molto della bello bellissimo brutto noioso '
  + 'uma não muito filme bom ruim nie jest bardzo dobry polecam nudny niet een det och ikke').split(' '))
// English shares these with them. They count as English when nothing else speaks for another language.
const SHARED = new Set('a an was in i he me we be at so on no'.split(' '))

/** Is the text probably in another language: another alphabet, or no common English word and too few words that occur in the linear model?
    Two or three words also need a sign of the other language: "Instant classic" is as unknown to the model as "Film stupendo".
    On 5,000 validation reviews it never says so, on single sentences from them in fewer than 1 of 1,000. */
export function foreign(text, vocabulary) {
  const letters = text.match(/\p{L}/gu) ?? []
  if (letters.filter(c => !/[a-zà-ÿ]/i.test(c)).length > letters.length * .2) return true
  const rest = text.replace(/\p{Lu}[\p{Ll}'’]+(?:[\s-]+\p{Lu}[\p{Ll}'’]+)+/gu, ' ')      // without names and titles: "Das Boot rocks" is English
  const words = linearWords(rest).map(w => w.word).filter(word => /[a-zà-ÿ]/.test(word))
  const theirs = words.some(word => THEIRS.has(word)) || (rest.match(/(?<![\p{L}'’])\p{Ll}\p{L}*/gu) ?? []).some(word => /[^a-z]/.test(word) && !vocabulary.has(word))      // "génial", but not "cliché"
  if (words.length < (theirs ? 2 : 4) || words.some(word => COMMON.has(word) || /'(?:s|t|re|ve|ll|d|m)$/.test(word) || (!theirs && SHARED.has(word)))) return false
  return words.filter(word => vocabulary.has(word)).length < words.length * .67
}
