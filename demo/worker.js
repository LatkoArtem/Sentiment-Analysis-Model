// DistilBERT in a separate thread, so the page never freezes. Sends the answers step by step and drops old work when the text changes.
import * as ort from './vendor/ort.wasm.min.js'
import { WordPiece, positive } from './models.js'

let session, pieces, settings, current = 0
const pause = () => new Promise(done => setTimeout(done))

/** Reads a file with its progress. The large one is kept by the browser until the model changes. */
async function file(url, key, total, progress) {
  const cache = key && await caches.open('review-tone').catch(() => null)
  const kept = await cache?.match(key)
  if (kept) return kept.arrayBuffer()
  const answer = await fetch(url)
  if (!answer.ok) throw new Error(`${url}: ${answer.status}`)
  const bytes = new Uint8Array(total), reader = answer.body.getReader()
  let at = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    if (at + value.length > total) throw new Error(`${url} is larger than expected`)
    bytes.set(value, at)
    progress(at += value.length)
  }
  if (at !== total) throw new Error(`${url} is not complete`)
  if (cache) {
    for (const old of await cache.keys()) await cache.delete(old)
    await cache.put(key, new Response(bytes)).catch(() => {})
  }
  return bytes.buffer
}

async function load() {
  const [about, vocabulary] = await Promise.all(['model/distilbert.json', 'model/vocab.txt'].map(async url => {
    const answer = await fetch(url)
    if (!answer.ok) throw new Error(`${url}: ${answer.status}`)
    return answer
  }))
  settings = await about.json()
  pieces = new WordPiece(await vocabulary.text())
  postMessage({ type: 'progress', done: 0, total: settings.bytes })
  let told = 0
  const bytes = await file('model/distilbert-int8.onnx', `https://model/${settings.sha256}`, settings.bytes, done => {
    if (done - told > 5e5 || done === settings.bytes) postMessage({ type: 'progress', done: told = done, total: settings.bytes })
  })
  ort.env.wasm.numThreads = 1      // more threads need headers that GitHub Pages does not send
  const vendor = name => new URL(`./vendor/ort-wasm-simd-threaded.${name}`, import.meta.url).href
  ort.env.wasm.wasmPaths = { mjs: vendor('js'), wasm: vendor('wasm') }
  session = await ort.InferenceSession.create(new Uint8Array(bytes), { executionProviders: ['wasm'] })
  await scores(['Warm up.'])
  postMessage({ type: 'ready' })
}

/** The probability of a positive answer for every text, a few texts of a similar length at a time. */
async function scores(texts, still = () => true, each = () => {}) {
  const inputs = texts.map((text, i) => ({ i, ...pieces.input(text, settings.maxLength) })).sort((a, b) => a.ids.length - b.ids.length)
  const out = []
  for (let start = 0; start < inputs.length;) {
    const size = Math.max(1, Math.min(8, Math.floor(400 / inputs[start].ids.length)))
    const part = inputs.slice(start, start + size)
    const found = (await positive(ort, session, part, settings.temperature)).map((p, row) => [part[row].i, p])
    for (const [i, p] of found) out[i] = p
    start += size
    await pause()      // lets a newer text come in
    if (!still()) return null
    each(found)
  }
  return out
}

/** lines: places of the sentences. words: places of the words with the number of their sentence and their own number. */
async function read({ id, text, lines, words }) {
  const still = () => id === current, tell = message => postMessage({ type: 'answer', id, ...message })
  const started = performance.now()
  const line = ([start, end]) => text.slice(start, end)
  const whole = await scores([text], still)
  if (!whole) return
  tell({ whole: whole[0], cut: pieces.input(text, settings.maxLength).cut })
  const alone = lines.length > 1 ? await scores(lines.map(line), still) : whole
  if (!alone) return
  tell({ alone })
  const total = words.length + (lines.length > 1 ? lines.length : 0)
  let done = 0
  const count = (kind, number = i => i) => found => { done += found.length; tell({ [kind]: found.map(([i, p]) => [number(i), p]), done, total }) }
  if (!await scores(words.map(([start, end, n]) => text.slice(lines[n][0], start) + text.slice(end, lines[n][1])), still, count('words', i => words[i][3]))) return
  if (lines.length > 1 && !await scores(lines.map(([start, end]) => text.slice(0, start) + text.slice(end)), still, count('without'))) return
  tell({ finished: true, seconds: (performance.now() - started) / 1000 })
}

let queue = Promise.resolve()
onmessage = ({ data }) => {
  if (data.type === 'load') load().catch(error => postMessage({ type: 'failed', message: String(error) }))
  else {
    current = data.id
    if (data.type === 'read') queue = queue.then(() => data.id === current && read(data)).catch(error => postMessage({ type: 'failed', message: String(error) }))
  }
}
