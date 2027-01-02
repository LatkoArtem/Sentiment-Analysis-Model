import { LinearModel, foreign, linearWords, sentences, sigmoid } from './models.js'
import { TEXT } from './text.js'

const $ = id => document.getElementById(id)
// Every page of latkoartem.github.io shares one storage, so the keys carry the name of this one.
const saved = (key, area = 'localStorage') => { try { return window[area].getItem(`review-tone.${key}`) } catch { return null } }
const keep = (key, value, area = 'localStorage') => { try { window[area].setItem(`review-tone.${key}`, value) } catch { /* private mode */ } }
const json = url => fetch(url).then(answer => { if (!answer.ok) throw new Error(`${url}: ${answer.status}`); return answer.json() })
const ICONS = { up: '<path d="M3 8h10M8 3v10"/>', down: '<path d="M3 8h10"/>', even: '<path d="M3.5 5.5h9M8 1v9M3.5 14h9"/>', ok: '<path d="m3.5 8.5 3 3 6-7"/>', miss: '<path d="m4 4 8 8M12 4l-8 8"/>' }
const icon = name => `<svg viewBox="0 0 16 16" aria-hidden="true">${ICONS[name]}</svg>`
const safe = text => text.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c])
const EDGE = .15                                   // closer than this to 50% the page says "could be either"
// Change of log odds for the three strengths of colour. Rounding to 8 bits alone moves an answer of DistilBERT by about .2.
const LEVELS = { distilbert: [.4, 1, 2.5], linear: [.25, 1, 2.5] }

let lang = Object.keys(TEXT).find(key => key === saved('lang')) ?? (navigator.language?.startsWith('uk') ? 'uk' : 'en')
let t = TEXT[lang]
let linear, examples, compare                      // data files
let text = '', plan, view = 'distilbert'           // what is read, its sentences and words, the model on screen
let bert = { state: 'idle' }, worker, job = 0, results = {}
let before                                         // the last answer of DistilBERT to this text, while it reads the changed one
let full = false, broken = false, word = 0         // the field is full; no data files; the word the keyboard is on

// In Ukrainian a number of four digits is written without a space.
const num = (v, digits = 0) => v.toLocaleString(lang === 'uk' ? 'uk' : 'en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits, useGrouping: lang === 'uk' ? 'min2' : true })
/** Never 100%: the models are not. */
const percent = p => Math.min(99, Math.max(1, Math.round(p * 100)))
const side = p => Math.abs(p - .5) < EDGE ? 'even' : p > .5 ? 'up' : 'down'
const sign = { up: '+', down: '−', even: '±' }
const odds = p => { const q = Math.min(1 - 1e-6, Math.max(1e-6, p)); return Math.log(q / (1 - q)) }
const said = p => side(p) === 'even' ? `${t.even}, ${t.share(percent(Math.max(p, 1 - p)), p >= .5)}` : t.share(percent(Math.max(p, 1 - p)), p > .5)
const level = (effect, model) => { const n = LEVELS[model].filter(x => Math.abs(effect) >= x).length; return n ? (effect > 0 ? 'u' : 'd') + n : '' }

/* ---------- reading ---------- */

function read(typing) {
  before = typing ? results.distilbert?.whole ?? before : undefined
  remember()
  keep('text', text, 'sessionStorage')
  const lines = sentences(text), words = []
  for (const { word, start, end } of linearWords(text)) {
    const n = lines.findIndex(line => start >= line.start && end <= line.end)
    if (n >= 0) words.push({ word, start, end, n })
  }
  plan = { text, lines, words }
  if (!words.length) before = undefined
  results = { linear: words.length ? readLinear() : null, distilbert: recall() }
  job++
  worker?.postMessage({ type: 'stop', id: job })
  clearTimeout(read.timer)
  if (bert.state === 'ready' && words.length) read.timer = setTimeout(askWorker, typing ? 500 : 0)
  render()
}

/** What DistilBERT has said about single sentences. While a person types, the sentences that stay as they were keep their marks. */
const known = new Map()
const wordsOf = n => plan.words.flatMap((w, i) => w.n === n ? [i] : [])

function remember() {
  const r = results.distilbert
  if (!r) return
  if (known.size > 500) known.clear()
  plan.lines.forEach(({ start, end }, n) => {
    const own = wordsOf(n)
    if (r.alone[n] !== undefined && own.every(i => i in r.words)) known.set(plan.text.slice(start, end), { alone: r.alone[n], words: own.map(i => [r.words[i], r.after[i]]) })
  })
}

function recall() {
  const r = { alone: [], words: [], after: [], without: [] }
  plan.lines.forEach(({ start, end }, n) => {
    const old = known.get(text.slice(start, end))
    if (!old) return
    r.alone[n] = old.alone
    wordsOf(n).forEach((i, k) => { [r.words[i], r.after[i]] = old.words[k] })
  })
  return r
}

function readLinear() {
  const score = part => linear.read(part).probability
  const parts = plan.lines.map(({ start, end }) => linear.read(text.slice(start, end)))
  const effects = new Map(plan.lines.flatMap(({ start }, n) => parts[n].words.map(w => [start + w.start, w.effect])))
  return {
    whole: score(text), alone: parts.map(p => p.probability), finished: true,
    words: plan.words.map(w => effects.get(w.start) ?? 0),
    without: plan.lines.length > 1 ? plan.lines.map(({ start, end }) => score(text.slice(0, start) + text.slice(end))) : [],
  }
}

function askWorker() {
  worker.postMessage({ type: 'read', id: job, text, lines: plan.lines.map(l => [l.start, l.end]), words: plan.words.map((w, i) => [w.start, w.end, w.n, i]).filter(([,,, i]) => !(i in results.distilbert.words)) })
}

function loadBert() {
  worker?.terminate()
  bert = { state: 'loading', done: 0, total: 0 }
  worker = new Worker('worker.js', { type: 'module' })
  worker.onerror = event => { console.error(event.message || 'worker.js or a file it imports did not load'); bert = { state: 'failed' }; render() }
  worker.onmessage = ({ data }) => {
    if (data.type === 'progress') bert = { ...bert, ...data }
    if (data.type === 'failed') { console.warn(data.message); bert = { state: 'failed' }; results.distilbert = null; worker.terminate(); worker = null }
    if (data.type === 'ready') { bert = { state: 'ready' }; if (plan?.words.length) { results.distilbert = recall(); askWorker() } }
    if (data.type === 'answer') {
      if (data.id !== job) return
      const r = results.distilbert
      for (const [i, p] of data.words ?? []) {
        const n = plan.words[i].n
        r.words[i] = odds(r.alone[n]) - odds(p)
        r.after[i] = p
      }
      for (const [i, p] of data.without ?? []) r.without[i] = p
      // Sentences read before keep their number: in another company the same one comes out a few points different.
      if (data.alone) r.alone = data.alone.map((p, n) => plan.lines.length > 1 ? r.alone[n] ?? p : p)
      for (const key of ['whole', 'cut', 'done', 'total', 'finished', 'seconds']) if (key in data) r[key] = data[key]
    }
    render()
  }
  worker.postMessage({ type: 'load' })
  render()
}

/* ---------- the review tab ---------- */

const shown = () => bert.state === 'ready' && view === 'distilbert' ? 'distilbert' : 'linear'
let planned = 0
function render() { if (!planned) planned = requestAnimationFrame(() => { planned = 0; draw() }) }

function draw() {
  if (broken) return void ($('verdict').innerHTML = `<p class="empty">${t.broken}</p><button type="button" class="button" id="reload">${t.again}</button>`)
  if (!compare) return
  const empty = !plan?.words.length, model = shown(), r = results[model]
  $('count').innerHTML = (full ? `<span class="warn">${t.full(num($('text').maxLength))}</span>` : `<span>${t.count(empty ? 0 : plan.words.length, plan?.lines.length ?? 0)}</span>`) + `<span>${t.here}</span>`
  $('clear').disabled = !text
  for (const choice of document.querySelectorAll('.pick, .phrase')) choice.setAttribute('aria-pressed', choice.dataset.text === text)
  $('lines-box').hidden = $('moved-box').hidden = empty
  if (empty) $('verdict').innerHTML = /\p{L}/u.test(text) ? `<p class="empty"><span class="warn">${t.otherLanguage}</span></p>` : `<p class="empty">${t.empty}</p>`
  else { drawVerdict(model, r); drawLines(model, r); drawMoved(r) }
  drawLoading()
  if (!$('compare').hidden) drawSame()
}

function drawVerdict(model, r) {
  const ready = bert.state === 'ready', busy = r.whole === undefined, strange = foreign(text, linear.vocabulary)
  const choice = ['distilbert', 'linear'].map(m => `<button type="button" data-model="${m}" aria-pressed="${m === model}" ${m === 'distilbert' && !ready ? 'disabled' : ''}>${t.names[m]}</button>`).join('')
  const p = r.whole ?? before, pale = busy || strange ? 'pale' : ''      // no number is shown before there is an answer
  const at = p === undefined ? '' : side(p), up = p > .5
  const state = !at ? `<span class="state pale">${t.reading}</span>`
    : `<span class="state ${pale || at}">${icon(at)}${at === 'even' ? t.even : up ? t.positive : t.negative}</span><span class="sure">${busy ? t.updating : at === 'even' ? t.leans(up) : t.sure(percent(Math.max(p, 1 - p)))}</span>`
  const right = (compare.phrases.find(x => x.text === text) ?? examples.find(x => x.text === text))?.positive      // known for the test phrases and the examples
  const miss = !busy && right != null && (at === 'even' || up !== !!right) ? `<p class="aside">${t.miss(right, at !== 'even')}</p>` : ''
  const focus = document.activeElement?.dataset?.model
  $('verdict').innerHTML = `${strange ? `<p class="warn">${t.foreign}</p>` : ''}<div class="said"><span role="status" class="said">${state}</span><div class="models ${ready ? '' : 'single'}" role="group" aria-label="${t.switch}">${choice}</div></div>
    <div class="scale ${pale}" aria-hidden="true">${at ? `<i style="flex-grow:${100 - percent(p)}"></i><i style="flex-grow:${percent(p)}"></i>` : ''}</div>
    <p class="ends">${at ? `<span>${t.share(100 - percent(p), false)}</span><span>${t.share(percent(p), true)}</span>` : '&nbsp;'}</p>${miss}${r.cut ? `<p class="aside">${t.cut}</p>` : ''}`
  if (focus) $('verdict').querySelector(`[data-model=${focus}]`)?.focus()
}

function drawLoading() {
  const box = $('loading'), mb = v => num(v / 1e6), key = bert.state + (bert.total ? 1 : 0) + lang
  if (box.dataset.key !== key) {
    box.dataset.key = key
    box.innerHTML = { idle: () => `<p>${t.offer}</p><button type="button" class="button" id="get">${t.get(num(compare.models.distilbert.mb))}</button>`, loading: () => '<p></p><progress max="1"></progress>',
      failed: () => `<p>${t.failed}</p><button type="button" class="button" id="get">${t.again}</button>`, ready: () => '' }[bert.state]()
  }
  if (bert.state === 'loading') {
    const all = bert.total && bert.done === bert.total
    box.querySelector('p').innerHTML = bert.total && !all ? t.loading(mb(bert.done), mb(bert.total)) : t.starting
    const bar = box.querySelector('progress')
    bar.setAttribute('aria-label', 'DistilBERT')
    if (bert.total) bar.value = bert.done / bert.total
  }
}

function drawLines(model, r) {
  $('progress').innerHTML = r.finished ? (r.seconds ? t.took(num(Math.max(.1, r.seconds), r.seconds < 10 ? 1 : 0)) : '') : r.total ? t.working(r.done, r.total) : t.reading
  const focus = $('lines').contains(document.activeElement)
  word = Math.min(word, plan.words.length - 1)
  $('lines').innerHTML = plan.lines.map((line, n) => {
    const p = r.alone[n], at = p === undefined ? 'even' : side(p)
    let html = '', from = line.start
    plan.words.forEach((w, i) => {
      if (w.n !== n) return
      const effect = r.words[i]
      html += safe(text.slice(from, w.start)) + `<mark data-i="${i}" tabindex="${i === word ? 0 : -1}" class="${effect === undefined ? 'waiting' : level(effect, model)}">${safe(text.slice(w.start, w.end))}</mark>`
      from = w.end
    })
    html += safe(text.slice(from, line.end))
    return `<li class="line ${p === undefined ? '' : at}"><span class="no" aria-hidden="true">${n + 1}</span><span class="sign" aria-hidden="true">${p === undefined ? '' : sign[at]}</span>
      <span class="said-line" lang="en">${html}</span><span class="tone">${p === undefined ? '' : `<span aria-hidden="true">${percent(p)}%</span><span class="hidden">${t.lineLabel(n + 1, said(p))}</span>`}</span></li>`
  }).join('')
  $('legend').innerHTML = `<span>${t.legend[0]}</span><span><mark class="u2">${t.legendWords[0]}</mark> ${t.legend[1]}</span><span><mark class="d2">${t.legendWords[1]}</mark> ${t.legend[2]}</span><span>${t.hint[model]}</span>`
  if (focus) $('lines').querySelector('[tabindex="0"]').focus({ preventScroll: true })
}

/** The table under the text: sentences taken out of the whole text, or words if there is only one sentence. */
function drawMoved(r) {
  const byLine = plan.lines.length > 1, box = $('moved')
  // Until the new table is counted, the box keeps its height, and while a person types also the old table.
  const old = !r.finished && before !== undefined && box.querySelector('table')
  if (!r.finished) box.style.minHeight ||= `${box.offsetHeight}px`
  else box.style.minHeight = ''
  box.classList.toggle('old', !!old)
  if (old) return
  $('moved-title').textContent = byLine ? t.movedLines : t.movedWords
  if (!r.finished) return void (box.innerHTML = `<p class="empty">${t.reading}</p>`)
  const after = byLine ? r.without : r.after ?? r.words.map(effect => sigmoid(odds(r.whole) - effect))
  const rows = after.map((p, i) => ({ i, p, change: r.whole - p })).filter(x => Math.abs(x.change) >= .02).sort((a, b) => Math.abs(b.change) - Math.abs(a.change)).slice(0, 6)
  if (!rows.length) return void (box.innerHTML = `<p class="empty">${byLine ? t.nothingLines : t.nothing}</p>`)
  const widest = Math.max(.5, Math.abs(rows[0].change))
  box.innerHTML = `<table><thead><tr><th>${byLine ? t.sentence : t.word}</th><th class="effect">${t.effect}</th><th class="num">${t.without}</th></tr></thead><tbody>${rows.map(({ i, p, change }) => {
    const what = byLine ? text.slice(plan.lines[i].start, plan.lines[i].end) : text.slice(plan.words[i].start, plan.words[i].end)
    const width = Math.max(1.5, Math.abs(change) / widest * 50), points = Math.round(Math.abs(change) * 100), at = change > 0 ? 'up' : 'down'
    return `<tr><td class="what" title="${safe(what)}" lang="en">${byLine ? `<span class="no">${i + 1}</span>` : ''}<span>${safe(what)}</span></td>
      <td class="effect"><div><span class="shift" aria-hidden="true"><i class="${at}" style="width:${width}%;left:${change > 0 ? 50 : 50 - width}%"></i></span><span class="num ${at}-text">${sign[at]}${points}<span class="unit"> ${t.points(points)}</span></span></div></td>
      <td class="num" data-name="${t.without}">${percent(p)}%</td></tr>`
  }).join('')}</tbody></table>`
}

/* ---------- the compare tab ---------- */

const ORDER = ['first', 'linear', 'network', 'distilbert']
const models = () => ORDER.filter(m => compare.models[m])
const recorded = () => compare.phrases.find(p => p.text === text) ?? compare.examples.find(e => e.key === examples.find(x => x.text === text)?.key)

function drawSame() {
  const old = recorded()
  const rows = models().map(m => {
    const inPage = m === 'linear' || m === 'distilbert'
    const p = m === 'linear' ? results.linear?.whole : m === 'distilbert' && results.distilbert?.whole !== undefined ? results.distilbert.whole : old?.answers[m]
    const source = m === 'linear' || (m === 'distilbert' && results.distilbert?.whole !== undefined) ? t.live : p !== undefined ? t.recorded : inPage ? (bert.state === 'loading' || bert.state === 'ready' ? t.waiting : t.off) : t.absent
    const at = p === undefined ? '' : side(p)
    return `<tr><td class="name"><b>${t.names[m]}</b></td><td>${p === undefined ? '' : `<span class="dot ${at}">${icon(at)}${at === 'even' ? t.even : at === 'up' ? t.positive : t.negative}</span>`}</td>
      <td class="bar-cell">${p === undefined ? '' : `<span class="meter" aria-hidden="true"><i style="flex-grow:${100 - percent(p)}"></i><i style="flex-grow:${percent(p)}"></i></span><span class="num">${t.share(percent(p), true)}</span>`}</td><td class="source">${source}</td></tr>`
  })
  const box = $('same')
  if (box) box.innerHTML = plan?.words.length ? `<p class="quote" lang="en">${safe(text.length > 220 ? text.slice(0, 220).replace(/\s+\S*$/, '') + '…' : text)}</p><table class="four"><tbody>${rows.join('')}</tbody></table>` : `<p class="empty">${t.empty}</p>`
}

function drawCompare() {
  const list = models(), head = t.head
  const pc = v => `${num(v * 100, 1)}%`
  // Both tests on one scale from 40 to 100%, so that the bars can be compared.
  const place = v => ((v - .4) / .6 * 100).toFixed(1)
  const figure = (value, [low, high], digits) => `<span><b>${pc(value)}</b> <small>${num(low * 100, digits)}–${num(high * 100, digits)}</small><span class="range" aria-hidden="true"><i style="left:${place(low)}%;right:${(100 - place(high)).toFixed(1)}%"></i><b style="left:${place(value)}%"></b></span></span>`
  const best = Math.max(...list.map(m => compare.models[m].reviews))
  const scores = list.map(m => {
    const s = compare.models[m]
    return `<tr class="${s.reviews === best ? 'best' : ''}"><td class="name">${t.names[m]}<small>${t.about[m]}${s.runs > 1 ? ` ${t.runs(s.runs)[0].toUpperCase() + t.runs(s.runs).slice(1)}.` : ''}</small></td>
      <td class="num" data-name="${head[1]}">${figure(s.reviews, s.reviews_range, 1)}</td><td class="num" data-name="${head[2]}">${figure(s.phrases, s.phrases_range, 0)}</td>
      <td class="num" data-name="${head[3]}">${pc(s.pairs)}</td><td class="num" data-name="${head[4]}">${s.mb ? t.mb(num(s.mb, s.mb < 1 ? 1 : 0)) : ''}</td></tr>`
  }).join('')
  const mark = (p, good) => { const ok = (p > .5) === !!good, name = ok ? t.right : t.wrong; return `<span class="cell"><span class="${ok ? 'fine' : 'miss'}">${icon(ok ? 'ok' : 'miss')}</span><span class="hidden">${name}</span></span>` }
  const open = Array.from(document.querySelectorAll('.report details'), group => group.open)      // stays as it was when the language changes
  const kinds = [...new Set(compare.phrases.map(p => p.kind))].map((kind, i) => {
    const rows = compare.phrases.filter(p => p.kind === kind)
    return `<details ${open[i] ?? (!i && innerWidth >= 768) ? 'open' : ''}><summary><span>${t.kinds[kind]}</span>${list.map(m => `<span class="cell">${rows.filter(p => (p.answers[m] > .5) === !!p.positive).length}<span aria-hidden="true">/</span><span class="hidden"> / </span>${rows.length}</span>`).join('')}</summary>${rows.map(p =>
      `<div class="row"><button type="button" class="phrase" data-text="${safe(p.text)}" aria-pressed="false"><i class="${p.positive ? 'up-text' : 'down-text'}" aria-hidden="true">${sign[p.positive ? 'up' : 'down']}</i><span lang="en">${safe(p.text)}</span><span class="hidden">, ${p.positive ? t.positive : t.negative}</span></button>${list.map(m => mark(p.answers[m], p.positive)).join('')}</div>`).join('')}</details>`
  }).join('')
  const mistakes = t.mistakes ? `<section><h2>${t.mistakesTitle}</h2><ul class="box mistakes">${t.mistakes.map(([what, why]) => `<li><b>${what}</b><p>${why}</p></li>`).join('')}</ul></section>` : ''
  $('compare').innerHTML = `<h1 class="hidden">${t.tabCompare}</h1><section><h2>${t.sameTitle}</h2><p>${t.sameLead}</p><div class="box" id="same"></div></section>
    <section><h2>${t.scoresTitle}</h2><p>${t.scoresLead(num(compare.reviews), compare.copies)}</p><div class="box"><table class="scores"><thead><tr>${head.map((h, i) => `<th class="${i ? 'num' : ''}">${h}</th>`).join('')}</tr></thead><tbody>${scores}</tbody></table></div><p>${t.guess}</p></section>
    <section><h2>${t.reportTitle}</h2><p>${t.reportLead}</p><div class="box report" style="--n:${list.length}"><div class="names" aria-hidden="true"><span></span>${list.map(m => `<span>${t.names[m]}</span>`).join('')}</div>${kinds}</div></section>${mistakes}`
  drawSame()
}

/* ---------- page ---------- */

function setText(value) { $('text').value = text = value; full = false; word = 0; read() }

function setLanguage(next) {
  t = TEXT[lang = next]
  document.documentElement.lang = lang
  document.title = t.title
  for (const el of document.querySelectorAll('[data-t]')) el.innerHTML = el.role === 'tab' ? `<span>${t[el.dataset.t]}</span>` : t[el.dataset.t]
  for (const b of document.querySelectorAll('[data-lang]')) b.setAttribute('aria-pressed', b.dataset.lang === lang)
  document.querySelector('.lang').setAttribute('aria-label', t.language)
  document.querySelector('.tabs').setAttribute('aria-label', t.tabs)
  $('text').placeholder = t.placeholder
  $('about').innerHTML = t.aboutText.map(p => `<p>${p}</p>`).join('')
  if (compare) drawData()
  render()
}

/** The parts that need the data files. */
function drawData() {
  const c = compare.calibration
  $('how').innerHTML = t.howText.map((p, i) => `<p>${p}${i === t.howText.length - 1 && c ? ' ' + t.calibration(...[c.from * 100, c.right * 100, c.reviews, c.below.right * 100, c.below.said * 100].map(x => num(Math.round(x)))) : ''}</p>`).join('')
  const plus = p => `<i class="${p.positive ? 'up-text' : 'down-text'}" aria-hidden="true">${sign[p.positive ? 'up' : 'down']}</i>`
  const pick = (value, label) => `<li><button type="button" class="pick" data-text="${safe(value)}" aria-pressed="false">${label}</button></li>`
  const pairs = [1, 34, 41].map(n => compare.phrases.filter(p => p.pair === n)).map(pair => `<ul class="pair">${pair.map(p => pick(p.text, `${plus(p)}<span lang="en">${safe(p.text)}</span>`)).join('')}</ul>`)
  $('examples').innerHTML = `<h2>${t.longer}</h2><ul>${examples.map(e => pick(e.text, t.titles[e.key])).join('')}</ul><h2>${t.pairs}</h2><p>${t.pairsNote}</p>${pairs.join('')}`
  drawCompare()
}

const places = { review: 0, compare: 0 }           // how far each tab was scrolled

function setTab(name, { focus, top, back } = {}) {
  const left = $('review').hidden ? 'compare' : 'review'
  if (left !== name) {
    places[left] = scrollY
    if (!back) history.pushState(null, '', name === 'compare' ? '#compare' : location.pathname + location.search)
  }
  for (const tab of ['review', 'compare']) {
    const on = tab === name, button = $(`tab-${tab}`)
    $(tab).hidden = !on
    button.setAttribute('aria-selected', on)
    button.tabIndex = on ? 0 : -1
    if (on && focus) button.focus()
  }
  draw()
  if (left !== name) scrollTo(0, top ? 0 : places[name])
}

function tip(mark) {
  const box = $('tip'), i = +mark?.dataset.i, r = results[shown()], effect = r?.words[i]
  if (!mark || !(i >= 0) || effect === undefined) return void (box.hidden = true)
  const before = r.alone[plan.words[i].n], word = safe(mark.textContent)
  box.innerHTML = r.after ? t.tip(word, `${percent(before)}%`, `${percent(r.after[i])}%`) : t.tipLinear(word, `${effect < 0 ? '−' : '+'}${num(Math.abs(effect), 2)}`)
  box.hidden = false
  mark.setAttribute('aria-describedby', 'tip')
  const at = mark.getBoundingClientRect(), size = box.getBoundingClientRect()
  box.style.left = `${Math.max(8, Math.min(document.documentElement.clientWidth - size.width - 8, at.left + at.width / 2 - size.width / 2))}px`
  box.style.top = `${at.top - size.height - 8 > 8 ? at.top - size.height - 8 : at.bottom + 8}px`
}

document.addEventListener('click', event => {
  const target = event.target.closest('button, mark')
  tip(target?.matches('mark') ? target : null)
  if (!target) return
  if (target.dataset.lang) { keep('lang', target.dataset.lang); setLanguage(target.dataset.lang) }
  if (target.dataset.model) { view = target.dataset.model; render() }
  if (target.dataset.text) {
    setText(target.dataset.text)
    if (target.matches('.phrase')) setTab('review', { focus: true, top: true })
    else if (innerWidth < 1024) document.querySelector('.answer').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' })
  }
  if (target.role === 'tab') setTab(target.id.slice(4))
  if (target.id === 'clear') { setText(''); $('text').focus() }
  if (target.id === 'get') loadBert()
  if (target.id === 'reload') location.reload()
})
document.querySelector('.tabs').addEventListener('keydown', event => {
  if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) { event.preventDefault(); setTab($('review').hidden ? 'review' : 'compare', { focus: true }) }
})
$('lines').addEventListener('pointerover', event => { if (event.pointerType === 'mouse') tip(event.target.closest('mark')) })
$('lines').addEventListener('pointerleave', () => tip())
// For the keyboard all words are one stop of Tab, and the arrows go from word to word.
$('lines').addEventListener('focusin', event => {
  $('lines').querySelector('[tabindex="0"]').tabIndex = -1
  event.target.tabIndex = 0
  word = +event.target.dataset.i
  tip(event.target)
})
$('lines').addEventListener('focusout', () => tip())
$('lines').addEventListener('keydown', event => {
  const step = { ArrowLeft: -1, ArrowRight: 1, Home: -Infinity, End: Infinity }[event.key]
  if (!step) return
  event.preventDefault()
  $('lines').querySelector(`[data-i="${Math.max(0, Math.min(plan.words.length - 1, word + step))}"]`).focus()
})
addEventListener('scroll', () => tip(document.querySelector('#lines mark:focus-visible')), { passive: true })
addEventListener('keydown', event => { if (event.key === 'Escape') tip() })
const tabHere = () => location.hash === '#compare' ? 'compare' : 'review'
history.scrollRestoration = 'manual'               // setTab() knows the place in each tab
addEventListener('popstate', () => setTab(tabHere(), { back: true }))
$('text').addEventListener('beforeinput', event => {
  const { value, selectionStart, selectionEnd, maxLength } = event.target
  full = value.length - (selectionEnd - selectionStart) + (event.data?.length ?? 0) > maxLength      // the browser cuts the rest without a word
  render()
})
$('text').addEventListener('input', () => { text = $('text').value; read(true) })

setLanguage(lang)
try {
  const [weights, texts, scores] = await Promise.all(['linear.json', 'examples.json', 'compare.json'].map(json))
  linear = new LinearModel(weights); examples = texts; compare = scores
  document.querySelector('.examples').open = innerWidth >= 1024      // on a phone the answer comes first
  drawData()
  setText(saved('text', 'sessionStorage') ?? examples[0].text)
  setTab(tabHere(), { back: true })
  // The large model comes by itself on a computer. On a phone or with data saving on, it waits for the button.
  const careful = navigator.connection?.saveData || navigator.connection?.type === 'cellular' || innerWidth < 768
  if (!careful) (window.requestIdleCallback ?? setTimeout)(loadBert)
} catch (error) {
  console.error(error)
  broken = true
  document.body.classList.add('broken')
  draw()
}
document.querySelector('main').classList.remove('starting')
