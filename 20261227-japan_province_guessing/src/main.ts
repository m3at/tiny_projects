import {
  createElement,
  MapPin,
  Compass,
  Settings2,
  Globe,
  ChevronDown,
  Lightbulb,
  SkipForward,
  Plus,
  Minus,
  Scan,
  Map as MapIcon,
  Mountain,
  Flag,
  Building2,
  Shapes,
  Check,
  X,
  ArrowRight,
  RotateCcw,
  BookOpen,
  Mouse,
  type IconNode,
} from 'lucide'
import { prefectures as all, regions, type Place, type Prefecture } from './data'
import { createMap } from './map'
import './style.css'

const ui = document.querySelector<HTMLElement>('#interface')!
const dialog = document.querySelector('dialog')!
function loadSettings() {
  try {
    return JSON.parse(localStorage.getItem('shima') || '{}') ?? {}
  } catch {
    return {}
  }
}
const roundLengths = [5, 10, 20, all.length]
const prefs = loadSettings()
let ja = !!prefs.ja,
  ruby = prefs.ruby !== false,
  total: number = roundLengths.includes(prefs.total) ? prefs.total : 10,
  region: number = Number.isInteger(prefs.region) && regions[prefs.region] ? prefs.region : -1
const t = (en: string, jp: string) => (ja ? jp : en)
function name(place: Place) {
  return ja && ruby
    ? '<ruby>' + place.ja + '<rt>' + place.reading + '</rt></ruby>'
    : t(place.en, place.ja)
}
function save() {
  try {
    localStorage.setItem('shima', JSON.stringify({ ja, ruby, region, total }))
  } catch {
    /* Settings stay in memory if the browser blocks site storage. */
  }
}
const icon = (i: IconNode) => createElement(i, { width: 18, height: 18, 'stroke-width': 1.85 }).outerHTML
const modes = () =>
  [
    [MapPin, t('Prefectures', '都道府県'), t('Find the prefecture', '都道府県を探そう')],
    [Building2, t('Capitals', '県庁所在地'), t('Find the prefecture for', 'この都市があるのは？')],
    [Flag, t('Flags', '都道府県旗'), t('Whose flag is this?', 'どこの旗？')],
    [Shapes, t('Shapes', '形'), t('Match the shape', 'この形はどこ？')],
    [
      Mountain,
      t('Peaks', '最高地点'),
      t('Which prefecture has this high point?', 'この最高地点はどこ？'),
    ],
  ] as const
let mode = 0,
  atlas = false,
  selected = 0,
  loaded = false,
  error = false
let deck: Prefecture[] = [],
  index = 0,
  wrong = 0,
  hint = false,
  reveal = 0,
  correct = false
const missed = new Set<number>()
let timer = 0
function failure() {
  error = true
  render()
}
function init() {
  try {
    return createMap(
      guess,
      () => {
        loaded = true
        render()
      },
      failure,
    )
  } catch {
    error = true
    return {
      update() {},
      scale(_f: number) {},
      reset() {},
      shape(_id: number) {
        return ''
      },
    }
  }
}
const map = init()
function poolFor(regionIndex: number) {
  return all.filter((p) => regionIndex < 0 || p.region === regions[regionIndex])
}
function start(pool = poolFor(region)) {
  map.reset()
  deck = pool
  for (let i = deck.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[deck[i], deck[j]] = [deck[j], deck[i]]
  }
  deck = deck.slice(0, total)
  missed.clear()
  index = 0
  atlas = false
  selected = 0
  next()
}
function next() {
  clearTimeout(timer)
  wrong = reveal = 0
  hint = false
  correct = false
  render()
}
function advance() {
  index++
  next()
}
function guess(id: number) {
  if (atlas) {
    selected = id
    render()
    return
  }
  const p = deck[index]
  if (!p || reveal || correct) return
  clearTimeout(timer)
  if (id === p.id) {
    correct = true
    wrong = 0
    timer = window.setTimeout(advance, 1150)
  } else {
    wrong = id
    missed.add(p.id)
    timer = window.setTimeout(() => {
      wrong = 0
      render()
    }, 1750)
  }
  render()
}
function btn(action: string, label: string, i?: IconNode, extra = '', cls = '') {
  return `<button type="button" data-action="${action}" class="${cls}">${i ? icon(i) : ''}${label}${extra}</button>`
}
function square(action: string, label: string, i: IconNode) {
  return `<button data-action="${action}" title="${label}" aria-label="${label}">${icon(i)}</button>`
}
function question(p: Prefecture) {
  if (mode === 2) return `<img class="flag" src="${p.flag}" alt="">`
  if (mode === 3) return map.shape(p.id)
  const place = mode === 1 ? p.capital : mode === 4 ? p.peak : p.name
  const shared = mode === 4 && all.filter((a) => a.peak.ja === p.peak.ja).length > 1
  return (
    `<h1 class="${t(place.en, place.ja).length > 9 ? 'long' : ''}">${name(place)}</h1>` +
    (mode === 4
      ? `<p>${p.elevation.toLocaleString()} m${shared ? ' · ' + name(p.capital) : ''}</p>`
      : '')
  )
}
function feedback(p: Prefecture) {
  if (correct || reveal) {
    const message = correct ? t('Correct!', '正解！') : t('Shown in orange', 'オレンジ色の場所です')
    return `<p class="success">${icon(correct ? Check : MapPin)} ${mode === 0 ? message : name(p.name)}</p>`
  }
  if (wrong) {
    const guess = name(all[wrong - 1].name)
    return `<p>${t('That’s ', 'そこは')}${guess}${t('. Try again!', '。もう一度！')}</p>`
  }
  return hint ? `<p>${name(p.region)} · ${name(mode === 1 ? p.name : p.capital)}</p>` : ''
}
function quiz() {
  const p = deck[index],
    [symbol, title, prompt] = modes()[mode]
  const head = btn('modes', title, symbol, icon(ChevronDown), 'picker')
  if (!p)
    return (
      head +
      `<h1 class="long">${t('Round complete', 'クリア！')}</h1>
    <p>${deck.length - missed.size} / ${deck.length} ${t('without hints or mistakes', '問をヒントなしで一発正解')}</p>
    <div class="actions">${missed.size ? btn('review', t('Review', '復習'), BookOpen) : ''}${btn('new', t('Play again', 'もう一度'), RotateCcw, '', 'primary')}</div>`
    )
  return `<div class="between">${head}<span class="counter">${index + 1} <span>/ ${deck.length}</span></span></div>
    <div class="track"><div style="width:${((index + Number(correct)) / deck.length) * 100}%"></div></div>
    <div class="clue">
    <div class="prompt">${prompt}</div>
    ${question(p)}
    ${feedback(p)}
    </div>
    <div class="actions">${reveal || correct ? btn('next', t('Next', '次へ'), ArrowRight, '', 'primary') : btn('hint', hint ? t('Reveal', '答え') : t('Hint', 'ヒント'), Lightbulb) + btn('skip', t('Skip', 'スキップ'), SkipForward)}</div>`
}
function explore() {
  const p = all[selected - 1]
  if (!p)
    return `<div class="picker">${icon(Compass)}${t('Explore', '探索')}</div><h1>${t('Japan', '日本')}</h1><p>${t('Select any prefecture on the map to learn about it.', '地図で都道府県を選んでみよう。')}</p>`
  return `<div class="between"><span class="picker">${name(p.region)}</span>${square('clear', t('Close', '閉じる'), X)}</div>
    <div class="between"><h1 class="long">${name(p.name)}</h1><img width="52" src="${p.flag}" alt=""></div>
    <p>${t(p.fact.en, ruby ? p.fact.ruby : p.fact.ja)}</p>
    <div class="detail">${icon(Building2)} ${name(p.capital)}</div>
    <div class="detail">${icon(Mountain)} ${name(p.peak)} · ${p.elevation.toLocaleString()} m</div>`
}
function drawControls() {
  document.documentElement.lang = ja ? 'ja' : 'en'
  ui.innerHTML = `<header><div class="brand"><img src="./sun.svg" alt="">Shima</div>
    <nav>${btn('quiz', t('Quiz', 'クイズ'), MapIcon)}${btn('explore', t('Explore', '探索'), Compass)}</nav>
    <aside>${btn('language', t('EN', '日本語'), Globe, icon(ChevronDown))}${square('settings', t('Settings', '設定'), Settings2)}</aside></header>
    <section class="card" aria-live="polite"></section>
    <div class="controls">${square('in', t('Zoom in', '拡大'), Plus)}${square('out', t('Zoom out', '縮小'), Minus)}${square('reset', t('Fit map', '全体表示'), Scan)}</div>
    <div class="how">${icon(Mouse)} ${t('Drag to pan', 'ドラッグで移動')} <b>·</b> ${t('Scroll to zoom', 'スクロールで拡大')}</div>
    <div class="north"><strong>N</strong><svg viewBox="0 0 40 50"><path fill="currentColor" d="M20 1L9 32l11-7 11 7Z"/><path fill="#fffdf2" d="M20 49L9 32l11-7 11 7Z"/></svg></div>`
  const canvas = document.querySelector('#world canvas[tabindex]')
  canvas?.setAttribute(
    'aria-label',
    t(
      'Japan. Arrow keys cycle through prefectures. Enter to choose.',
      '日本地図。矢印キーで都道府県を選び、Enterで決定。',
    ),
  )
}
let lastClue = ''
function render() {
  const action = (document.activeElement as HTMLElement)?.dataset.action
  const lang = t('en', 'ja')
  if (!ui.childElementCount || document.documentElement.lang !== lang) drawControls()
  for (const button of ui.querySelectorAll('nav button')) {
    const active = button.getAttribute('data-action') === (atlas ? 'explore' : 'quiz')
    button.classList.toggle('active', active)
    button.setAttribute('aria-pressed', String(active))
  }
  const card = ui.querySelector<HTMLElement>('.card')!
  const previous = card.querySelector<HTMLElement>('.track div')?.style.width
  if (error)
    card.innerHTML =
      t(
        'Could not load the 3D map. Check WebGL and your connection.',
        '地図を読み込めません。WebGLとネット接続をご確認ください。',
      ) + btn('retry', t('Retry', '再試行'), RotateCcw)
  else if (!loaded) card.textContent = t('Raising mountains…', '地図を準備中…')
  else card.innerHTML = atlas ? explore() : quiz()
  const current = atlas ? 'atlas' + selected : 'quiz' + index + '-' + mode + '-' + deck[index]?.id
  if (lastClue !== current) {
    ui.querySelector('.clue, .card h1')?.classList.add('enter')
    lastClue = current
  }
  if (previous && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const bar = ui.querySelector<HTMLElement>('.track div')
    if (bar && parseFloat(bar.style.width) > parseFloat(previous))
      bar.animate([{ width: previous }, { width: bar.style.width }], {
        duration: 350,
        easing: 'ease-out',
      })
  }
  if (action)
    ui.querySelector<HTMLElement>('[data-action="' + action + '"]')?.focus({ preventScroll: true })
  map.update({
    success: correct && !atlas ? deck[index].id : 0,
    wrong: atlas ? 0 : wrong,
    done: new Set(atlas ? [] : deck.slice(0, index).map((p) => p.id)),
    focus: atlas ? selected : 0,
    reveal: atlas ? 0 : reveal,
    hints:
      !atlas && hint && !correct && !reveal
        ? all.filter((a) => a.region === deck[index]?.region).map((a) => a.id)
        : [],
  })
}
function settings() {
  return `<label>${t('Region', '地方')}<select id="region">
    ${[t('All Japan', '全国'), ...regions.map((r) => t(r.en, r.ja))]
      .map((label, i) => `<option value="${i}" ${region + 1 === i ? 'selected' : ''}>${label}</option>`)
      .join('')}
    </select></label>
    <label>${t('Questions', '問題数')}<select id="length"></select></label>
    ${btn('apply', t('Start new round', '新しく始める'), RotateCcw, '', 'primary')}
    <small>${t('Relief is exaggerated. Okinawa is shown in an inset.', '標高を強調し、沖縄は別枠で表示しています。')}<br><a href="./geo.txt" target="_blank">${t('Map credits', '地図の出典')}</a> · <a href="./data.txt" target="_blank">${t('Atlas credits', '図鑑の出典')}</a></small>`
}
function setupLengths() {
  const area = dialog.querySelector<HTMLSelectElement>('#region')!
  const length = dialog.querySelector<HTMLSelectElement>('#length')!
  // Retain the preferred length when temporarily switching to a smaller region.
  length.dataset.preferred = String(total)
  length.onchange = () => {
    length.dataset.preferred = length.value
  }
  function refresh() {
    const preferred = Number(length.dataset.preferred)
    const count = poolFor(Number(area.value) - 1).length
    const choices = roundLengths.filter((n) => n < count).map((n) => new Option(String(n), String(n)))
    choices.push(new Option(t(`All (${count})`, `全${count}問`), String(all.length)))
    length.replaceChildren(...choices)
    length.value = String(preferred < count ? preferred : all.length)
    length.disabled = choices.length === 1
  }
  area.onchange = refresh
  refresh()
}
function panel(kind: string) {
  let title, content
  if (kind === 'language') {
    title = t('Language', '言語')
    content =
      btn('en', 'English', ja ? undefined : Check) +
      btn('ja', '日本語', ja ? Check : undefined) +
      `<label>ふりがな<input type="checkbox" id="ruby" ${ruby ? 'checked' : ''}></label>`
  } else if (kind === 'modes') {
    title = t('Quiz mode', '出題形式')
    content = modes()
      .map(([i, label], j) => btn('mode' + j, label, i, j === mode ? icon(Check) : ''))
      .join('')
  } else {
    title = t('Settings', '設定')
    content = settings()
  }
  dialog.innerHTML =
    `<div class="between"><h2 id="panel-title">${title}</h2>${square('close', t('Close', '閉じる'), X)}</div>` +
    content
  if (kind === 'settings') setupLengths()
  dialog.showModal()
}
dialog.onclick = (e) => {
  if (e.target !== dialog) return
  const { left, right, top, bottom } = dialog.getBoundingClientRect()
  if (e.clientX < left || e.clientX > right || e.clientY < top || e.clientY > bottom) dialog.close()
}
dialog.onchange = () => {
  const box = dialog.querySelector<HTMLInputElement>('#ruby')
  if (box) {
    ruby = box.checked
    save()
    render()
  }
}
document.addEventListener('click', (e) => {
  const a = (e.target as Element).closest('button')?.dataset.action
  if (!a) return
  if (a === 'retry') return location.reload()
  dialog.close()
  if (a === 'close') return
  if (['settings', 'modes', 'language'].includes(a)) return panel(a)
  if (a === 'in' || a === 'out') return map.scale(a === 'in' ? 1.5 : 1 / 1.5)
  if (a === 'reset') return map.reset()
  if (a === 'apply') {
    region = +dialog.querySelector<HTMLSelectElement>('#region')!.value - 1
    const length = dialog.querySelector<HTMLSelectElement>('#length')!
    total = Number(length.dataset.preferred)
    save()
    return start()
  }
  if (a.startsWith('mode')) {
    const choice = Number(a.slice(4))
    if (mode === choice) return
    mode = choice
    return start()
  }
  if (a === 'new') return start()
  if (a === 'review') return start(all.filter((p) => missed.has(p.id)))
  if (a === 'ja' || a === 'en') {
    ja = a === 'ja'
    save()
  }
  if (a === 'explore' || a === 'quiz') {
    atlas = a === 'explore'
    if (!atlas && reveal) map.reset()
  }
  if (a === 'clear') selected = 0
  if (a === 'next' && (reveal || correct)) return advance()
  if ((a === 'hint' || a === 'skip') && !correct) {
    clearTimeout(timer)
    wrong = 0
    missed.add(deck[index].id)
    map.reset()
    if (hint || a === 'skip') reveal = deck[index].id
    else hint = true
  }
  render()
})
start()
