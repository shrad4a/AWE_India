// Colours follow the approved mock-up.
export const INK = '#14211F'
export const MUTED = '#5A645F'
export const CF_COLORS = ['#1F4E5F', '#2A6F7A', '#3A8F86', '#67AE7A', '#A2C85F', '#E1D850', '#FBF08A']
export const ALT_COLORS = ['#2B3A67', '#4B6C93', '#6FA0B4', '#A9C8A4', '#E3C66B', '#E58F4A', '#C9482B']
export const PROT = '#858C88'
export const NOEVAL = '#18262A'
export const MODEL_COLORS = {
  'ERA5 direct': '#14211F',
  'Power law 1/7': '#B5651D',
  '1/7 power law': '#B5651D',
  'Stability power law': '#3A62A8',
  'NN (no physics)': '#2F8F86',
  'ERA5 PINN': '#6B4FA3',
}
export const SHORT = {
  'ERA5 direct': 'ERA5 direct',
  'Power law 1/7': 'Power law',
  '1/7 power law': 'Power law',
  'Stability power law': 'Stability PL',
  'NN (no physics)': 'NN',
  'ERA5 PINN': 'PINN',
}
export const PLAIN = {
  'NN (no physics)': 'Plain neural network',
  'ERA5 PINN': 'Physics-informed network (PINN)',
  'Power law 1/7': '1/7 power law',
  '1/7 power law': '1/7 power law',
}

export const VERDICT_STYLE = {
  'Very good': { bg: '#E6F2E9', bd: '#BFDCC7', tx: '#17513A', bar: '#1F7A5A', track: '#CFE3D5' },
  Good: { bg: '#EAF3EC', bd: '#C9DFCF', tx: '#17513A', bar: '#1F7A5A', track: '#D3E5D8' },
  Moderate: { bg: '#F8F1DE', bd: '#E6D6A6', tx: '#6B5314', bar: '#B58B1E', track: '#EBDDB2' },
  Weak: { bg: '#F6EAE5', bd: '#E5C8BC', tx: '#7A3220', bar: '#BF3B1D', track: '#EBCFC5' },
  Excluded: { bg: '#ECEBE6', bd: '#D3D0C4', tx: '#3F4743', bar: '#858C88', track: '#D8D6CD' },
  'No verdict': { bg: '#ECEBE6', bd: '#D3D0C4', tx: '#3F4743', bar: '#858C88', track: '#D8D6CD' },
}

export function percentile(sorted, p) {
  if (!sorted.length) return NaN
  const i = (sorted.length - 1) * p
  const lo = Math.floor(i)
  const hi = Math.ceil(i)
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo)
}

// Six round boundaries that spread seven colour bins over the 3rd to 97th percentile of the values.
export function edgesFor(values, n = 7, minStep = 0.5) {
  const v = values.filter(Number.isFinite).sort((a, b) => a - b)
  if (!v.length) return Array.from({ length: n - 1 }, (_, k) => k + 1)
  const lo = percentile(v, 0.03)
  const hi = percentile(v, 0.97)
  const step = Math.max(minStep, Math.round((hi - lo) / (n - 1) / minStep) * minStep)
  const first = Math.floor(lo / step) * step + step
  return Array.from({ length: n - 1 }, (_, k) => +(first + step * k).toFixed(6))
}

export function binIndex(v, edges) {
  let i = 0
  while (i < edges.length && v >= edges[i]) i++
  return i
}

export function binLabels(edges) {
  const f = (x) => `${+x.toFixed(2)}`
  return [`<${f(edges[0])}`, ...edges.slice(0, -1).map((a, i) => `${f(a)}–${f(edges[i + 1])}`), `${f(edges[edges.length - 1])}+`]
}

export const fmt = (x, d = 1) => (x == null || !Number.isFinite(x) ? '—' : x.toFixed(d))
export const sgn = (x, d = 1) => (x == null || !Number.isFinite(x) ? '—' : `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(d)}`)
export const lat2s = (v) => `${Math.abs(v).toFixed(2)}°${v >= 0 ? 'N' : 'S'}`
export const lon2s = (v) => `${Math.abs(v).toFixed(2)}°${v >= 0 ? 'E' : 'W'}`
