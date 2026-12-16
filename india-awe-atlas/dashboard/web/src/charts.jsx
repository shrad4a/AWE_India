import React from 'react'
import { INK, MODEL_COLORS, MUTED, SHORT, fmt } from './lib.js'

const FONT = '"Times New Roman", Times, serif'
const GRID = '#E4DFD2'

export function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1
  const raw = span / n
  const mag = Math.pow(10, Math.floor(Math.log10(raw)))
  const f = raw / mag
  const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag
  const t0 = Math.ceil(lo / step - 1e-9) * step
  const out = []
  for (let v = t0; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10))
  return out
}

const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0)

// ------------------------------------------------------------------------------------------------ bars with 95% ranges
export function RmseBars({ rows }) {
  const max = Math.max(...rows.map((r) => r.rmse_hi ?? r.rmse_ms)) * 1.06
  return (
    <div className="bars">
      {rows.map((r) => {
        const net = r.model.includes('NN') || r.model.includes('PINN')
        const label = r.model === 'NN (no physics)' ? 'Plain neural network' : r.model === 'ERA5 PINN' ? 'Physics-informed network' : r.model
        return (
          <div className="bar-row" key={r.model}>
            <div className="bar-label"><span>{label}</span><b>{fmt(r.rmse_ms, 2)}</b></div>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: `${(100 * r.rmse_ms) / max}%`, background: net ? '#1F8A7D' : '#A38F6B' }} />
              {r.rmse_lo != null && (
                <div className="bar-ci" style={{ left: `${(100 * r.rmse_lo) / max}%`, width: `${(100 * (r.rmse_hi - r.rmse_lo)) / max}%` }} />
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}

// ------------------------------------------------------------------------------------------------ capacity factor against altitude
export function AltCurves({ curves }) {
  const W = 560
  const H = 330
  const m = { l: 46, r: 92, t: 14, b: 46 }
  const by = {}
  curves.forEach((r) => { (by[r.input] ||= []).push(r) })
  const names = Object.keys(by)
  const xs = curves.map((r) => r.altitude_m)
  const x0 = Math.min(...xs)
  const x1 = Math.max(...xs)
  const all = curves.flatMap((r) => [r.CF_pct, r.CF_lo, r.CF_hi]).filter(Number.isFinite)
  const yt = niceTicks(Math.min(...all) - 0.1, Math.max(...all) + 0.1, 5)
  const y0 = Math.min(yt[0], Math.min(...all))
  const y1 = Math.max(yt[yt.length - 1], Math.max(...all))
  const X = lin(x0, x1, m.l, W - m.r)
  const Y = lin(y0, y1, H - m.b, m.t)
  const path = (rows, key = 'CF_pct') => rows.map((r, i) => `${i ? 'L' : 'M'}${X(r.altitude_m).toFixed(1)},${Y(r[key]).toFixed(1)}`).join('')
  // end labels, nudged apart
  const ends = names.map((n) => ({ n, y: Y(by[n][by[n].length - 1].CF_pct) })).sort((a, b) => a.y - b.y)
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="Capacity factor against kite altitude for five wind inputs">
      {yt.map((t) => (
        <g key={t}>
          <line x1={m.l} x2={W - m.r} y1={Y(t)} y2={Y(t)} stroke={GRID} />
          <text x={m.l - 8} y={Y(t) + 4} textAnchor="end" fontSize="13" fill={MUTED} fontFamily={FONT}>{t}</text>
        </g>
      ))}
      {niceTicks(x0, x1, 4).map((t) => (
        <text key={t} x={X(t)} y={H - m.b + 18} textAnchor="middle" fontSize="13" fill={MUTED} fontFamily={FONT}>{t}</text>
      ))}
      <line x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} stroke={INK} />
      <line x1={m.l} x2={m.l} y1={m.t} y2={H - m.b} stroke={INK} />
      <text x={(m.l + W - m.r) / 2} y={H - 8} textAnchor="middle" fontSize="14" fill={INK} fontFamily={FONT}>Kite altitude, m</text>
      <text transform={`translate(13 ${(m.t + H - m.b) / 2}) rotate(-90)`} textAnchor="middle" fontSize="14" fill={INK} fontFamily={FONT}>Capacity factor, %</text>
      {by['ERA5 direct'] && by['ERA5 direct'][0].CF_lo != null && (
        <path
          d={`${by['ERA5 direct'].map((r, i) => `${i ? 'L' : 'M'}${X(r.altitude_m)},${Y(r.CF_hi)}`).join('')}${[...by['ERA5 direct']].reverse().map((r) => `L${X(r.altitude_m)},${Y(r.CF_lo)}`).join('')}Z`}
          fill={INK} opacity="0.08" />
      )}
      {names.map((n) => (
        <path key={n} d={path(by[n])} fill="none" stroke={MODEL_COLORS[n] || '#777'} strokeWidth={n === 'ERA5 direct' ? 3 : 2}
          strokeDasharray={n === 'ERA5 PINN' ? '5 4' : undefined} strokeLinejoin="round" />
      ))}
      {ends.map((e) => (
        <text key={e.n} x={W - m.r + 8} y={e.y + 4} fontSize="14" fontWeight="600" fill={MODEL_COLORS[e.n] || '#777'} fontFamily={FONT}>{SHORT[e.n] || e.n}</text>
      ))}
    </svg>
  )
}

// ------------------------------------------------------------------------------------------------ ERA5 against NIWE
export function Scatter({ niwe, era5 }) {
  const W = 420
  const H = 330
  const m = { l: 48, r: 12, t: 12, b: 46 }
  const hi = Math.ceil(Math.max(...niwe, ...era5))
  const X = lin(0, hi, m.l, W - m.r)
  const Y = lin(0, hi, H - m.b, m.t)
  const t = niceTicks(0, hi, 5)
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="ERA5 wind speed against NIWE wind speed at 150 m">
      {t.map((v) => (
        <g key={v}>
          <line x1={m.l} x2={W - m.r} y1={Y(v)} y2={Y(v)} stroke={GRID} />
          <text x={m.l - 8} y={Y(v) + 4} textAnchor="end" fontSize="13" fill={MUTED} fontFamily={FONT}>{v}</text>
          <text x={X(v)} y={H - m.b + 18} textAnchor="middle" fontSize="13" fill={MUTED} fontFamily={FONT}>{v}</text>
        </g>
      ))}
      <line x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} stroke={INK} />
      <line x1={m.l} x2={m.l} y1={m.t} y2={H - m.b} stroke={INK} />
      {niwe.map((v, i) => <circle key={i} cx={X(v)} cy={Y(era5[i])} r="2.1" fill="#6B4FA3" opacity="0.32" />)}
      <line x1={X(0)} y1={Y(0)} x2={X(hi)} y2={Y(hi)} stroke={INK} strokeDasharray="4 4" />
      <text x={X(hi) - 4} y={Y(hi) + 14} textAnchor="end" fontSize="12" fill={INK} fontFamily={FONT}>1 : 1</text>
      <text x={(m.l + W - m.r) / 2} y={H - 8} textAnchor="middle" fontSize="14" fill={INK} fontFamily={FONT}>NIWE mean wind at 150 m, m/s</text>
      <text transform={`translate(13 ${(m.t + H - m.b) / 2}) rotate(-90)`} textAnchor="middle" fontSize="14" fill={INK} fontFamily={FONT}>ERA5 mean wind at 150 m, m/s</text>
    </svg>
  )
}

// ------------------------------------------------------------------------------------------------ 7-day forecast
export function ForecastChart({ live }) {
  const W = 520
  const H = 250
  const m = { l: 44, r: 44, t: 24, b: 30 }
  const n = live.t.length
  const ts = live.t.map((s) => new Date(`${s}:00`).getTime())
  const t0 = ts[0]
  const t1 = ts[n - 1]
  const pmax = Math.max(1, ...live.power.filter(Number.isFinite), ...live.power_pl.filter(Number.isFinite))
  const wmax = Math.max(1, ...live.wind100.filter(Number.isFinite))
  const py = niceTicks(0, pmax * 1.05, 4)
  const P1 = py[py.length - 1]
  const wy = niceTicks(0, wmax * 1.05, 4)
  const W1 = wy[wy.length - 1]
  const X = lin(t0, t1, m.l, W - m.r)
  const YP = lin(0, P1, H - m.b, m.t)
  const YW = lin(0, W1, H - m.b, m.t)
  const line = (arr, Y) => arr.map((v, i) => (Number.isFinite(v) ? `${i && Number.isFinite(arr[i - 1]) ? 'L' : 'M'}${X(ts[i]).toFixed(1)},${Y(v).toFixed(1)}` : '')).join('')
  // day boundaries at local midnight (the times are already Indian Standard Time)
  const days = []
  for (let i = 0; i < n; i++) if (new Date(ts[i]).getHours() === 0) days.push(ts[i])
  const dn = (t) => new Date(t).toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric' })
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="Forecast kite power and 100 m wind for the next seven days">
      {py.map((v) => (
        <g key={v}>
          <line x1={m.l} x2={W - m.r} y1={YP(v)} y2={YP(v)} stroke={GRID} />
          <text x={m.l - 7} y={YP(v) + 4} textAnchor="end" fontSize="12" fill={MUTED} fontFamily={FONT}>{v}</text>
        </g>
      ))}
      {wy.map((v) => <text key={v} x={W - m.r + 7} y={YW(v) + 4} fontSize="12" fill="#8A8A8A" fontFamily={FONT}>{v}</text>)}
      {days.map((t) => (
        <g key={t}>
          <line x1={X(t)} x2={X(t)} y1={m.t} y2={H - m.b} stroke={GRID} strokeDasharray="2 3" />
          <text x={X(t) + 4} y={H - m.b + 16} fontSize="12" fill={MUTED} fontFamily={FONT}>{dn(t)}</text>
        </g>
      ))}
      <line x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} stroke={INK} />
      <path d={line(live.wind100, YW)} fill="none" stroke="#9A9A9A" strokeWidth="1.2" />
      <path d={line(live.power_pl, YP)} fill="none" stroke={MODEL_COLORS['Power law 1/7']} strokeWidth="1.4" strokeDasharray="3 3" />
      <path d={line(live.power, YP)} fill="none" stroke={MODEL_COLORS['ERA5 PINN']} strokeWidth="2" />
      <text x={m.l - 7} y={m.t - 10} textAnchor="end" fontSize="12" fill={INK} fontFamily={FONT}>kW</text>
      <text x={W - m.r + 7} y={m.t - 10} fontSize="12" fill="#8A8A8A" fontFamily={FONT}>m/s</text>
    </svg>
  )
}

// ------------------------------------------------------------------------------------------------ one cell: output by altitude
export function CellProfile({ pr, lo, hi }) {
  const W = 520
  const H = 216
  const m = { l: 40, r: 12, t: 24, b: 44 }
  const xs = pr.altitudes
  const x0 = Math.min(...xs)
  const x1 = Math.max(...xs)
  const all = [...pr.pinn, ...pr.era5].filter(Number.isFinite)
  const yt = niceTicks(0, Math.max(...all) * 1.1, 4)
  const y1 = Math.max(yt[yt.length - 1], Math.max(...all) * 1.04)
  const X = lin(x0, x1, m.l, W - m.r)
  const Y = lin(0, y1, H - m.b, m.t)
  const d = (a) => a.map((v, i) => `${i ? 'L' : 'M'}${X(xs[i]).toFixed(1)},${Y(v).toFixed(1)}`).join('')
  const bx0 = X(lo)
  const bx1 = Math.max(X(hi), bx0 + 3)
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label="Capacity factor at each altitude for this cell">
      {yt.map((t) => (
        <g key={t}>
          <line x1={m.l} x2={W - m.r} y1={Y(t)} y2={Y(t)} stroke={GRID} />
          <text x={m.l - 7} y={Y(t) + 4} textAnchor="end" fontSize="12" fill={MUTED} fontFamily={FONT}>{t}</text>
        </g>
      ))}
      <rect x={bx0 - 1} y={m.t} width={bx1 - bx0 + 2} height={H - m.b - m.t} fill="#2F8F86" opacity="0.18" />
      <text x={(bx0 + bx1) / 2} y={H - m.b - 8} textAnchor="middle" fontSize="12" fontWeight="600" fill="#17513A" fontFamily={FONT}>
        best band {lo === hi ? lo : `${lo}–${hi}`} m
      </text>
      {niceTicks(x0, x1, 4).map((t) => <text key={t} x={X(t)} y={H - m.b + 17} textAnchor="middle" fontSize="12" fill={MUTED} fontFamily={FONT}>{t}</text>)}
      <line x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} stroke={INK} />
      <path d={d(pr.era5)} fill="none" stroke="#8A8A8A" strokeWidth="1.6" strokeDasharray="4 3" />
      <path d={d(pr.pinn)} fill="none" stroke={INK} strokeWidth="2.4" strokeLinejoin="round" />
      <text x={W - m.r} y={H - 4} textAnchor="end" fontSize="12" fill={MUTED} fontFamily={FONT}>altitude, m</text>
      <text x={m.l - 7} y={m.t - 11} textAnchor="start" fontSize="12" fill={MUTED} fontFamily={FONT}>CF %</text>
    </svg>
  )
}
