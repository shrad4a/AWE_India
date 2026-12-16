import React from 'react'
import { CellProfile, ForecastChart } from './charts.jsx'
import { VERDICT_STYLE, fmt, lat2s, lon2s } from './lib.js'

const SEASON_NAME = { 1: 'Dec–Feb', 4: 'Mar–May', 8: 'Jun–Sep (monsoon)', 11: 'Oct–Nov' }

function Tile({ k, v, u }) {
  return (
    <div className="tile">
      <div className="k">{k}</div>
      <div className="v">{v}{u && <span className="u"> {u}</span>}</div>
    </div>
  )
}

function Verdict({ r }) {
  const st = VERDICT_STYLE[r.verdict] || VERDICT_STYLE['No verdict']
  const p = r.percentile
  let sub = r.why ? r.why[0].toUpperCase() + r.why.slice(1) : ''
  if (p != null) {
    const top = 100 - p
    sub = p >= 50 ? `Top ${Math.max(1, Math.round(top))}% of the ${r.n_usable.toLocaleString()} usable cells for this kite`
                  : `Bottom ${Math.max(1, Math.round(p))}% of the ${r.n_usable.toLocaleString()} usable cells for this kite`
  }
  return (
    <div className="verdict" style={{ background: st.bg, borderColor: st.bd, color: st.tx }}>
      <div className="verdict-row">
        <span className="verdict-word">{r.verdict}</span>
        <span className="verdict-sub">{sub}</span>
      </div>
      {p != null && (
        <>
          <div className="pbar" style={{ background: st.track }}>
            <div style={{ width: `${p}%`, background: st.bar }} />
            <i style={{ left: `${p}%` }} />
          </div>
          <div className="pbar-lab"><span>Lowest in India</span><span>Highest</span></div>
        </>
      )}
    </div>
  )
}

function Live({ live }) {
  if (live.loading) return <p className="muted">Fetching the forecast…</p>
  if (live.outside) return <p className="muted">Not available outside the atlas.</p>
  if (live.notEvaluated) return <p className="muted">Not available here: {live.notEvaluated}.</p>
  if (live.error) return <p className="warn">Live forecast unavailable ({live.error}). The atlas values above still apply.</p>
  const d = live.data
  if (!d) return null
  const now = { w: d.wind100[0], p: d.power[0], a: d.alt[0] }
  return (
    <>
      <div className="tiles two">
        <Tile k="Wind at 100 m now" v={fmt(now.w, 1)} u="m/s" />
        <Tile k="Kite power now" v={fmt(now.p, 1)} u={now.p > 0 ? `kW · best ${fmt(now.a, 0)} m` : 'kW · below cut-in'} />
      </div>
      <div className="legend-line">
        <span><i style={{ background: '#6B4FA3' }} />profile model</span>
        <span><i className="dash" />1/7 power law</span>
        <span><i style={{ background: '#9A9A9A' }} />wind at 100 m (right axis)</span>
      </div>
      <ForecastChart live={d} />
      <table className="t small">
        <thead><tr><th>Day</th><th>Wind, m/s</th><th>Mean kW</th><th>kWh</th><th>Hours on</th><th>Best alt, m</th></tr></thead>
        <tbody>
          {d.daily.map((r) => (
            <tr key={r.date}>
              <td>{new Date(`${r.date}T00:00`).toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' })}</td>
              <td>{fmt(r.wind, 1)}</td><td>{fmt(r.kw, 1)}</td><td>{fmt(r.kwh, 0)}</td><td>{fmt(r.prod, 0)}%</td><td>{fmt(r.alt, 0)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        Expected energy over the 7 days: {Math.round(d.total_kwh).toLocaleString()} kWh for one kite. Forecast: {d.model}, fetched {d.fetched_utc} UTC.
        Boundary-layer height: {d.blh_from_model ? 'from the 9 km model' : 'atlas climatology'}. The profile network was used in {Math.round(d.network_used_pct)}% of hours
        (the 1/7 power law below 3 m/s at 100 m). A screening estimate, not a measured yield.
      </p>
    </>
  )
}

export default function Checker({ inputs, setInputs, onCheck, busy, report, live, error }) {
  const submit = (e) => { e.preventDefault(); onCheck(parseFloat(inputs.lat), parseFloat(inputs.lon)) }
  const place = report?.place || {}
  const where = [place.place, place.district, place.state].filter(Boolean).join(', ')
  const a = report?.atlas
  return (
    <section className="checker">
      <h2>Check a location</h2>
      <p className="lede">Type a point or click the map. Get a verdict, the place, and the energy a kite would make there.</p>
      <form className="inputs" onSubmit={submit}>
        <label>Latitude<input inputMode="decimal" value={inputs.lat} onChange={(e) => setInputs({ ...inputs, lat: e.target.value })} /></label>
        <label>Longitude<input inputMode="decimal" value={inputs.lon} onChange={(e) => setInputs({ ...inputs, lon: e.target.value })} /></label>
        <button type="submit" className="go" disabled={busy}>{busy ? '…' : 'Check'}</button>
      </form>
      {error && <p className="warn">{error}</p>}
      {report && (
        <>
          <Verdict r={report} />
          <div className="place">
            <svg width="16" height="18" viewBox="0 0 16 18" aria-hidden="true"><path d="M8 1C4.7 1 2.5 3.4 2.5 6.4 2.5 10.5 8 17 8 17s5.5-6.500 5.500-10.600C13.500 3.400 11.300 1 8 1Z" fill="none" stroke="#14211F" strokeWidth="1.4" /><circle cx="8" cy="6.500" r="2" fill="#14211F" /></svg>
            <div>
              <div className="place-name">{where || (place.country ? place.country : 'Place name not available (offline)')}</div>
              <div className="muted small">
                {report.outside_atlas
                  ? `${lat2s(report.lat)} ${lon2s(report.lon)} · outside the atlas${place.country && place.country_code !== 'IN' ? ` (${place.country})` : ''}`
                  : `nearest atlas cell ${lat2s(report.cell.lat)} ${lon2s(report.cell.lon)}, ${Math.round(report.cell_km)} km away`}
              </div>
            </div>
          </div>
          {report.outside_atlas ? null : report.inside.length > 0 ? (
            <div className="chip grey">Inside a protected area: {report.inside.slice(0, 3).map((x) => `${x.name} (${x.desig})`).join('; ')}</div>
          ) : report.nearest_pa ? (
            <div className="chip green">Outside mapped protected areas · nearest {report.nearest_pa.name}, {Math.round(report.nearest_pa.km)} km</div>
          ) : !report.protected_loaded ? (
            <p className="warn">Protected-area data is not loaded, so this check could not be made.</p>
          ) : null}
          {report.not_evaluated && !report.outside_atlas && <p className="muted">This cell is not evaluated: {report.not_evaluated_why}.</p>}
          {a && (
            <>
              <div className="tiles">
                <Tile k="Capacity factor" v={fmt(a.cf_pct, 1)} u="%" />
                <Tile k="Energy per kite" v={fmt(a.mwh, 1)} u="MWh/yr" />
                <Tile k="Best altitude" v={a.alt_lo === a.alt_hi ? fmt(a.alt, 0) : `${fmt(a.alt_lo, 0)}–${fmt(a.alt_hi, 0)}`} u="m" />
              </div>
              <p className="note">
                Energy is an indicative annual figure: the four sampled months weighted up to a full year. The altitude band is where output stays within 2% of its peak
                (best single altitude {fmt(a.alt, 0)} m).
              </p>
            </>
          )}
          {report.profile && a && (
            <>
              <h3 className="sec">Output by altitude here</h3>
              <div className="legend-line">
                <span><i style={{ background: '#14211F' }} />physics-informed network</span>
                <span><i className="dash gray" />ERA5 direct</span>
              </div>
              <CellProfile pr={report.profile} lo={a.alt_lo} hi={a.alt_hi} />
              <h3 className="sec plain">Capacity factor by season</h3>
              <div className="season">
                {report.profile.months.map((mo, i) => {
                  const v = report.profile.pinn_season[i]
                  const mx = Math.max(...report.profile.pinn_season, 0.01)
                  return (
                    <div key={mo} className="srow">
                      <span>{SEASON_NAME[mo] || `Month ${mo}`}</span>
                      <div className="strack"><div style={{ width: `${(100 * v) / (mx * 1.12)}%` }} /></div>
                      <b>{fmt(v, 1)}</b>
                    </div>
                  )
                })}
              </div>
              <p className="note">At the best altitude, from the four sampled months; each stands for its season. Values are %.</p>
            </>
          )}
          <h3 className="sec">Live forecast, next 7 days</h3>
          <Live live={live} />
        </>
      )}
    </section>
  )
}
