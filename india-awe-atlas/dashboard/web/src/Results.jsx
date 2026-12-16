import React from 'react'
import { AltCurves, RmseBars, Scatter } from './charts.jsx'
import { fmt, sgn } from './lib.js'

const MONTH = { 1: 'Jan', 4: 'Apr', 8: 'Aug', 11: 'Nov' }
const INPUT_ORDER = ['ERA5 direct', 'Power law 1/7', 'Stability power law', 'NN (no physics)', 'ERA5 PINN']
const INPUT_NAME = { 'NN (no physics)': 'Plain neural network', 'ERA5 PINN': 'Physics-informed network' }
const name = (s) => INPUT_NAME[s] || s

function Card({ title, sub, children, wide }) {
  return (
    <section className={`card${wide ? ' wide' : ''}`}>
      <h3>{title}</h3>
      {sub && <p className="sub">{sub}</p>}
      {children}
    </section>
  )
}

function pairedNote(v) {
  const p = (v.paired || []).find((r) => r.comparison.includes('PINN') && r.comparison.includes('NN'))
  if (!p) return null
  const same = p.lo <= 0 && p.hi >= 0
  return same
    ? 'The physics-informed and the plain network are indistinguishable here: their paired difference includes zero.'
    : `Paired difference between the two networks: ${sgn(p.delta_rmse_ms, 3)} m/s [${sgn(p.lo, 3)}, ${sgn(p.hi, 3)}].`
}

function Validation({ v, test }) {
  if (!v) return <Card title="Wind-profile error"><p className="muted">Not generated yet. Run <code>python scripts/awe_cli.py validate</code>.</p></Card>
  const r17 = v.rows.find((r) => r.model.includes('1/7'))
  const rp = v.rows.find((r) => r.model === 'ERA5 PINN')
  const cut = r17 && rp ? Math.round(100 * (1 - rp.rmse_ms / r17.rmse_ms)) : null
  const rows = [...v.rows].sort((a, b) => b.rmse_ms - a.rmse_ms)
  return (
    <Card title={cut != null ? `The networks cut wind-profile error by ${cut}%` : 'Wind-profile error against ERA5'}
          sub={`Error at 150–500 m, in m/s, with 95% ranges. Lower is better. Trained on ${v.train}, tested on ${v.test}.`}>
      <RmseBars rows={rows} />
      <p className="note">Scored against ERA5 itself, not against measurements. {pairedNote(v)}</p>
    </Card>
  )
}

function Curves({ e3 }) {
  return (
    <Card title="The wind input changes the energy and the best altitude" sub="Mean capacity factor over all cells, same kite, five ways of getting wind at height. The shaded band is the 95% range of ERA5 direct.">
      {e3?.curves ? <AltCurves curves={e3.curves} /> : <p className="muted">Not generated yet. Run <code>python scripts/awe_cli.py e3-heldout</code>.</p>}
      <p className="note">Curves that are flat near their peak mean we report an altitude band, not a single number.</p>
    </Card>
  )
}

function Ranking({ e3, kite, nCells }) {
  if (!e3) return null
  const rows = INPUT_ORDER.map((n) => e3.comparison.find((r) => r.input === n)).filter(Boolean)
  const sea = {}
  ;(e3.season || []).forEach((r) => { (sea[r.input] ||= {})[r.month_sampled] = r.mean_CF_pct_best_alt })
  const months = [...new Set((e3.season || []).map((r) => r.month_sampled))].sort((a, b) => a - b)
  return (
    <Card wide title="How each wind input compares with ERA5 direct"
          sub="Each input is run through the same kite model and compared cell by cell. ERA5 direct is the reference, not ground truth.">
      <div className="scroll"><table className="t">
        <thead>
          <tr><th>Wind input</th><th>Mean CF, %</th><th>Energy vs ERA5</th><th>Rank match</th><th>Top 10% overlap</th><th>Same best altitude</th><th>Best altitude, nation-wide</th></tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const ref = r.input === 'ERA5 direct'
            return (
              <tr key={r.input} className={ref ? 'ref' : ''}>
                <td>{name(r.input)}</td>
                <td>{fmt(r.mean_CF_pct, 2)} <span className="ci">[{fmt(r.mean_CF_pct_lo, 2)}, {fmt(r.mean_CF_pct_hi, 2)}]</span></td>
                <td>{ref ? 'reference' : <>{sgn(r.bias_vs_ref_pct, 1)}% <span className="ci">[{sgn(r.bias_vs_ref_pct_lo, 1)}, {sgn(r.bias_vs_ref_pct_hi, 1)}]</span></>}</td>
                <td>{ref ? '—' : fmt(r.spearman_vs_ref, 3)}</td>
                <td>{ref ? '—' : `${fmt(100 * r.top10_overlap, 0)}%`}</td>
                <td>{ref ? '—' : `${fmt(r.best_alt_same_pct, 0)}%`}</td>
                <td>{fmt(r.national_opt_alt_m, 0)} m <span className="ci">(within 2%: {fmt(r.alt_band98_lo_m, 0)}–{fmt(r.alt_band98_hi_m, 0)})</span></td>
              </tr>
            )
          })}
        </tbody>
      </table></div>
      <p className="note">{kite}, {nCells?.toLocaleString()} cells. Capacity factors cover the sampled days only, season-weighted. Intervals resample calendar days.</p>
      {months.length > 0 && (
        <>
          <h4>By sampled season, capacity factor at the best altitude, %</h4>
          <table className="t small">
            <thead>
              <tr><th>Wind input</th>{months.map((m) => <th key={m}>{MONTH[m] || m}{e3.season_days ? ` (${e3.season_days[m]} d)` : ''}</th>)}</tr>
            </thead>
            <tbody>
              {INPUT_ORDER.filter((n) => sea[n]).map((n) => (
                <tr key={n} className={n === 'ERA5 direct' ? 'ref' : ''}><td>{name(n)}</td>{months.map((m) => <td key={m}>{fmt(sea[n][m], 2)}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </Card>
  )
}

const METRIC = {
  spearman: 'Rank correlation (Spearman)', pearson: 'Correlation (Pearson)', mean_era5: 'Mean ERA5 wind, m/s', mean_niwe: 'Mean NIWE wind, m/s',
  ratio_era5_over_niwe: 'ERA5 / NIWE wind ratio', bias: 'Bias (ERA5 − NIWE), m/s', rmse: 'RMSE, m/s', wpd_ratio: 'Wind power density ratio',
}

function Niwe({ e1 }) {
  return (
    <Card wide title="ERA5 against the NIWE 150 m atlas"
          sub="Spatial pattern first. NIWE covers only the states in the supplied file and is itself model output, so this is a consistency check between two models, not a station validation.">
      {!e1 ? <p className="muted">Not generated yet. Run <code>python scripts/awe_cli.py e1 --years 2025</code>.</p> : (
        <div className="two-col">
          <div>
            <table className="t small">
              <thead><tr><th>Metric</th><th>Value</th><th>95% range</th></tr></thead>
              <tbody>
                {e1.summary.filter((r) => METRIC[r.metric]).map((r) => (
                  <tr key={r.metric}><td>{METRIC[r.metric]}</td><td>{fmt(r.value, 3)}</td><td className="ci">{fmt(r.ci_lo, 3)} to {fmt(r.ci_hi, 3)}</td></tr>
                ))}
              </tbody>
            </table>
            {e1.regions && (
              <>
                <h4>By region</h4>
                <table className="t small">
                  <thead><tr><th>Region</th><th>Cells</th><th>Rank match</th><th>ERA5 / NIWE</th></tr></thead>
                  <tbody>
                    {e1.regions.map((r) => (
                      <tr key={r.region}><td>{r.region}</td><td>{r.n_cells}</td><td>{fmt(r.spearman, 2)}</td><td>{fmt(r.ratio_era5_over_niwe, 2)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
          </div>
          <div>
            {e1.scatter && <Scatter niwe={e1.scatter.niwe} era5={e1.scatter.era5} />}
            <p className="note">One dot per cell{e1.n_cells ? ` (${e1.n_cells.toLocaleString()} cells; a random 2,000 are drawn)` : ''}. Dots below the dashed line mean ERA5 reads lower than NIWE.</p>
          </div>
        </div>
      )}
    </Card>
  )
}

export default function Results({ results, error }) {
  return (
    <div className="results">
      <h2 className="big">How well does it work?</h2>
      <p className="lede">
        {results ? <>Real results from the ERA5 sample days. Models trained on {results.train}, scored on the unseen year {results.test}. Ranges are 95% day-bootstrap.</> : 'Loading…'}
      </p>
      {error && <p className="warn">{error}</p>}
      {results && (
        <>
          <div className="grid2">
            <Validation v={results.validation} />
            <Curves e3={results.e3} />
          </div>
          <Ranking e3={results.e3} kite={results.kite} nCells={results.n_cells} />
          <Niwe e1={results.e1} />
        </>
      )}
    </div>
  )
}
