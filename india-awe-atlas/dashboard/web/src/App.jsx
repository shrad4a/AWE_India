import React, { useCallback, useEffect, useRef, useState } from 'react'
import MapCard from './MapCard.jsx'
import Checker from './Checker.jsx'
import Results from './Results.jsx'
import { check, getAtlas, getMeta, getOutline, getProtected, getResults } from './api.js'

const KITES = [
  { id: 'e4-tud-20kw-25m2', label: 'TU Delft 20 kW · 25 m²' },
  { id: 'falcon', label: 'Falcon 100 kW' },
  { id: 'skysails', label: 'SkySails PN-14 200 kW' },
]

function Logo() {
  return (
    <svg width="40" height="42" viewBox="0 0 40 42" aria-hidden="true">
      <path d="M25 3 36 14 25 31 14 14Z" fill="#BF3B1D" />
      <path d="M25 3V31" stroke="#F3F0E8" strokeWidth="1.4" />
      <path d="M14 14 36 14" stroke="#F3F0E8" strokeWidth="1.1" />
      <path d="M25 31C22 35 14 33 9 38" stroke="#14211F" strokeWidth="1.5" fill="none" strokeLinecap="round" />
    </svg>
  )
}

export default function App() {
  const [meta, setMeta] = useState(null)
  const [atlas, setAtlas] = useState(null)
  const [outline, setOutline] = useState(null)
  const [prot, setProt] = useState(null)
  const [results, setResults] = useState(null)
  const [resultsErr, setResultsErr] = useState('')
  const [loadErr, setLoadErr] = useState('')
  const [mode, setMode] = useState('cf')
  const [inputs, setInputs] = useState({ lat: '26.90', lon: '71.90' })
  const [report, setReport] = useState(null)
  const [live, setLive] = useState({ loading: false })
  const [busy, setBusy] = useState(false)
  const [cError, setCError] = useState('')
  const reqId = useRef(0)

  useEffect(() => {
    getMeta().then(setMeta).catch((e) => setLoadErr(String(e.message || e)))
    getAtlas().then(setAtlas).catch((e) => setLoadErr(String(e.message || e)))
    getOutline().then(setOutline).catch(() => {})
    getProtected().then(setProt).catch(() => {})
    getResults().then(setResults).catch((e) => setResultsErr(String(e.message || e)))
  }, [])

  const run = useCallback(async (lat, lon) => {
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) { setCError('Enter the latitude and longitude as numbers.'); return }
    const id = ++reqId.current
    setCError(''); setBusy(true); setLive({ loading: true })
    try {
      const r = await check(lat, lon, false)
      if (id !== reqId.current) return
      setReport(r); setBusy(false)
      if (r.not_evaluated && !r.outside_atlas) { setLive({ notEvaluated: r.not_evaluated_why }); return }
      if (r.outside_atlas) { setLive({ outside: true }); return }
      try {
        const l = await check(lat, lon, true)
        if (id !== reqId.current) return
        setReport((old) => ({ ...old, place: l.place && Object.keys(l.place).length ? l.place : old.place }))
        setLive(l.live ? { data: l.live } : { error: l.live_error || 'no forecast returned' })
      } catch (e) {
        if (id === reqId.current) setLive({ error: String(e.message || e) })
      }
    } catch (e) {
      if (id === reqId.current) { setBusy(false); setReport(null); setLive({}); setCError(String(e.message || e)) }
    }
  }, [])

  useEffect(() => { run(26.9, 71.9) }, [run])

  const onPick = (lat, lon) => {
    setInputs({ lat: lat.toFixed(2), lon: lon.toFixed(2) })
    run(+lat.toFixed(2), +lon.toFixed(2))
  }
  const marker = report ? { lat: report.lat, lon: report.lon } : null

  return (
    <div className="page">
      <header className="top">
        <div className="brand">
          <Logo />
          <div>
            <h1>India AWE Atlas</h1>
            <p>Where airborne wind energy kites work in India, and at what height</p>
          </div>
        </div>
        <div className="kites">
          <span>Kite</span>
          {KITES.map((k, i) => (
            <button key={k.id} className={i === 0 ? 'on' : ''} disabled={i !== 0} title={i === 0 ? '' : 'Not computed yet'}>{k.label}</button>
          ))}
        </div>
      </header>
      {loadErr && <p className="warn banner">Could not load the dashboard data: {loadErr}</p>}
      <main className="main">
        <MapCard meta={meta} atlas={atlas} outline={outline} protectedGeo={prot} marker={marker} onPick={onPick} mode={mode} setMode={setMode} />
        <Checker inputs={inputs} setInputs={setInputs} onCheck={run} busy={busy} report={report} live={live} error={cError} />
      </main>
      <Results results={results} error={resultsErr} />
      <footer>
        Data: ERA5 reanalysis (Copernicus), NIWE 150 m wind atlas, WDPA protected areas, Natural Earth. Kite model: quasi-steady pumping cycle, with assumed
        reel-in elevation and efficiencies. A screening atlas, not a siting decision.
      </footer>
    </div>
  )
}
