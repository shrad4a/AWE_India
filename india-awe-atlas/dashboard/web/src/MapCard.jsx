import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ALT_COLORS, CF_COLORS, NOEVAL, PROT, binIndex, binLabels, edgesFor, fmt, lat2s, lon2s } from './lib.js'

const BG = '#0E1A19'
const GRID = '#1D2F2D'
const AXIS = '#7E948E'

function ringsPath(geo) {
  // One Path2D in lon/lat for every ring of a GeoJSON Polygon / MultiPolygon / FeatureCollection.
  const p = new Path2D()
  const addPoly = (poly) => {
    for (const ring of poly) {
      ring.forEach(([x, y], i) => (i ? p.lineTo(x, y) : p.moveTo(x, y)))
      p.closePath()
    }
  }
  const addGeom = (g) => {
    if (!g) return
    if (g.type === 'Polygon') addPoly(g.coordinates)
    else if (g.type === 'MultiPolygon') g.coordinates.forEach(addPoly)
    else if (g.type === 'GeometryCollection') g.geometries.forEach(addGeom)
  }
  if (geo.type === 'FeatureCollection') geo.features.forEach((f) => addGeom(f.geometry))
  else if (geo.type === 'Feature') addGeom(geo.geometry)
  else addGeom(geo)
  return p
}

function mainlandOnly(geo) {
  // The outline file has many small island polygons; draw them all (they are cheap) but keep the big one for fitting.
  return geo
}

function hatchPattern(ctx, dpr) {
  const s = Math.round(7 * dpr)
  const c = document.createElement('canvas')
  c.width = c.height = s
  const g = c.getContext('2d')
  g.fillStyle = 'rgba(133,140,136,0.55)'
  g.fillRect(0, 0, s, s)
  g.strokeStyle = 'rgba(214,220,216,0.95)'
  g.lineWidth = Math.max(1, 1.1 * dpr)
  g.beginPath()
  g.moveTo(-1, s + 1)
  g.lineTo(s + 1, -1)
  g.moveTo(-1 - s, s + 1)
  g.lineTo(s + 1 - s, -1)
  g.moveTo(-1 + s, s + 1)
  g.lineTo(s + 1 + s, -1)
  g.stroke()
  return ctx.createPattern(c, 'repeat')
}

export default function MapCard({ meta, atlas, outline, protectedGeo, marker, onPick, mode, setMode }) {
  const wrap = useRef(null)
  const canvas = useRef(null)
  const view = useRef(null)
  const size = useRef({ W: 800, H: 640, dpr: 1 })
  const raf = useRef(0)
  const drag = useRef(null)
  const [tip, setTip] = useState(null)

  // ---- per-cell colour index for the chosen mode -------------------------------------------------------------
  const model = useMemo(() => {
    if (!atlas) return null
    const n = atlas.lat.length
    const val = mode === 'alt' ? atlas.alt : atlas.cf
    const usable = []
    for (let i = 0; i < n; i++) if (atlas.st[i] === 0 && Number.isFinite(val[i])) usable.push(val[i])
    const edges = mode === 'alt' ? edgesFor(usable, 7, 50) : edgesFor(usable, 7, 0.5)
    const code = new Int8Array(n)
    for (let i = 0; i < n; i++) code[i] = atlas.st[i] === 0 && Number.isFinite(val[i]) ? binIndex(val[i], edges) : atlas.st[i] === 1 ? 7 : 8
    const index = new Map()
    const step = atlas.step
    for (let i = 0; i < n; i++) index.set(`${Math.round(atlas.lat[i] / step)}_${Math.round(atlas.lon[i] / step)}`, i)
    return { edges, code, index, colors: mode === 'alt' ? ALT_COLORS : CF_COLORS, usable: usable.length }
  }, [atlas, mode])

  const outlinePath = useMemo(() => (outline ? ringsPath(mainlandOnly(outline)) : null), [outline])
  const protPath = useMemo(() => (protectedGeo ? ringsPath(protectedGeo) : null), [protectedGeo])

  const bounds = useMemo(() => {
    if (!atlas) return null
    const h = atlas.step / 2
    return { x0: Math.min(...atlas.lon) - h, x1: Math.max(...atlas.lon) + h, y0: Math.min(...atlas.lat) - h, y1: Math.max(...atlas.lat) + h }
  }, [atlas])

  const fit = useCallback(() => {
    if (!bounds) return null
    const { W, H } = size.current
    const midLat = (bounds.y0 + bounds.y1) / 2
    const kx = Math.cos((midLat * Math.PI) / 180)
    const padL = 44
    const padB = 28
    const s = Math.min((W - padL - 8) / ((bounds.x1 - bounds.x0) * kx), (H - padB - 10) / (bounds.y1 - bounds.y0))
    const sx = s * kx
    // centre the data inside the area right of the latitude labels / above the longitude labels
    const cx = (bounds.x0 + bounds.x1) / 2 - (padL - 8) / 2 / sx
    const cy = (bounds.y0 + bounds.y1) / 2 - (padB - 10) / 2 / s
    return { cx, cy, sx, sy: s, base: s, kx }
  }, [bounds])

  // ---- drawing -----------------------------------------------------------------------------------------------
  const draw = useCallback(() => {
    const c = canvas.current
    if (!c || !model || !view.current) return
    const ctx = c.getContext('2d')
    const { W, H, dpr } = size.current
    const v = view.current
    const X = (lon) => (lon - v.cx) * v.sx + W / 2
    const Y = (lat) => (v.cy - lat) * v.sy + H / 2
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.fillStyle = BG
    ctx.fillRect(0, 0, W, H)

    // graticule
    ctx.font = '12px "Times New Roman", Times, serif'
    ctx.lineWidth = 1
    ctx.strokeStyle = GRID
    ctx.fillStyle = AXIS
    const lonMin = v.cx - W / 2 / v.sx
    const lonMax = v.cx + W / 2 / v.sx
    const latMax = v.cy + H / 2 / v.sy
    const latMin = v.cy - H / 2 / v.sy
    const gstep = v.sy / v.base > 3.2 ? 1 : v.sy / v.base > 1.6 ? 2 : 5
    ctx.textAlign = 'left'
    ctx.textBaseline = 'middle'
    for (let la = Math.ceil(latMin / gstep) * gstep; la <= latMax; la += gstep) {
      const y = Math.round(Y(la)) + 0.5
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke()
      ctx.fillText(`${la}°N`, 6, y - 8)
    }
    ctx.textAlign = 'center'
    ctx.textBaseline = 'bottom'
    for (let lo = Math.ceil(lonMin / gstep) * gstep; lo <= lonMax; lo += gstep) {
      const x = Math.round(X(lo)) + 0.5
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke()
      if (x > 18 && x < W - 22) ctx.fillText(`${lo}°E`, x, H - 6)
    }

    // tiles (pixel-snapped so there are no seams)
    const n = atlas.lat.length
    const h = atlas.step / 2
    for (let i = 0; i < n; i++) {
      const la = atlas.lat[i]
      const lo = atlas.lon[i]
      const x0 = Math.round(X(lo - h))
      const x1 = Math.round(X(lo + h))
      const y0 = Math.round(Y(la + h))
      const y1 = Math.round(Y(la - h))
      if (x1 < 0 || y1 < 0 || x0 > W || y0 > H) continue
      const k = model.code[i]
      ctx.fillStyle = k === 7 ? PROT : k === 8 ? NOEVAL : model.colors[k]
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0)
      if (k === 8 && x1 - x0 >= 5) {
        ctx.fillStyle = '#2C4640'
        ctx.fillRect(Math.round((x0 + x1) / 2) - 0.5, Math.round((y0 + y1) / 2) - 0.5, 1.4, 1.4)
      }
    }

    // protected areas, hatched
    if (protPath) {
      ctx.save()
      ctx.setTransform(dpr * v.sx, 0, 0, -dpr * v.sy, dpr * (W / 2 - v.cx * v.sx), dpr * (H / 2 + v.cy * v.sy))
      const pat = hatchPattern(ctx, dpr)
      if (pat && pat.setTransform) pat.setTransform(new DOMMatrix([1 / (dpr * v.sx), 0, 0, -1 / (dpr * v.sy), 0, 0]))
      ctx.fillStyle = pat || 'rgba(133,140,136,0.7)'
      ctx.fill(protPath, 'evenodd')
      ctx.restore()
    }

    // outline
    if (outlinePath) {
      ctx.save()
      ctx.setTransform(dpr * v.sx, 0, 0, -dpr * v.sy, dpr * (W / 2 - v.cx * v.sx), dpr * (H / 2 + v.cy * v.sy))
      ctx.lineJoin = 'round'
      ctx.strokeStyle = 'rgba(190,206,200,0.55)'
      ctx.lineWidth = 1.1 / v.sx
      ctx.stroke(outlinePath)
      ctx.restore()
    }

    // checked location
    if (marker) {
      const x = X(marker.lon)
      const y = Y(marker.lat)
      ctx.strokeStyle = 'rgba(8,16,15,0.92)'
      ctx.lineWidth = 5.5
      ctx.beginPath(); ctx.arc(x, y, 9, 0, 6.2832); ctx.stroke()
      ctx.strokeStyle = '#FF7A4D'
      ctx.lineWidth = 2.4
      ctx.beginPath(); ctx.arc(x, y, 9, 0, 6.2832); ctx.stroke()
      ctx.fillStyle = '#FF7A4D'
      ctx.beginPath(); ctx.arc(x, y, 2.6, 0, 6.2832); ctx.fill()
    }
  }, [atlas, model, protPath, outlinePath, marker])

  const schedule = useCallback(() => {
    cancelAnimationFrame(raf.current)
    raf.current = requestAnimationFrame(draw)
  }, [draw])

  // ---- sizing ------------------------------------------------------------------------------------------------
  useEffect(() => {
    const el = wrap.current
    if (!el || !bounds) return
    const apply = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1)
      const W = el.clientWidth
      const H = el.clientHeight
      size.current = { W, H, dpr }
      const c = canvas.current
      c.width = Math.round(W * dpr)
      c.height = Math.round(H * dpr)
      c.style.width = `${W}px`
      c.style.height = `${H}px`
      view.current = fit()
      schedule()
    }
    apply()
    const ro = new ResizeObserver(apply)
    ro.observe(el)
    return () => ro.disconnect()
  }, [bounds, fit, schedule])

  useEffect(() => { schedule() }, [schedule])

  // ---- interaction -------------------------------------------------------------------------------------------
  const toGeo = (mx, my) => {
    const { W, H } = size.current
    const v = view.current
    return { lon: (mx - W / 2) / v.sx + v.cx, lat: v.cy - (my - H / 2) / v.sy }
  }
  const cellAt = (lat, lon) => {
    const s = atlas.step
    const i = model.index.get(`${Math.round(lat / s)}_${Math.round(lon / s)}`)
    return i === undefined ? -1 : i
  }

  const onWheel = (e) => {
    e.preventDefault()
    const r = canvas.current.getBoundingClientRect()
    const mx = e.clientX - r.left
    const my = e.clientY - r.top
    const v = view.current
    const f = Math.exp(-e.deltaY * 0.0016)
    const ns = Math.min(v.base * 22, Math.max(v.base * 0.9, v.sy * f))
    const k = ns / v.sy
    const g = toGeo(mx, my)
    v.sx *= k
    v.sy = ns
    const { W, H } = size.current
    v.cx = g.lon - (mx - W / 2) / v.sx
    v.cy = g.lat + (my - H / 2) / v.sy
    schedule()
  }
  useEffect(() => {
    const c = canvas.current
    if (!c) return
    c.addEventListener('wheel', onWheel, { passive: false })
    return () => c.removeEventListener('wheel', onWheel)
  })

  const onDown = (e) => {
    const r = canvas.current.getBoundingClientRect()
    drag.current = { x: e.clientX, y: e.clientY, cx: view.current.cx, cy: view.current.cy, moved: false, mx: e.clientX - r.left, my: e.clientY - r.top }
    canvas.current.setPointerCapture(e.pointerId)
  }
  const onMove = (e) => {
    const r = canvas.current.getBoundingClientRect()
    const mx = e.clientX - r.left
    const my = e.clientY - r.top
    const d = drag.current
    if (d) {
      const dx = e.clientX - d.x
      const dy = e.clientY - d.y
      if (Math.abs(dx) + Math.abs(dy) > 4) d.moved = true
      if (d.moved) {
        view.current.cx = d.cx - dx / view.current.sx
        view.current.cy = d.cy + dy / view.current.sy
        setTip(null)
        schedule()
        return
      }
    }
    const g = toGeo(mx, my)
    const i = cellAt(g.lat, g.lon)
    if (i < 0) return setTip(null)
    setTip({ i, x: mx, y: my, lat: g.lat, lon: g.lon })
  }
  const onUp = (e) => {
    const d = drag.current
    drag.current = null
    if (d && !d.moved) {
      const g = toGeo(d.mx, d.my)
      onPick && onPick(g.lat, g.lon)
    }
  }
  const zoomBy = (f) => {
    const v = view.current
    const ns = Math.min(v.base * 22, Math.max(v.base * 0.9, v.sy * f))
    const k = ns / v.sy
    v.sx *= k
    v.sy = ns
    schedule()
  }
  const reset = () => { view.current = fit(); schedule() }

  // ---- tooltip text ------------------------------------------------------------------------------------------
  const tipLines = (t) => {
    const i = t.i
    const head = `${lat2s(atlas.lat[i])} ${lon2s(atlas.lon[i])}`
    if (atlas.st[i] === 2) return [head, 'Not evaluated', 'terrain too high for the data']
    if (atlas.st[i] === 1) return [head, 'Protected area', atlas.pn[i] >= 0 ? atlas.names[atlas.pn[i]] : '', 'excluded from the ranking']
    return [head, `Capacity factor ${fmt(atlas.cf[i], 1)}%`, `Best altitude ${fmt(atlas.lo[i], 0)}–${fmt(atlas.hi[i], 0)} m`, `≈ ${fmt(atlas.mwh[i], 1)} MWh/yr per kite`]
  }

  const labels = model ? binLabels(model.edges) : []
  const title = mode === 'alt' ? 'Best operating altitude across India' : 'Capacity factor across India'
  const legendTitle = mode === 'alt' ? 'Best altitude, m' : 'Capacity factor, %'

  return (
    <section className="mapcard">
      <div className="mapcard-head">
        <h2>{title}</h2>
        <span className="mapcard-sub">
          {model ? `${model.usable.toLocaleString()} usable cells` : ''} · {meta ? `${+(atlas?.step ?? 0.25).toFixed(2)}° grid` : ''} · one kite size
        </span>
      </div>
      <div className="seg" role="tablist" aria-label="Colour the map by">
        <button className={mode === 'cf' ? 'on' : ''} onClick={() => setMode('cf')}>Capacity factor</button>
        <button className={mode === 'alt' ? 'on' : ''} onClick={() => setMode('alt')}>Best altitude</button>
      </div>
      <div className="mapwrap" ref={wrap}>
        <canvas ref={canvas} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerLeave={() => { setTip(null) }} />
        {!atlas && <div className="maploading">Loading the atlas…</div>}
        {atlas && tip && (
          <div className="tip" style={{ left: Math.min(tip.x + 14, size.current.W - 190), top: Math.max(6, tip.y - 70) }}>
            {tipLines(tip).filter(Boolean).map((l, k) => (k === 0 ? <b key={k}>{l}</b> : <div key={k}>{l}</div>))}
          </div>
        )}
        <div className="zoom">
          <button aria-label="Zoom in" onClick={() => zoomBy(1.5)}>+</button>
          <button aria-label="Zoom out" onClick={() => zoomBy(1 / 1.5)}>−</button>
          <button aria-label="Reset view" onClick={reset} className="wide">Reset</button>
        </div>
      </div>
      {model && (
        <div className="legend">
          <div>
            <div className="lg-title">{legendTitle}</div>
            <div className="swatches">
              {model.colors.map((c, k) => (
                <div key={k} className="sw"><i style={{ background: c }} /><span>{labels[k]}</span></div>
              ))}
            </div>
          </div>
          <div className="lg-item"><i className="hatch" />Protected area (WDPA)</div>
          <div className="lg-item"><i className="noeval" />Not evaluated (high terrain)</div>
          <div className="lg-item"><i className="ring" />Checked location</div>
        </div>
      )}
      <p className="mapnote">
        Each tile is one 0.25° ERA5 cell. Capacity factor is the mean net cycle power at the best altitude divided by the rated power, season-weighted from the
        sampled days of {meta?.test}; treat it as indicative. Protected-area cells are left out of the colour scale. Islands are not evaluated.
      </p>
    </section>
  )
}
