async function get(url) {
  const r = await fetch(url)
  let d = null
  try { d = await r.json() } catch { /* not JSON */ }
  if (!r.ok) throw new Error((d && d.error) || `${r.status} ${r.statusText}`)
  return d
}

export const getMeta = () => get('/api/meta')
export const getAtlas = () => get('/api/atlas')
export const getOutline = () => get('/api/outline')
export const getProtected = () => get('/api/protected')
export const getResults = () => get('/api/results')
export const check = (lat, lon, live) => get(`/api/check?lat=${lat}&lon=${lon}&live=${live ? 1 : 0}`)
