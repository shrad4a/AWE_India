import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// `npm run dev` serves the page on :5173 and forwards /api to the Python server (python scripts/awe_cli.py dashboard-serve --no-browser).
export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/api': 'http://127.0.0.1:8501' } },
  build: { outDir: 'dist', emptyOutDir: true },
})
