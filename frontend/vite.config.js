import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In development the UI runs on :5173 and forwards /api to the backend.
// base './' + relative API paths: the app also works behind a path prefix
// (e.g. a Jupyter/DataLab proxy such as /user/<name>/proxy/8000/).
export default defineConfig({
  base: './',
  plugins: [react()],
  server: {
    host: true,
    port: 5173,
    proxy: { '/api': process.env.API_URL || 'http://localhost:8000' },
  },
})
