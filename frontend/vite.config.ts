import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import fs from 'fs'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    host: '0.0.0.0',
    port: 5173,
    https: {
      key: fs.readFileSync('/opt/2026/heygem-talking/frontend/localhost-key.pem'),
      cert: fs.readFileSync('/opt/2026/heygem-talking/frontend/localhost.pem'),
    },
    proxy: {
      '/api': {
        target: 'http://localhost:8011',
        changeOrigin: true,
      },
      '/ws': {
        target: 'ws://localhost:8011',
        ws: true,
      },
    },
  },
})
