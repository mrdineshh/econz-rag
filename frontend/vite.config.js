import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      '/firebase-auth.js': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
  build: {
    // Stable Rollup (Vite 5) - split large vendor libs for correct init order
    rollupOptions: {
      output: {
        // Ensure every asset (CSS, images) gets a content-hash in its filename so
        // browsers never serve a stale cached file after a redeploy.
        assetFileNames: 'assets/[name]-[hash][extname]',
        manualChunks(id) {
          if (id.includes('node_modules/firebase')) {
            return 'firebase-vendor';
          }
          if (id.includes('node_modules/react') || id.includes('node_modules/react-dom')) {
            return 'react-vendor';
          }
          if (id.includes('node_modules/pptxgenjs')) {
            return 'pptx-vendor';
          }
        },
      },
    },
    chunkSizeWarningLimit: 2000,
  },
})
