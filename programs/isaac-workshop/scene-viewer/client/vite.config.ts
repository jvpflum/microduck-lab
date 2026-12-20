import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  server: { host: '127.0.0.1', port: 5180 },
  preview: { host: '127.0.0.1', port: 5180 },
  build: { target: 'es2022', outDir: 'dist', chunkSizeWarningLimit: 4000 },
});
