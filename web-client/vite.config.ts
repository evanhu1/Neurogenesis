import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const __dirname = dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  plugins: [
    react({
      babel: {
        plugins: ['babel-plugin-react-compiler'],
      },
    }),
  ],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes('/node_modules/') || !id.endsWith('.js')) return;
          if (id.endsWith('/three/build/three.core.js')) return 'three-core';
          if (id.includes('/three/')) return 'three-renderer';
          return 'vendor';
        },
      },
    },
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    fs: {
      allow: [resolve(__dirname, '..')],
    },
  },
  preview: {
    host: '127.0.0.1',
    port: 5173,
  },
});
