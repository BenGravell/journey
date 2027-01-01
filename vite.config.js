import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  base: './',
  plugins: [react()],
  resolve: { conditions: ['visgl:webgl-only', 'module', 'browser', 'development|production'] },
  build: { target: 'esnext' },
});
