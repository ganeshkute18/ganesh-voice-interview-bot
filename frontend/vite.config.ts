import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:5000',
      '/candidate-api': 'http://127.0.0.1:5000',
      '/assets': 'http://127.0.0.1:5000',
      '/ask-question': 'http://127.0.0.1:5000',
      '/generate_question': 'http://127.0.0.1:5000',
      '/upload_resume': 'http://127.0.0.1:5000',
      '/chat': 'http://127.0.0.1:5000',
    },
  },
})
