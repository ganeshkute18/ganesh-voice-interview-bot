/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: { 950: '#172033', 800: '#344054', 600: '#667085', 400: '#98A2B3' },
        canvas: '#F7F8FA',
        line: '#E6E9EE',
        brand: { 50: '#EEF4FF', 100: '#DCE8FF', 500: '#4263EB', 600: '#3451D1', 700: '#293FA8' },
        positive: { 50: '#ECFDF3', 700: '#067647' },
        warning: { 50: '#FFFAEB', 700: '#B54708' },
        danger: { 50: '#FEF3F2', 700: '#B42318' },
      },
      boxShadow: { panel: '0 1px 2px rgba(16,24,40,.04), 0 5px 16px rgba(16,24,40,.035)' },
      fontFamily: { sans: ['Inter', 'ui-sans-serif', 'system-ui', 'sans-serif'] },
    },
  },
  plugins: [],
}
