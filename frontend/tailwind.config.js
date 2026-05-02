/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        primary: {
          DEFAULT: '#3b82f6', // Blue 500
          dark: '#2563eb',    // Blue 600
          light: '#60a5fa',   // Blue 400
        },
        secondary: '#1e293b', // Slate 800
        dark: '#0f172a',      // Slate 900
        darker: '#020617',    // Slate 950
        surface: '#1e293b',   // Slate 800
        accent: '#f59e0b',    // Amber 500
        danger: '#ef4444',    // Red 500
        success: '#10b981',   // Emerald 500
        text: {
          primary: '#f8fafc', // Slate 50
          secondary: '#94a3b8', // Slate 400
          muted: '#64748b',   // Slate 500
        }
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
      }
    },
  },
  plugins: [],
}
