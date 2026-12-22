import type { Config } from 'tailwindcss';

export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: '#142f35',
        panel: '#ffffff',
        surface: '#e7f0ed',
        accent: '#087562',
        clay: '#a4492e',
        olive: '#7d8a5a',
        scrollbar: '#bdcec9',
        muted: '#c9d9d6',
        void: '#f5f9f8',
        line: 'rgba(31, 70, 76, 0.15)',
      },
      fontFamily: {
        sans: ['Outfit Variable', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono Variable', 'SF Mono', 'monospace'],
      },
      boxShadow: {
        panel: '0 8px 24px rgba(18, 50, 57, 0.07)',
      },
      backgroundImage: {
        page: 'linear-gradient(165deg, #e5f0ed 0%, #f3f6f5 60%, #dde9e8 100%)',
        water: 'radial-gradient(ellipse at 47% 28%, #15465a 0%, #0b2937 62%, #061b26 100%)',
      },
    },
  },
  plugins: [],
} satisfies Config;
