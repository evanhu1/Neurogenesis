import type { Config } from 'tailwindcss';

export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        hull: '#0b2430',
        ledge: '#133543',
        rim: '#24505f',
        foam: '#e4f0ef',
        mist: '#98b4bb',
        lamp: '#f5e0a6',
        sea: '#4f9fdb',
        kelp: '#4fae6c',
        ember: '#d9743f',
        alarm: '#ffab8a',
      },
      fontFamily: {
        sans: ['Hanken Grotesk Variable', 'system-ui', 'sans-serif'],
        mono: ['ui-monospace', 'SF Mono', 'Menlo', 'monospace'],
      },
      fontSize: {
        xs: ['12px', '16px'],
        sm: ['13px', '19px'],
        base: ['15px', '22px'],
        lg: ['19px', '25px'],
        xl: ['25px', '30px'],
      },
      backgroundImage: {
        water: 'radial-gradient(ellipse at 47% 28%, #15465a 0%, #0b2937 62%, #061b26 100%)',
      },
    },
  },
  plugins: [],
} satisfies Config;
