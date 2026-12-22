import type { Config } from 'tailwindcss';

export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        space: '#252428',
        hull: '#1c1b1e',
        ledge: '#2b292e',
        rim: '#49454d',
        foam: '#f1efec',
        mist: '#aea9ae',
        lamp: '#f5e0a6',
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
    },
  },
  plugins: [],
} satisfies Config;
