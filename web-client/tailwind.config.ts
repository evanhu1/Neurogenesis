import type { Config } from 'tailwindcss';

export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        hull: '#1c1b1e',
        ledge: '#2b292e',
        rim: '#49454d',
        foam: '#f1efec',
        mist: '#aea9ae',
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
        water: 'radial-gradient(ellipse 120% 95% at 50% -12%, #2f8583 0%, #155067 30%, #112c4a 60%, #10122b 100%)',
      },
    },
  },
  plugins: [],
} satisfies Config;
