import { defineTheme } from '@astryxdesign/core/theme'
import { neutralTheme } from '@astryxdesign/theme-neutral'

const sans = { family: 'DM Sans Variable', fallbacks: 'Arial, sans-serif' }
export const theme = defineTheme({
  name: 'smartsight',
  extends: neutralTheme,
  typography: { body: sans, heading: sans },
  tokens: {
    '--color-background-body': 'rgb(17 18 19)',
    '--color-background-surface': 'rgb(26 27 29)',
    '--color-background-card': 'rgb(29 30 32)',
    '--color-background-muted': 'rgb(41 43 45)',
    '--color-text-primary': 'rgb(247 248 244)',
    '--color-text-secondary': 'rgb(177 180 183)',
    '--color-border': 'rgb(53 55 57)',
    '--color-accent': 'rgb(202 251 110)',
    '--color-text-accent': 'rgb(202 251 110)',
    '--color-on-accent': 'rgb(17 20 12)',
  },
})
