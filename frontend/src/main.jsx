import React from 'react'
import { createRoot } from 'react-dom/client'
import '@astryxdesign/core/reset.css'
import '@astryxdesign/core/astryx.css'
import '@fontsource-variable/dm-sans/index.css'
import '@fontsource/ibm-plex-mono/latin-400.css'
import { Theme } from '@astryxdesign/core/theme'
import { theme } from './theme'
import App from './App'

if (import.meta.env.DEV) import('virtual:stylex:runtime')
createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <Theme theme={theme} mode="dark">
      <App />
    </Theme>
  </React.StrictMode>,
)
