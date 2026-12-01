import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
// The fonts come with the app (not from Google), so every user sees the same type, even where Google Fonts is blocked.
import '@fontsource-variable/manrope'
import '@fontsource-variable/inter'
import '@fontsource/jetbrains-mono/400.css'
import '@fontsource/jetbrains-mono/500.css'
import './index.css'

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
)
