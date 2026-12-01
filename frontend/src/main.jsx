import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import { ErrorBoundary } from './components/ErrorBoundary.jsx'
import { startTelemetry } from './lib/telemetry.js'
import { FirebaseAuth } from './lib/firebaseAuth.js'
// The fonts come with the app (not from Google), so every user sees the same type, even where Google Fonts is blocked.
import '@fontsource-variable/manrope'
import '@fontsource-variable/comfortaa'
import '@fontsource-variable/inter'
import '@fontsource/jetbrains-mono/400.css'
import '@fontsource/jetbrains-mono/500.css'
import './index.css'

// The web app's own errors, failed requests and crashes go to system health.
startTelemetry(() => FirebaseAuth.getIdToken())

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
  </React.StrictMode>
)
