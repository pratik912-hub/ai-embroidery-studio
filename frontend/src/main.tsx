import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import './styles.css'
import { useStore } from './store'

;(window as any).__store = useStore

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
